#!/usr/bin/env python3
"""Fit one full or identity-grouped OOF DREAM-PROBE-COHERE model."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .config import HYPERPARAMETERS, TRAINING
from .response import (BOUND_EPS, EMPIRICAL, FAMILY_INDEX, QUANTILE_LEVELS,
                       SCHEMA_CACHE, SCHEMA_STATE, SEED, Z_MAX, CoherentAligner,
                       coherent_loss, digest, family_median_mad,
                       monotone_quantiles, reconstruct_genes)


OPTIMIZER = HYPERPARAMETERS["adapter_optimizer"]
CHECKPOINT_UPDATES = TRAINING["empirical_candidates"]
BCE_EPSILON = EMPIRICAL["occurrence_bce_epsilon"]


def fold_of(dataset: str, perturbation: str, folds: int = EMPIRICAL["folds"]) -> int:
    token = f"r506|{dataset}|{perturbation}".encode()
    return int.from_bytes(hashlib.sha256(token).digest()[:8], "big") % folds


def load_cache(path: str) -> dict:
    z = np.load(path, allow_pickle=True)
    try:
        if str(z["schema"][0]) != SCHEMA_CACHE:
            raise RuntimeError("unexpected R505 cache schema")
        return {key: np.asarray(z[key]) for key in z.files}
    finally:
        z.close()


def centers(source: np.ndarray, target: np.ndarray, basals: np.ndarray,
            identities: np.ndarray, keep: np.ndarray) \
            -> tuple[list[str], list[int], np.ndarray, np.ndarray,
                     np.ndarray, np.ndarray]:
    # Normalization uses one aggregate per outer perturbation identity. PBMC
    # donor/cell-type rows therefore cannot silently become replicates.
    identity_source, identity_target = [], []
    for identity in sorted(set(identities[keep].tolist())):
        rows = keep & (identities == identity)
        identity_source.append(source[rows].mean(0))
        identity_target.append(target[rows].mean(0))
    location, scale = family_median_mad(np.concatenate(
        (np.asarray(identity_source), np.asarray(identity_target))))
    owner = np.asarray(FAMILY_INDEX)
    source_n = (source - location[owner][None, :, None]) / scale[owner][None, :, None]
    target_n = (target - location[owner][None, :, None]) / scale[owner][None, :, None]
    basal_keys = sorted(set(basals.tolist()))
    counts, source_centers, target_centers = [], [], []
    for basal in basal_keys:
        rows = keep & (basals == basal)
        counts.append(int(rows.sum()))
        if rows.any():
            source_centers.append(source_n[rows].mean(0))
            target_centers.append(target_n[rows].mean(0))
        else:
            source_centers.append(np.zeros(source.shape[1:], np.float32))
            target_centers.append(np.zeros(target.shape[1:], np.float32))
    return (basal_keys, counts, np.asarray(source_centers, np.float32),
            np.asarray(target_centers, np.float32), location, scale)


def null_losses(source_gene: torch.Tensor, target_gene: torch.Tensor,
                control_mean: torch.Tensor) -> torch.Tensor:
    delta_pred, delta_target = source_gene[:, 0], target_gene[:, 0]
    mean = 0.5 * (torch.nn.functional.smooth_l1_loss(delta_pred, delta_target)
                  + (1 - torch.nn.functional.cosine_similarity(
                      delta_pred, delta_target, dim=-1)).mean())
    pred_mu = (control_mean + delta_pred).clamp(0.0, Z_MAX * (1 - BOUND_EPS))
    target_mu = (control_mean + delta_target).clamp(0.0, Z_MAX * (1 - BOUND_EPS))
    pred_positive = pred_mu / Z_MAX + (1 - pred_mu / Z_MAX) * torch.sigmoid(source_gene[:, 1])
    target_positive = target_mu / Z_MAX + (1 - target_mu / Z_MAX) * torch.sigmoid(target_gene[:, 1])
    positive = torch.nn.functional.binary_cross_entropy(
        pred_positive.clamp(BCE_EPSILON, 1 - BCE_EPSILON), target_positive)
    levels = torch.as_tensor(QUANTILE_LEVELS,
                             dtype=source_gene.dtype, device=source_gene.device)
    error = target_gene[:, 2:] - monotone_quantiles(source_gene[:, 2:])
    tau = levels[None, :, None]
    quantile = torch.maximum(tau * error, (tau - 1) * error).mean()
    return torch.stack((mean, positive, quantile)).detach().clamp_min(EMPIRICAL["loss_scale_floor"])


def update_ema(ema: dict[str, torch.Tensor], model: torch.nn.Module,
               decay: float) -> None:
    with torch.no_grad():
        for name, value in model.state_dict().items():
            current = value.detach()
            if name not in ema or not torch.is_floating_point(current):
                ema[name] = current.clone()
            else:
                ema[name].mul_(decay).add_(current, alpha=1.0 - decay)


def evaluate(model: CoherentAligner, rows: np.ndarray, basal_index: np.ndarray,
             reference_rows: np.ndarray,
             descriptor_index: np.ndarray, descriptor_module: torch.Tensor,
             descriptor_gene: torch.Tensor, target_gene: torch.Tensor,
             target_module: torch.Tensor, basis: torch.Tensor,
             control_mean: torch.Tensor, null: torch.Tensor,
             identities: np.ndarray, variant: str,
             device: torch.device) -> dict:
    if not len(rows):
        return {"n_rows": 0}
    per_identity: dict[str, list[dict[str, float]]] = defaultdict(list)
    model.eval()
    with torch.no_grad():
        # Geometry is defined only within one recipient context. Keep that
        # statistical unit explicit instead of relying on cache row order.
        for basal in sorted(set(basal_index[rows].tolist())):
            context_rows = rows[basal_index[rows] == basal]
            references = reference_rows[basal_index[reference_rows] == basal]
            if not len(references):
                raise RuntimeError("OOF relational reference pool is empty")
            reference_delta = target_gene[torch.as_tensor(
                references, device=device), 0]
            for start in range(0, len(context_rows), 64):
                take = context_rows[start:start + 64]
                take_t = torch.as_tensor(take, device=device)
                desc = torch.as_tensor(descriptor_index[take], device=device)
                source_m = descriptor_module[desc]
                source_g = descriptor_gene[desc]
                target_g = target_gene[take_t]
                prediction_m = model(source_m, torch.as_tensor(
                    basal_index[take], device=device))
                prediction_g = reconstruct_genes(
                    prediction_m, source_m, source_g, basis)
                delta_pred, delta_target = prediction_g[:, 0], target_g[:, 0]
                smooth = torch.nn.functional.smooth_l1_loss(
                    delta_pred, delta_target, reduction="none").mean(-1)
                delta_cos = torch.nn.functional.cosine_similarity(
                    delta_pred, delta_target, dim=-1)
                mean_loss = .5 * (smooth + 1 - delta_cos)
                pred_mu = (control_mean[take_t] + delta_pred).clamp(0, Z_MAX * (1 - BOUND_EPS))
                target_mu = (control_mean[take_t] + delta_target).clamp(0, Z_MAX * (1 - BOUND_EPS))
                pred_positive = pred_mu / Z_MAX + (1 - pred_mu / Z_MAX) * \
                    torch.sigmoid(prediction_g[:, 1])
                target_positive = target_mu / Z_MAX + (1 - target_mu / Z_MAX) * \
                    torch.sigmoid(target_g[:, 1])
                positive = torch.nn.functional.binary_cross_entropy(
                    pred_positive.clamp(BCE_EPSILON, 1 - BCE_EPSILON), target_positive,
                    reduction="none").mean(-1)
                positive_mae = (pred_positive - target_positive).abs().mean(-1)
                levels = torch.as_tensor(
                    QUANTILE_LEVELS,
                    device=device)[None, :, None]
                q_pred = monotone_quantiles(prediction_g[:, 2:])
                error = target_g[:, 2:] - q_pred
                quantile = torch.maximum(
                    levels * error, (levels - 1) * error).mean((1, 2))
                teacher = torch.nn.functional.cosine_similarity(
                    delta_target[:, None], reference_delta[None, :], dim=-1)
                student = torch.nn.functional.cosine_similarity(
                    delta_pred[:, None], reference_delta[None, :], dim=-1)
                p_teacher = torch.nn.functional.softmax(teacher / EMPIRICAL["geometry_temperature"], dim=-1)
                log_student = torch.nn.functional.log_softmax(student / EMPIRICAL["geometry_temperature"], dim=-1)
                geometry = torch.nn.functional.kl_div(
                    log_student, p_teacher, reduction="none").sum(-1)
                retrieval = (student.argmax(-1) == teacher.argmax(-1)).float()
                total = (mean_loss / null[0] + positive / null[1]
                         + quantile / null[2]) / 3
                if variant == "c2":
                    total = total + EMPIRICAL["geometry_weight"] * geometry
                for local, row in enumerate(take):
                    per_identity[str(identities[row])].append({
                        "total": float(total[local]), "mean": float(mean_loss[local]),
                        "positive": float(positive[local]),
                        "positive_mae": float(positive_mae[local]),
                        "quantile": float(quantile[local]),
                        "quantile_crps": float(2 * quantile[local]),
                        "geometry": float(geometry[local]),
                        "relational_retrieval": float(retrieval[local]),
                        "delta_cosine": float(delta_cos[local]),
                        "quantile_monotone_violations": float(
                            (torch.diff(q_pred[local], dim=0) < -1e-7).sum()),
                    })
    identity_means = []
    for values in per_identity.values():
        identity_means.append({key: float(np.mean([item[key] for item in values]))
                               for key in values[0]})
    return {"n_rows": int(len(rows)), "n_identities": len(identity_means),
            **{key: float(np.mean([item[key] for item in identity_means]))
               for key in identity_means[0]}}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", required=True)
    p.add_argument("--variant", choices=("c1", "c2"), required=True)
    p.add_argument("--held-out-fold", type=int, default=-1,
                   help="held-out fold index, or -1 for full formal-train fit")
    p.add_argument("--updates", type=int, default=max(CHECKPOINT_UPDATES))
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--batch-size", type=int, default=OPTIMIZER["batch_size"])
    p.add_argument("--device", default=HYPERPARAMETERS["device"])
    p.add_argument("--out", required=True)
    args = p.parse_args()
    if args.held_out_fold not in range(-1, EMPIRICAL["folds"]):
        raise ValueError("held-out fold must be -1 or a valid fold index")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    cache = load_cache(args.cache)
    dataset = str(cache["dataset"][0])
    perturbations = cache["train_perturbations"].astype(str)
    basals = cache["train_basal_keys"].astype(str)
    descriptor_index = cache["train_descriptor_index"].astype(np.int64)
    folds = np.asarray([fold_of(dataset, item) for item in perturbations], np.int64)
    held = folds == args.held_out_fold if args.held_out_fold >= 0 else np.zeros(len(folds), bool)
    keep = ~held
    if keep.sum() == 0:
        raise RuntimeError("training fold is empty")

    descriptor_module_np = cache["descriptor_module"].astype(np.float32)
    target_module_np = cache["target_module"].astype(np.float32)
    source_for_rows = descriptor_module_np[descriptor_index]
    basal_keys, counts, source_centers, target_centers, location, scale = centers(
        source_for_rows, target_module_np, basals, perturbations, keep)
    basal_lookup = {key: i for i, key in enumerate(basal_keys)}
    basal_index = np.asarray([basal_lookup[key] for key in basals], np.int64)
    model = CoherentAligner(basal_keys, counts, source_centers, target_centers,
                            location, scale, descriptor_module_np.shape[-1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=OPTIMIZER["learning_rate"],
                                  weight_decay=OPTIMIZER["weight_decay"])
    descriptor_module = torch.from_numpy(descriptor_module_np).to(device)
    descriptor_gene = torch.from_numpy(cache["descriptor_gene"].astype(np.float32)).to(device)
    target_module = torch.from_numpy(target_module_np).to(device)
    target_gene = torch.from_numpy(cache["target_gene"].astype(np.float32)).to(device)
    control_mean = torch.from_numpy(
        cache["train_control_mean"].astype(np.float32)).to(device)
    basis = torch.from_numpy(cache["module_basis"].astype(np.float32)).to(device)
    keep_rows = np.flatnonzero(keep)
    with torch.no_grad():
        keep_t = torch.as_tensor(keep_rows, device=device)
        null = null_losses(descriptor_gene[torch.as_tensor(
            descriptor_index[keep_rows], device=device)], target_gene[keep_t],
            control_mean[keep_t])
    rows_by_basal = [np.flatnonzero(keep & (basal_index == i))
                     for i in range(len(basal_keys))]
    active_basals = [i for i, rows in enumerate(rows_by_basal) if len(rows)]
    rng = np.random.default_rng(args.seed)
    ema = {name: value.detach().clone() for name, value in model.state_dict().items()}
    checkpoints = {u for u in CHECKPOINT_UPDATES if u <= args.updates}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    lock = out / ".writer.lock"
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(descriptor, str(os.getpid()).encode())
        os.close(descriptor)
    except FileExistsError as exc:
        raise RuntimeError(f"output is locked: {out}") from exc
    started = time.perf_counter()
    history = []
    try:
        model.train()
        for update in range(1, args.updates + 1):
            basal = int(rng.choice(active_basals))
            population = rows_by_basal[basal]
            size = min(args.batch_size, len(population))
            take = rng.choice(population, size=size, replace=False)
            take_t = torch.as_tensor(take, device=device)
            desc = torch.as_tensor(descriptor_index[take], device=device)
            source_m = descriptor_module[desc]
            source_g = descriptor_gene[desc]
            prediction_m = model(source_m, torch.full(
                (size,), basal, dtype=torch.long, device=device))
            prediction_g = reconstruct_genes(prediction_m, source_m, source_g, basis)
            terms = coherent_loss(prediction_g, target_gene[take_t], null,
                                  args.variant, control_mean[take_t])
            optimizer.zero_grad(set_to_none=True)
            terms.total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), OPTIMIZER["gradient_clip"])
            optimizer.step()
            update_ema(ema, model, OPTIMIZER["ema_decay"])
            if update % 100 == 0 or update == 1:
                history.append({"update": update,
                                "total": float(terms.total.detach()),
                                "mean": float(terms.mean.detach()),
                                "positive": float(terms.positive.detach()),
                                "quantile": float(terms.quantile.detach()),
                                "geometry": float(terms.geometry.detach())})
                print(f"[{dataset} {args.variant} fold={args.held_out_fold}] "
                      f"{update}/{args.updates} loss={float(terms.total.detach()):.5f}",
                      flush=True)
            if update in checkpoints:
                state = {
                    "schema": SCHEMA_STATE, "dataset": dataset,
                    "variant": args.variant, "seed": args.seed, "update": update,
                    "held_out_fold": args.held_out_fold,
                    "cache": args.cache, "cache_sha256": digest(args.cache),
                    "basal_keys": basal_keys, "panel_counts": counts,
                    "model_state_dict": {k: v.detach().cpu() for k, v in ema.items()},
                    "null_loss": null.detach().cpu(),
                }
                torch.save(state, out / f"model_u{update}.pt")
                if args.held_out_fold == -1 and update == max(CHECKPOINT_UPDATES):
                    shutil.copy2(out / f"model_u{update}.pt",
                                 out / "model_last.pt")
        current = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(ema)
        eval_rows = np.flatnonzero(held) if args.held_out_fold >= 0 else keep_rows
        evaluation = evaluate(model, eval_rows, basal_index, keep_rows,
                              descriptor_index,
                              descriptor_module, descriptor_gene, target_gene,
                              target_module, basis, control_mean, null,
                              perturbations, args.variant, device)
        model.load_state_dict(current)
        report = {
            "schema": "r506_coherent_fit_report_v1", "dataset": dataset,
            "variant": args.variant, "seed": args.seed,
            "held_out_fold": args.held_out_fold, "updates": args.updates,
            "n_train_rows": int(keep.sum()), "n_held_rows": int(held.sum()),
            "n_train_identities": int(len(set(perturbations[keep].tolist()))),
            "panel_counts": dict(zip(basal_keys, counts)),
            "effective_ranks": {key: operator.rank for key, operator in
                                zip(basal_keys, model.operators)},
            "parameter_count": sum(p.numel() for p in model.parameters()),
            "null_loss": null.detach().cpu().tolist(), "evaluation": evaluation,
            "history": history, "elapsed_seconds": time.perf_counter() - started,
        }
        (out / "fit_report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({k: v for k, v in report.items() if k != "history"}, indent=2),
              flush=True)
    finally:
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
