#!/usr/bin/env python3
"""Fit the bounded semantic identity residual on grouped-OOF C1 residuals."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from .config import HYPERPARAMETERS, TRAINING
from .response import SEED, digest
from .identity import SCHEMA_CACHE, SCHEMA_STATE, SemanticIdentityResidual


OPTIMIZER = HYPERPARAMETERS["adapter_optimizer"]
IDENTITY = HYPERPARAMETERS["identity"]
CHECKPOINT_UPDATES = {update for profile in TRAINING["datasets"].values()
                      for update in profile["identity_candidates"]}


def update_ema(ema: dict[str, torch.Tensor], model: torch.nn.Module,
               decay: float = OPTIMIZER["ema_decay"]) -> None:
    with torch.no_grad():
        for name, value in model.state_dict().items():
            if name not in ema or not torch.is_floating_point(value):
                ema[name] = value.detach().clone()
            else:
                ema[name].mul_(decay).add_(value.detach(), alpha=1 - decay)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--updates", type=int, default=max(CHECKPOINT_UPDATES))
    parser.add_argument("--batch-size", type=int, default=OPTIMIZER["batch_size"])
    parser.add_argument("--device", default=HYPERPARAMETERS["device"])
    parser.add_argument("--out", required=True)
    parser.add_argument("--retain-training-state", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(SEED); np.random.seed(SEED)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED)
    device = torch.device(args.device)
    z = np.load(args.cache, allow_pickle=True)
    try:
        cache = {key: np.asarray(z[key]) for key in z.files}
    finally:
        z.close()
    if str(cache["schema"][0]) != SCHEMA_CACHE:
        raise RuntimeError("unexpected R520 cache")
    dataset = str(cache["dataset"][0])
    semantic = torch.from_numpy(cache["semantic"].astype(np.float32)).to(device)
    base_delta = torch.from_numpy(cache["base_gene"].astype(np.float32)[:, 0]).to(device)
    target_delta = torch.from_numpy(cache["target_delta"].astype(np.float32)).to(device)
    residual_module = torch.from_numpy(
        cache["residual_module"].astype(np.float32)).to(device)
    scale = torch.from_numpy(cache["residual_scale"].astype(np.float32)).to(device)
    basis = torch.from_numpy(cache["module_basis"].astype(np.float32)).to(device)
    model = SemanticIdentityResidual(semantic.shape[1], basis.shape[1], scale).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=OPTIMIZER["learning_rate"],
                                  weight_decay=OPTIMIZER["weight_decay"])
    basals = cache["basal_keys"].astype(str)
    rows_by_basal = [np.flatnonzero(basals == basal) for basal in sorted(set(basals))]
    rng = np.random.default_rng(SEED)
    ema = {name: value.detach().clone() for name, value in model.state_dict().items()}
    history = []
    checkpoints = {u for u in CHECKPOINT_UPDATES if u <= args.updates}
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    lock = out / ".writer.lock"
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(descriptor, str(os.getpid()).encode()); os.close(descriptor)
    except FileExistsError as exc:
        raise RuntimeError(f"output is locked: {out}") from exc
    started = time.perf_counter()
    identity_weight = IDENTITY["support_and_sign_weight"]
    try:
        for update in range(1, args.updates + 1):
            population = rows_by_basal[int(rng.integers(len(rows_by_basal)))]
            take = rng.choice(population, size=min(args.batch_size, len(population)),
                              replace=False)
            index = torch.as_tensor(take, device=device)
            correction, support_logits, sign_logits = model(semantic[index])
            prediction = base_delta[index] + torch.einsum(
                "bm,gm->bg", correction, basis)
            smooth = torch.nn.functional.smooth_l1_loss(prediction, target_delta[index])
            cosine = (1 - torch.nn.functional.cosine_similarity(
                prediction, target_delta[index], dim=-1)).mean()
            main_loss = .5 * (smooth + cosine)
            residual = residual_module[index]
            support_target = (residual.abs() >= scale[None]).float()
            support_loss = torch.nn.functional.binary_cross_entropy_with_logits(
                support_logits, support_target)
            sign_element = torch.nn.functional.binary_cross_entropy_with_logits(
                sign_logits, (residual > 0).float(), reduction="none")
            sign_loss = (sign_element * support_target).sum() / support_target.sum().clamp_min(1)
            loss = main_loss + identity_weight * support_loss + identity_weight * sign_loss
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f"nonfinite semantic loss at {update}")
            optimizer.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), OPTIMIZER["gradient_clip"])
            optimizer.step(); update_ema(ema, model)
            if update == 1 or update % 100 == 0:
                item = {"update": update, "total": float(loss.detach()),
                        "mean": float(main_loss.detach()),
                        "support": float(support_loss.detach()),
                        "sign": float(sign_loss.detach())}
                history.append(item)
                print(f"[{dataset} SAIR] {update}/{args.updates} loss={item['total']:.5f}",
                      flush=True)
            if update in checkpoints:
                state = {"schema": SCHEMA_STATE, "dataset": dataset,
                         "variant": "sair", "seed": SEED,
                         "update": update, "cache": args.cache,
                         "cache_sha256": digest(args.cache),
                         "semantic_cache": str(cache["semantic_cache"][0]),
                         "semantic_cache_sha256": str(cache["semantic_cache_sha256"][0]),
                         "selected_c1_update": int(cache["selected_c1_update"][0]),
                         "model_state_dict": {k: v.detach().cpu() for k, v in ema.items()},
                         "residual_scale": scale.detach().cpu()}
                if args.retain_training_state:
                    state.update(
                        backbone_variant=str(cache.get('backbone_variant', ['c1'])[0]),
                        raw_model_state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},
                        optimizer_state_dict=optimizer.state_dict(), numpy_rng=rng.bit_generator.state,
                        torch_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state_all() if device.type=='cuda' else [],
                        config=vars(args))
                torch.save(state, out / f"model_u{update}.pt")
                if update == max(CHECKPOINT_UPDATES) or (args.retain_training_state and update == args.updates):
                    shutil.copy2(out / f"model_u{update}.pt", out / "model_last.pt")
        report = {"schema": "r521_sair_fit_report_v1", "dataset": dataset,
                  "seed": SEED, "updates": args.updates,
                  "n_rows": len(basals), "n_basals": len(rows_by_basal),
                  "parameter_count": sum(p.numel() for p in model.parameters()),
                  "history": history, "elapsed_seconds": time.perf_counter() - started}
        (out / "fit_report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({k: v for k, v in report.items() if k != "history"}, indent=2))
    finally:
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
