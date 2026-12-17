#!/usr/bin/env python3
"""Fit only the semantic-gradient heldout layer on the reused C1 OOF table."""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from .config import HYPERPARAMETERS
from .response import SEED, digest
from .identity import SemanticIdentityResidual
from .fit_identity import IDENTITY, OPTIMIZER, update_ema
from .shrinkage import load_npz, semantic_folds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--sair-checkpoint", required=True)
    parser.add_argument("--fold", type=int, choices=range(IDENTITY["folds"]), required=True)
    parser.add_argument("--updates", type=int, default=IDENTITY["fold_updates"])
    parser.add_argument("--device", default=HYPERPARAMETERS["device"])
    parser.add_argument("--out", required=True)
    parser.add_argument("--retain-training-state", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device(args.device)
    cache = load_npz(args.cache)
    if str(cache["schema"][0]) != "r520_sair_oof_cache_v1":
        raise ValueError("expected the existing R520 OOF cache")
    dataset = str(cache["dataset"][0])
    official = torch.load(args.sair_checkpoint, map_location="cpu", weights_only=False)
    scale = torch.as_tensor(official["residual_scale"]).float().to(device)
    if official["dataset"] != dataset:
        raise ValueError("semantic checkpoint dataset mismatch")
    np.testing.assert_allclose(scale.cpu().numpy(), cache["residual_scale"], rtol=1e-6)
    identities = cache["perturbations"].astype(str)
    folds = semantic_folds(dataset, identities)
    keep = folds != args.fold
    held = np.flatnonzero(~keep)
    basals = cache["basal_keys"].astype(str)
    populations = [np.flatnonzero(keep & (basals == key))
                   for key in sorted(set(basals))]
    populations = [rows for rows in populations if len(rows)]
    if not populations or not len(held):
        raise ValueError("empty semantic fit or heldout partition")
    semantic = torch.from_numpy(cache["semantic"].astype(np.float32)).to(device)
    base = torch.from_numpy(cache["base_gene"].astype(np.float32)[:, 0]).to(device)
    target = torch.from_numpy(cache["target_delta"].astype(np.float32)).to(device)
    residual = torch.from_numpy(cache["residual_module"].astype(np.float32)).to(device)
    basis = torch.from_numpy(cache["module_basis"].astype(np.float32)).to(device)
    model = SemanticIdentityResidual(semantic.shape[1], basis.shape[1], scale).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=OPTIMIZER["learning_rate"],
                                  weight_decay=OPTIMIZER["weight_decay"])
    ema = {name: value.detach().clone() for name, value in model.state_dict().items()}
    rng = np.random.default_rng(SEED)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    lock = out / ".writer.lock"
    descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(descriptor, str(os.getpid()).encode())
    os.close(descriptor)
    started = time.perf_counter()
    history = []
    try:
        for update in range(1, args.updates + 1):
            population = populations[int(rng.integers(len(populations)))]
            rows = rng.choice(population, size=min(OPTIMIZER["batch_size"], len(population)), replace=False)
            index = torch.as_tensor(rows, device=device)
            correction, support_logits, sign_logits = model(semantic[index])
            prediction = base[index] + correction @ basis.T
            smooth = torch.nn.functional.smooth_l1_loss(prediction, target[index])
            cosine = (1 - torch.nn.functional.cosine_similarity(
                prediction, target[index], dim=-1)).mean()
            support_target = (residual[index].abs() >= scale[None]).float()
            support_loss = torch.nn.functional.binary_cross_entropy_with_logits(
                support_logits, support_target)
            sign_element = torch.nn.functional.binary_cross_entropy_with_logits(
                sign_logits, (residual[index] > 0).float(), reduction="none")
            sign_loss = (sign_element * support_target).sum() / support_target.sum().clamp_min(1)
            loss = .5 * (smooth + cosine) + IDENTITY["support_and_sign_weight"] * (support_loss + sign_loss)
            if not torch.isfinite(loss):
                raise RuntimeError("non-finite semantic heldout loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), OPTIMIZER["gradient_clip"])
            optimizer.step()
            update_ema(ema, model)
            if update == 1 or update % 100 == 0:
                item = {"update": update, "loss": float(loss.detach()),
                        "elapsed_seconds": time.perf_counter() - started}
                history.append(item)
                print(json.dumps({"dataset": dataset, "fold": args.fold, **item}), flush=True)
        raw_state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()} if args.retain_training_state else None
        model.load_state_dict(ema)
        predictions = []
        with torch.no_grad():
            for start in range(0, len(held), 256):
                predictions.append(model(semantic[held[start:start + 256]])[0].cpu().numpy())
        np.savez_compressed(out / "heldout_predictions.npz", indices=held,
                            identities=identities[held], correction=np.concatenate(predictions),
                            dataset=np.asarray([dataset]), fold=np.asarray([args.fold]),
                            cache_sha256=np.asarray([digest(args.cache)]),
                            sair_checkpoint_sha256=np.asarray([digest(args.sair_checkpoint)]))
        state = {"schema": "r525_semantic_fold_v1", "dataset": dataset,
                 "fold": args.fold, "seed": SEED, "update": args.updates,
                 "model_state_dict": {key: value.cpu() for key, value in ema.items()},
                 "residual_scale": scale.cpu(), "cache_sha256": digest(args.cache),
                 "sair_checkpoint_sha256": digest(args.sair_checkpoint)}
        if args.retain_training_state:
            state.update(raw_model_state_dict=raw_state,
                optimizer_state_dict=optimizer.state_dict(), numpy_rng=rng.bit_generator.state,
                torch_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state_all() if device.type=='cuda' else [],
                backbone_variant=str(cache.get('backbone_variant', ['c1'])[0]), config=vars(args))
        torch.save(state, out / "model.pt")
        report = {"schema": "r525_semantic_fit_report_v1", "dataset": dataset,
                  "fold": args.fold, "updates": args.updates,
                  "train_identities": sorted(set(identities[keep])),
                  "heldout_identities": sorted(set(identities[held])),
                  "heldout_gradient_overlap": 0,
                  "independence": "semantic_gradient_heldout_shared_train_representation",
                  "elapsed_seconds": time.perf_counter() - started, "history": history}
        (out / "fit_report.json").write_text(json.dumps(report, indent=2) + "\n")
    finally:
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
