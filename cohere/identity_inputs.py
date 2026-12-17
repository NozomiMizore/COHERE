#!/usr/bin/env python3
"""Build grouped-OOF C1 residual targets for COHERE-SAIR."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .config import HYPERPARAMETERS
from .response import (SCHEMA_CACHE as R505_CACHE,
                                SCHEMA_STATE as R505_STATE, SEED, CoherentAligner,
                                digest, reconstruct_genes)
from .fit_empirical import fold_of
from .identity import SCHEMA_CACHE


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("pbmc", "nadig", "sciplex3", "frangieh21", "op3", "mcfaline"), required=True)
    parser.add_argument("--cohere-cache", required=True)
    parser.add_argument("--semantic-cache", required=True)
    parser.add_argument("--oof-root", required=True)
    parser.add_argument("--update", type=int, required=True)
    parser.add_argument("--device", default=HYPERPARAMETERS["device"])
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    device = torch.device(args.device)
    original = np.load(args.cohere_cache, allow_pickle=True)
    semantic_file = np.load(args.semantic_cache, allow_pickle=True)
    try:
        base = {key: np.asarray(original[key]) for key in original.files}
        semantic = {key: np.asarray(semantic_file[key]) for key in semantic_file.files}
    finally:
        original.close(); semantic_file.close()
    if str(base["schema"][0]) != R505_CACHE:
        raise RuntimeError("unexpected C1 cache")
    if not np.array_equal(base["train_descriptor_index"],
                          semantic["train_descriptor_index"]):
        raise RuntimeError("C1/semantic train rows differ")
    perturbations = base["train_perturbations"].astype(str)
    basals = base["train_basal_keys"].astype(str)
    descriptor_index = base["train_descriptor_index"].astype(np.int64)
    descriptor_module = torch.from_numpy(
        base["descriptor_module"].astype(np.float32)).to(device)
    descriptor_gene = torch.from_numpy(
        base["descriptor_gene"].astype(np.float32)).to(device)
    basis = torch.from_numpy(base["module_basis"].astype(np.float32)).to(device)
    base_gene = np.full(base["target_gene"].shape, np.nan, np.float32)
    checkpoint_hashes = {}
    for fold in range(HYPERPARAMETERS["empirical"]["folds"]):
        rows = np.flatnonzero(np.asarray([
            fold_of(args.dataset, item) == fold for item in perturbations]))
        checkpoint = Path(args.oof_root) / f"fold_{fold}" / f"model_u{args.update}.pt"
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if (state.get("schema") != R505_STATE or state.get("variant") != "c1"
                or state.get("held_out_fold") != fold
                or state.get("update") != args.update):
            raise RuntimeError(f"OOF state mismatch: {checkpoint}")
        counts = list(map(int, state["panel_counts"]))
        zeros = np.zeros((len(counts), 7, basis.shape[1]), np.float32)
        model = CoherentAligner(list(state["basal_keys"]), counts, zeros, zeros,
                                np.zeros(3, np.float32), np.ones(3, np.float32),
                                basis.shape[1]).to(device).eval()
        model.load_state_dict(state["model_state_dict"])
        lookup = model.basal_lookup
        with torch.no_grad():
            for start in range(0, len(rows), 64):
                take = rows[start:start + 64]
                desc = torch.as_tensor(descriptor_index[take], device=device)
                source_m = descriptor_module[desc]
                source_g = descriptor_gene[desc]
                basal_index = torch.as_tensor([lookup[basals[row]] for row in take],
                                              device=device)
                predicted_m = model(source_m, basal_index)
                predicted_g = reconstruct_genes(
                    predicted_m, source_m, source_g, basis)
                base_gene[take] = predicted_g.cpu().numpy()
        checkpoint_hashes[str(fold)] = digest(checkpoint)
    if not np.isfinite(base_gene).all():
        raise RuntimeError("OOF prediction coverage is incomplete")

    target_delta = base["target_gene"].astype(np.float32)[:, 0]
    residual_gene = target_delta - base_gene[:, 0]
    residual_module = np.einsum("ig,gm->im", residual_gene,
                                base["module_basis"].astype(np.float32), optimize=True)
    identity_residual = np.stack([
        residual_module[perturbations == identity].mean(0)
        for identity in sorted(set(perturbations.tolist()))])
    residual_location = np.median(identity_residual, axis=0)
    residual_scale = (1.4826 * np.median(
        np.abs(identity_residual - residual_location[None]), axis=0)).astype(np.float32)
    residual_scale = np.maximum(residual_scale, HYPERPARAMETERS["identity"]["residual_scale_floor"])
    row_semantic = semantic["descriptor_semantic"].astype(np.float32)[descriptor_index]
    source_free = semantic["descriptor_source_count"][descriptor_index] == 0
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.with_name(out.name + ".tmp.npz")
    np.savez_compressed(
        temporary, schema=np.asarray([SCHEMA_CACHE]), dataset=np.asarray([args.dataset]),
        seed=np.asarray([SEED]), selected_c1_update=np.asarray([args.update]),
        cohere_cache=np.asarray([args.cohere_cache]),
        cohere_cache_sha256=np.asarray([digest(args.cohere_cache)]),
        semantic_cache=np.asarray([args.semantic_cache]),
        semantic_cache_sha256=np.asarray([digest(args.semantic_cache)]),
        perturbations=perturbations, basal_keys=basals,
        base_gene=base_gene.astype(np.float16),
        target_delta=target_delta.astype(np.float16),
        residual_module=residual_module.astype(np.float16),
        residual_location=residual_location.astype(np.float32),
        residual_scale=residual_scale, semantic=row_semantic.astype(np.float16),
        source_free=source_free, module_basis=base["module_basis"].astype(np.float32),
        oof_checkpoint_hashes=np.asarray([json.dumps(checkpoint_hashes, sort_keys=True)]))
    temporary.replace(out)
    report = {"schema": "r520_sair_oof_cache_report_v1", "dataset": args.dataset,
              "n_rows": len(perturbations),
              "n_identities": len(set(perturbations.tolist())),
              "source_free_rows": int(source_free.sum()),
              "selected_c1_update": args.update,
              "residual_scale_min": float(residual_scale.min()),
              "residual_scale_median": float(np.median(residual_scale)),
              "residual_scale_max": float(residual_scale.max()),
              "all_rows_oof": True}
    out.with_suffix(".report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
