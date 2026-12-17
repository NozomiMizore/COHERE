"""Evaluate matching predicted and measured log1p populations in the paper coordinates."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import pandas as pd
from .evaluation_runtime import PAPER_POLARS_THREADS, paper_rank_environment
from .measure import native_es, _pds

ROOT = Path(__file__).resolve().parents[1]
METRICS = json.loads((ROOT / "configs/metrics.json").read_text())
PRIMARY = ("pbmc", "nadig")
DATASETS = (*PRIMARY, "sciplex3", "frangieh21", "op3", "mcfaline")


def aggregate(frame, dataset):
    cols = list(METRICS.values())
    if frame.duplicated(["context", "identity"]).any():
        raise ValueError("Repeated evaluation unit")
    if dataset in PRIMARY:
        return frame[cols].mean()
    return frame.groupby("context")[cols].mean().mean()


def evaluate(pred_path, real_path, dataset, control, out, workers=1):
    if workers < 1:
        raise ValueError('workers must be positive')
    if dataset not in PRIMARY:
        from .external_eval import evaluate_external
        return evaluate_external(pred_path, real_path, control, out, workers, METRICS)
    # An initialized Polars pool cannot be resized in place.
    polars = sys.modules.get("polars")
    if polars is not None and polars.thread_pool_size() != PAPER_POLARS_THREADS:
        subprocess.run([sys.executable, "-m", "cohere.evaluate", "cells", dataset,
                        str(pred_path), str(real_path), "--control", control, "--out", str(out)],
                       env=paper_rank_environment(), check=True)
        return
    os.environ["POLARS_MAX_THREADS"] = str(PAPER_POLARS_THREADS)
    import polars as pl
    if pl.thread_pool_size() != PAPER_POLARS_THREADS:
        raise RuntimeError(f"DE ranking requires a fresh {PAPER_POLARS_THREADS}-thread Polars pool")
    import anndata as ad
    from scipy import sparse
    from .de import prepare_control, frame
    from .bulk import official_rows, normalization_info

    pred = ad.read_h5ad(pred_path, backed="r")
    real = ad.read_h5ad(real_path, backed="r")

    def read(matrix, rows):
        value = matrix[rows]
        return np.asarray(value.toarray() if sparse.issparse(value) else value, np.float32)

    def genes_of(data):
        return np.asarray(data.var.get("gene_name", data.var_names)).astype(str)

    try:
        genes = genes_of(real)
        np.testing.assert_array_equal(genes, genes_of(pred))
        if len(set(genes)) != len(genes) or real.shape != pred.shape:
            raise ValueError("Gene order and matched population shapes required")
        labels = real.obs["condition"].astype(str).to_numpy()
        np.testing.assert_array_equal(labels, pred.obs["condition"].astype(str))
        donors = real.obs["donor"].astype(str).to_numpy()
        np.testing.assert_array_equal(donors, pred.obs["donor"].astype(str))
        contexts = np.full(len(labels), "") if dataset in PRIMARY else donors
        groups = []
        for context in sorted(set(contexts)):
            mask = contexts == context
            ci = np.flatnonzero(mask & (labels == control))
            if not len(ci):
                raise ValueError(f"Missing matched controls in {context}")
            ctrl = read(real.X, ci)
            for start in range(0, len(ci), 2048):
                np.testing.assert_array_equal(
                    ctrl[start : start + 2048], read(pred.X, ci[start : start + 2048])
                )
            ref = prepare_control(ctrl)
            info = normalization_info(ctrl)
            control_mean = ctrl.mean(0, dtype=np.float64)
            rows, px, rx = [], [], []
            identities = sorted(set(labels[mask]) - {control})
            for identity in identities:
                ix = np.flatnonzero(mask & (labels == identity))
                p, t = read(pred.X, ix), read(real.X, ix)
                dp, ps = frame(p, ref, genes, identity)
                dr, rs = frame(t, ref, genes, identity)
                result, _, _ = official_rows(identity, genes, p, t, ctrl, dp, dr, info)
                row = result.to_dicts()[0]
                rows.append(dict(row, context=context, identity=identity))
                px.append(p.mean(0, dtype=np.float64) - control_mean)
                rx.append(t.mean(0, dtype=np.float64) - control_mean)
            group = pd.DataFrame(rows)
            group["de_spearman_sig"] = native_es(group.de_nsig_counts_real, group.de_nsig_counts_pred)
            for metric, name in [("manhattan", "l1"), ("euclidean", "l2"), ("cosine", "cosine")]:
                group["discrimination_score_" + name] = _pds(
                    np.stack(rx), np.stack(px), genes, identities, metric
                )
            groups.append(group)
        units = pd.concat(groups).rename(columns=METRICS)
        out.mkdir(parents=True, exist_ok=False)
        units[["context", "identity", *METRICS.values()]].to_csv(out / "units.csv", index=False)
        aggregate(units, dataset).to_csv(out / "summary.csv", header=["value"])
    finally:
        pred.file.close()
        real.file.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    run = actions.add_parser("cells")
    run.add_argument("dataset", choices=DATASETS)
    run.add_argument("prediction", type=Path)
    run.add_argument("truth", type=Path)
    run.add_argument("--control", required=True)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--workers", type=int, default=1)
    replay = actions.add_parser("rescore-overlap", help="Recompute external DEOver and DEPrec from retained DE tables")
    replay.add_argument("evaluation", type=Path)
    replay.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.action == "rescore-overlap":
        from .external_eval import rescore_overlap
        rescore_overlap(args.evaluation, args.out, METRICS)
    else:
        evaluate(args.prediction, args.truth, args.dataset, args.control, args.out, args.workers)
