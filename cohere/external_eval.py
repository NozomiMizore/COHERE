"""Population-wise native Cell-Eval scoring for external benchmarks."""

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import json
from pathlib import Path
import subprocess
import sys

import anndata as ad
import numpy as np
import pandas as pd

from sklearn.metrics import pairwise_distances

from .evaluation_runtime import EXTERNAL_DE_THREADS, PAPER_POLARS_THREADS, paper_rank_environment
from .measure import native_es

SHARED = {}


def paper_overlap(directory, tasks):
    """Recompute both top-k metrics using the paper's two-thread DE replay."""
    # Isolate the native ranker so the caller's Polars pool cannot affect ties.
    result = subprocess.run([sys.executable, "-m", "cohere.external_eval", str(directory)],
                            input=json.dumps(tasks), text=True, stdout=subprocess.PIPE,
                            env=paper_rank_environment(), check=True)
    return pd.DataFrame(json.loads(result.stdout), columns=["DEOver", "DEPrec"])


def write_external_summary(units, out, metrics):
    units.to_csv(out / "units.csv", index=False)
    columns = [name for name in metrics.values() if name != "ES"]
    means = units.groupby("context")[columns].mean()
    means["ES"] = units.groupby("context")["ES"].first()
    means.mean().to_csv(out / "summary.csv", header=["value"])
    identity = units.groupby("identity")[columns].mean().mean()
    identity.loc["ES"] = means["ES"].mean()
    identity.to_csv(out / "identity-summary.csv", header=["value"])


def rescore_overlap(source, out, metrics):
    units = pd.read_csv(source / "units.csv", float_precision="round_trip")
    tasks = list(units[["context", "identity"]].itertuples(index=False, name=None))
    units[["DEOver", "DEPrec"]] = paper_overlap(source / "cell_eval_out", tasks)
    out.mkdir(parents=True, exist_ok=False)
    write_external_summary(units, out, metrics)


def _disable_quadratic_metrics() -> None:
    import cell_eval.metrics  # noqa: F401
    from cell_eval.metrics._impl import metrics_registry
    for name in ("edistance", "pearson_edistance", "clustering_agreement"):
        metrics_registry.metrics.pop(name, None)


def _worker(task: tuple[str, str]) -> dict:
    context, perturbation = task
    pred = ad.read_h5ad(SHARED["pred_path"], backed="r")
    real = ad.read_h5ad(SHARED["real_path"], backed="r")
    try:
        labels = SHARED["labels"]
        contexts = SHARED["contexts"]
        target = np.flatnonzero((labels == perturbation) & (contexts == context))
        control = np.flatnonzero((labels == SHARED["control"]) & (contexts == context))
        if not len(target) or not len(control):
            raise RuntimeError(f"empty target/control for {context}|{perturbation}")
        take = np.concatenate((target, control))
        p_sub = pred[take].to_memory()
        r_sub = real[take].to_memory()
        if "gene_name" in p_sub.var:
            names = p_sub.var["gene_name"].astype(str).to_numpy()
            p_sub.var_names = names
            r_sub.var_names = names
        _disable_quadratic_metrics()
        from cell_eval import MetricsEvaluator
        evaluator = MetricsEvaluator(
            p_sub, r_sub, pert_col="condition", control_pert=SHARED["control"],
            outdir=str(Path(SHARED["out"]) / "cell_eval_out" / context / perturbation),
            num_threads=SHARED["num_threads"],
        )
        result, _ = evaluator.compute(profile="full", write_csv=False)
        frame = result.to_pandas()
        if len(frame) != 1:
            raise RuntimeError(f"expected one Cell-Eval row, got {len(frame)}")
        n_target = len(target)
        pred_effect = np.asarray(
            p_sub.X[:n_target].mean(0) - p_sub.X[n_target:].mean(0),
            dtype=np.float64).ravel()
        real_effect = np.asarray(
            r_sub.X[:n_target].mean(0) - r_sub.X[n_target:].mean(0),
            dtype=np.float64).ravel()
        return {"context": context, "perturbation": perturbation,
                "row": frame.iloc[0].to_dict(), "pred_effect": pred_effect,
                "real_effect": real_effect, "n_target": n_target,
                "n_control": len(control)}
    finally:
        pred.file.close()
        real.file.close()


def _pds(real: np.ndarray, pred: np.ndarray, genes: np.ndarray,
         perturbations: list[str], metric: str) -> np.ndarray:
    values = np.empty(len(perturbations), np.float64)
    for index, perturbation in enumerate(perturbations):
        include = np.flatnonzero(genes != perturbation)
        distances = pairwise_distances(real[:, include], pred[index:index + 1, include],
                                       metric=metric).ravel()
        order = np.argsort(distances, kind="stable")
        rank = int(np.flatnonzero(order == index)[0])
        values[index] = 1.0 - rank / len(perturbations)
    return values


def evaluate_external(pred_path, real_path, control, out, workers, metrics):
    with_adatas = []
    try:
        with_adatas.append(ad.read_h5ad(pred_path, backed="r"))
        with_adatas.append(ad.read_h5ad(real_path, backed="r"))
        pred, real = with_adatas
        def genes_of(data):
            return np.asarray(data.var.get("gene_name", data.var_names)).astype(str)
        genes = genes_of(pred)
        np.testing.assert_array_equal(genes, genes_of(real))
        if pred.shape != real.shape or len(set(genes)) != len(genes):
            raise ValueError("Prediction and truth must share a unique gene axis and shape")
        labels = pred.obs["condition"].astype(str).to_numpy()
        contexts = pred.obs["donor"].astype(str).to_numpy()
        np.testing.assert_array_equal(labels, real.obs["condition"].astype(str))
        np.testing.assert_array_equal(contexts, real.obs["donor"].astype(str))
    finally:
        for data in with_adatas:
            data.file.close()
    tasks = sorted(set(zip(contexts[labels != control], labels[labels != control])))
    if not tasks:
        raise ValueError("No target populations")
    out.mkdir(parents=True, exist_ok=False)
    SHARED.update(out=str(out), pred_path=str(pred_path), real_path=str(real_path),
                  labels=labels, contexts=contexts, control=control, num_threads=EXTERNAL_DE_THREADS)
    try:
        if workers == 1:
            records = [_worker(task) for task in tasks]
        else:
            with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
                records = list(pool.map(_worker, tasks))
    finally:
        SHARED.clear()
    frame = pd.DataFrame([dict(r["row"], context=r["context"], identity=r["perturbation"],
                               n_target=r["n_target"], n_control=r["n_control"]) for r in records])
    for context in sorted(set(frame.context)):
        indices = np.flatnonzero(frame.context.to_numpy() == context)
        predicted = np.stack([records[i]["pred_effect"] for i in indices])
        observed = np.stack([records[i]["real_effect"] for i in indices])
        names = frame.iloc[indices].identity.tolist()
        for metric, tag in (("manhattan", "l1"), ("euclidean", "l2"), ("cosine", "cosine")):
            frame.loc[indices, "discrimination_score_" + tag] = _pds(observed, predicted, genes, names, metric)
        frame.loc[indices, "de_spearman_sig"] = native_es(frame.iloc[indices].de_nsig_counts_real,
                                                         frame.iloc[indices].de_nsig_counts_pred)
    units = frame.rename(columns=metrics)
    units[["DEOver", "DEPrec"]] = paper_overlap(out / "cell_eval_out", tasks)
    write_external_summary(units, out, metrics)


if __name__ == "__main__":
    import logging
    import polars as pl
    from cell_eval._types._de import initialize_de_comparison

    logging.disable(logging.CRITICAL)
    if pl.thread_pool_size() != PAPER_POLARS_THREADS:
        raise RuntimeError(f"DE ranking requires a fresh {PAPER_POLARS_THREADS}-thread Polars pool")
    directory = Path(sys.argv[1])
    overlaps = []
    for context, perturbation in json.load(sys.stdin):
        root = directory / context / perturbation
        real = pl.read_csv(root / "real_de.csv", infer_schema_length=None)
        pred = pl.read_csv(root / "pred_de.csv", infer_schema_length=None)
        comparison = initialize_de_comparison(real, pred)
        overlaps.append([comparison.compute_overlap(None, metric=metric)[perturbation]
                         for metric in ("overlap", "precision")])
    print(json.dumps(overlaps))

