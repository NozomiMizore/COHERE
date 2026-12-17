"""Build SciPlex3 and Frangieh21 cohorts and queries from the registered split."""

import argparse
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

from .config import HYPERPARAMETERS
from .io import bounded_rows
from .response import SCALE, SEED


CONTEXT = {"sciplex3": "cell_type", "frangieh21": "treatment"}


def split_labels(path, obs_names):
    split = pd.read_csv(path, header=None, names=["cell", "split"], dtype=str)
    labels = split.set_index("cell", verify_integrity=True)["split"]
    if len(labels) != len(obs_names) or not obs_names.isin(labels.index).all():
        raise ValueError("Fixed split and H5AD cell IDs differ")
    aligned = labels.loc[obs_names].to_numpy()
    if set(aligned) != {"train", "val", "test"}:
        raise ValueError("Unexpected split labels")
    return aligned


def population_rows(dataset, split_name, aligned, contexts, perturbations, data):
    rng = np.random.default_rng(SEED)
    batch = data.obs["plate"].astype(str).to_numpy() if dataset == "sciplex3" else None
    control = perturbations == "control"
    for name, label in (("validation", "val"), ("test", "test")):
        use = (aligned == label) & ~control
        for ctx, pert in sorted(set(zip(contexts[use], perturbations[use]))):
            rows = np.flatnonzero((aligned == label) & (contexts == ctx) & (perturbations == pert))
            pool = np.flatnonzero((aligned == "train") & control & (contexts == ctx))
            if batch is None:
                anchors = rng.choice(pool, len(rows), replace=True)
            else:
                anchors = np.empty_like(rows)
                for plate in sorted(set(batch[rows])):
                    positions = np.flatnonzero(batch[rows] == plate)
                    anchors[positions] = rng.choice(pool[batch[pool] == plate], len(positions), replace=True)
            if name == split_name:
                yield f"{pert}|{ctx}", rows, anchors
        if name == split_name:
            return


def prepare(dataset, h5ad, split, observations, out, split_name="test", manifest=None):
    with np.load(observations / "empirical.npz", allow_pickle=True) as empirical:
        columns = empirical["hvg_indices"]
        genes = empirical["gene_names"].astype(str)
        basis = empirical["module_basis"]
        keys = empirical["train_keys"].astype(str)
        descriptor_keys = empirical["descriptor_keys"].astype(str)
        source = empirical["descriptor_gene"]
        projected = empirical["descriptor_module"]
        if str(empirical["dataset"][0]) != dataset:
            raise ValueError("Empirical input dataset differs")
    with np.load(observations / "identity.npz", allow_pickle=True) as identity:
        embeddings = identity["descriptor_semantic"]
    descriptor_index = {key: i for i, key in enumerate(descriptor_keys)}
    data = ad.read_h5ad(h5ad, backed="r")
    try:
        axis = data.var.iloc[columns]
        np.testing.assert_array_equal(genes, axis.get("gene_name", axis.get("gene_symbol", axis.index)).astype(str))
        aligned = split_labels(split, data.obs_names)
        contexts = data.obs[CONTEXT[dataset]].to_numpy(dtype=str)
        perturbations = data.obs["condition"].to_numpy(dtype=str)
        control = perturbations == "control"
        train = aligned == "train"
        rng = np.random.default_rng(SEED)
        cohort_context = np.asarray([key.split("\x1f", 1)[0] for key in keys])
        unique, group = np.unique(cohort_context, return_inverse=True)

        cohort_size = HYPERPARAMETERS["ordering"]["external_cohort_size"]
        train_fraction = HYPERPARAMETERS["ordering"]["external_train_fraction"]

        def sample(mask):
            rows = np.flatnonzero(mask)
            return bounded_rows(data.X, rng.choice(rows, cohort_size, replace=len(rows) < cohort_size), columns)

        controls = np.stack([sample(train & control & (contexts == ctx)) for ctx in unique])
        targets = []
        for key in keys:
            ctx, pert = key.split("\x1f", 1)
            targets.append(sample(train & (contexts == ctx) & (perturbations == pert)))
        train_rows = np.sort(rng.permutation(len(keys))[:round(train_fraction * len(keys))])
        out.mkdir(parents=True, exist_ok=False)
        np.savez(out / "cohorts.npz", target_cells=np.stack(targets), ctrl_cells=controls,
                 basal_inverse=group, cells_per_context=[cohort_size], train_rows=train_rows)
        groups = list(population_rows(dataset, split_name, aligned, contexts, perturbations, data))
        if manifest is not None:
            with np.load(manifest, allow_pickle=True) as populations:
                if (str(populations["dataset"][0]) != dataset
                        or str(populations["split"][0]) != split_name):
                    raise ValueError("Population manifest dataset or split differs")
                np.testing.assert_array_equal([entry[0] for entry in groups], populations["context_keys"].astype(str))
                for (_, rows, anchors), expected_rows, expected_anchors in zip(
                        groups, populations["context_cell_indices"], populations["context_anchor_indices"], strict=True):
                    np.testing.assert_array_equal(rows, expected_rows)
                    np.testing.assert_array_equal(anchors, expected_anchors)
        split_mask = aligned == ("val" if split_name == "validation" else "test")
        control_ids = np.flatnonzero(split_mask & control)
        queries = out / "queries"
        queries.mkdir()
        np.savez(queries / "axis.npz", columns=columns, genes=genes, controls=control_ids,
                 donors=contexts[control_ids], cell_types=data.obs.iloc[control_ids]["cell_type"].astype(str).to_numpy(dtype=str),
                 module_basis=basis)
        train_control = {ctx: bounded_rows(data.X, np.flatnonzero(train & control & (contexts == ctx)), columns)
                         .mean(0, dtype=np.float64) / SCALE for ctx in set(contexts[control_ids])}
        roster = []
        for i, (key, rows, anchors) in enumerate(groups):
            pert, ctx = key.split("|", 1)
            index = descriptor_index[f"{ctx}\x1f{pert}"]
            name = f"{i:05d}.npz"
            np.savez(queries / name, key=key, context=ctx, output_context=ctx, identity=pert,
                     source=source[index], source_module=projected[index], identity_features=embeddings[index],
                     control_mean=train_control[ctx], targets=rows, anchor_ids=anchors)
            roster.append(dict(file=name, cells=len(rows)))
        (queries / "roster.json").write_text(json.dumps(dict(dataset=dataset, control="control", queries=roster),
                                                       indent=2) + "\n", encoding="utf8")
    finally:
        data.file.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=CONTEXT)
    for name in ("h5ad", "split", "observations", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--partition", choices=("validation", "test"), default="test")
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()
    prepare(args.dataset, args.h5ad, args.split, args.observations, args.out, args.partition, args.manifest)
