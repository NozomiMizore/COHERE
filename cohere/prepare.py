"""Project prepared train-only response descriptors into the registered basis."""

import argparse
from pathlib import Path

import numpy as np

from .response import SCHEMA_CACHE, huber_center


def prepare(dataset, responses, output):
    with np.load(responses, allow_pickle=False) as data:
        basis = data["module_basis"].astype(np.float32)
        statistics = data["source_statistics"].astype(np.float32)
        offsets = data["source_offsets"]
        index = data["source_indices"]
        target = data["target_gene"].astype(np.float16)
        train_index = data["train_descriptor_index"]
        count = len(data["descriptor_keys"])
        if (len(offsets) != count + 1 or offsets[0] != 0 or offsets[-1] != len(index)
                or np.any(np.diff(offsets) < 0) or np.any(index < 0) or np.any(index >= len(statistics))):
            raise ValueError("Invalid descriptor-to-source mapping")
        if statistics.shape[1:] != (7, basis.shape[0]) or target.shape[1:] != statistics.shape[1:]:
            raise ValueError("Response descriptors require seven channels on the basis gene axis")
        source = np.zeros((count, 7, basis.shape[0]), np.float16)
        for row, (lo, hi) in enumerate(zip(offsets[:-1], offsets[1:])):
            if hi > lo:
                source[row] = huber_center(statistics[index[lo:hi]])
        source_projection = np.einsum("icg,gm->icm", source.astype(np.float32), basis, optimize=True)
        target_projection = np.einsum("icg,gm->icm", target.astype(np.float32), basis, optimize=True)
        axis = {key: data[key] for key in ("hvg_indices", "train_keys") if key in data}
        output.mkdir(parents=True, exist_ok=False)
        np.savez_compressed(output / "empirical.npz", schema=[SCHEMA_CACHE], dataset=[dataset],
                            gene_names=data["gene_names"], module_basis=basis,
                            descriptor_keys=data["descriptor_keys"], descriptor_gene=source,
                            descriptor_module=source_projection, target_gene=target,
                            target_module=target_projection, train_descriptor_index=train_index,
                            train_perturbations=data["train_perturbations"], train_basal_keys=data["train_basal_keys"],
                            train_control_mean=data["train_control_mean"].astype(np.float16), **axis)
        np.savez_compressed(output / "identity.npz", train_descriptor_index=train_index,
                            descriptor_source_count=np.diff(offsets), descriptor_semantic=data["descriptor_semantic"])
        np.savez_compressed(output / "shrinkage.npz", perturbations=data["train_perturbations"],
                            basal_keys=data["train_basal_keys"],
                            control_mean=data["shrinkage_control_mean"].astype(np.float32),
                            target_delta=data["shrinkage_target_delta"].astype(np.float32))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset")
    parser.add_argument("responses", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    prepare(args.dataset, args.responses, args.out)
