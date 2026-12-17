from __future__ import annotations
import time
from pathlib import Path
from typing import Iterator
import numpy as np
import pandas as pd
import h5py
from scipy import sparse


def log(msg: str) -> None:
    print(f"[COHERE {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def write_streaming_pair_h5ad(
    pred_path: str,
    real_path: str,
    var_df: pd.DataFrame,
    context_iterator: Iterator[
        tuple[np.ndarray, np.ndarray, list[str], list[str], list[str], list[str]]
    ],
    ctrl_cells: np.ndarray,
    ctrl_obs_rows: pd.DataFrame,
    n_total: int,
    n_genes: int,
    dtype=np.float32,
) -> dict:
    """Write matched prediction/truth bundles in one streaming pass.

    The all-real PBMC protocol contains millions of target cells.  Writing the
    two bundles independently would either require retaining every generated
    block in RAM or running the model twice.  This writer keeps the target
    ordering identical between files and appends the same full control pool to
    both, while retaining the ordinary AnnData HDF5 layout used by Cell-Eval.
    """
    n_ctrl = int(ctrl_cells.shape[0])
    grand_total = int(n_total) + n_ctrl
    for path in (pred_path, real_path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)

    log(
        f"paired write: {grand_total} cells x {n_genes} genes to pred + real "
        f"({2 * grand_total * n_genes * np.dtype(dtype).itemsize / 1e9:.2f} GB)"
    )
    obs_pert: list[str] = []
    obs_donor: list[str] = []
    obs_ctype: list[str] = []
    obs_cyt: list[str] = []
    obs_names: list[str] = []
    str_dtype = h5py.string_dtype(encoding="utf-8")

    def _init_file(path: str) -> tuple[h5py.File, h5py.Dataset]:
        handle = h5py.File(path, "w")
        dataset = handle.create_dataset(
            "X",
            shape=(grand_total, n_genes),
            dtype=dtype,
            chunks=(min(2048, grand_total), n_genes),
        )
        return handle, dataset

    pred_file, pred_x = _init_file(pred_path)
    real_file, real_x = _init_file(real_path)
    try:
        write_pos = 0
        chunk_count = 0
        for (
            pred_cells,
            real_cells,
            pert_labels,
            donor_labels,
            ctype_labels,
            cytokine_labels,
        ) in context_iterator:
            n = int(pred_cells.shape[0])
            if real_cells.shape != pred_cells.shape:
                raise ValueError(f"pred/real shape mismatch: {pred_cells.shape} vs {real_cells.shape}")
            if (
                n != len(pert_labels)
                or n != len(donor_labels)
                or n != len(ctype_labels)
                or n != len(cytokine_labels)
            ):
                raise ValueError("context labels do not match streamed cell count")
            pred_x[write_pos : write_pos + n, :] = pred_cells.astype(dtype, copy=False)
            real_x[write_pos : write_pos + n, :] = real_cells.astype(dtype, copy=False)
            obs_pert.extend(pert_labels)
            obs_donor.extend(donor_labels)
            obs_ctype.extend(ctype_labels)
            obs_cyt.extend(cytokine_labels)
            obs_names.extend(f"cell_{i}" for i in range(write_pos, write_pos + n))
            write_pos += n
            chunk_count += 1
            if chunk_count % 500 == 0:
                log(f"  wrote {chunk_count} contexts ({write_pos} target cells)")

        if write_pos != int(n_total):
            raise RuntimeError(f"target count mismatch: wrote {write_pos}, expected {n_total}")

        log(f"  appending shared ctrl pool ({n_ctrl} cells)")
        ctrl = ctrl_cells.astype(dtype, copy=False)
        pred_x[write_pos : write_pos + n_ctrl, :] = ctrl
        real_x[write_pos : write_pos + n_ctrl, :] = ctrl
        ctrl_pert = (
            ctrl_obs_rows["condition"].astype(str).tolist()
            if "condition" in ctrl_obs_rows
            else ctrl_obs_rows["cytokine"].astype(str).tolist()
        )
        obs_pert.extend(ctrl_pert)
        obs_donor.extend(ctrl_obs_rows["donor"].astype(str).tolist())
        obs_ctype.extend(ctrl_obs_rows["cell_type"].astype(str).tolist())
        obs_cyt.extend(ctrl_obs_rows["cytokine"].astype(str).tolist())
        obs_names.extend(f"cell_{i}" for i in range(write_pos, grand_total))

        if len(obs_pert) != grand_total:
            raise RuntimeError(f"obs count mismatch: {len(obs_pert)} != {grand_total}")

        var_names = var_df.index.astype(str).tolist()
        for handle in (pred_file, real_file):
            obs_group = handle.create_group("obs")
            obs_columns = {
                "condition": obs_pert,
                "pert_col": obs_pert,
                "cytokine": obs_cyt,
                "donor": obs_donor,
                "cell_type": obs_ctype,
                "_index": obs_names,
            }
            for name, values in obs_columns.items():
                obs_group.create_dataset(name, data=np.asarray(values, dtype=object), dtype=str_dtype)
            obs_group.attrs["_index"] = "_index"
            obs_group.attrs["column-order"] = np.asarray(
                ["condition", "pert_col", "cytokine", "donor", "cell_type"],
                dtype=object,
            )
            obs_group.attrs["encoding-type"] = "dataframe"
            obs_group.attrs["encoding-version"] = "0.2.0"
            var_group = handle.create_group("var")
            var_group.create_dataset("_index", data=np.asarray(var_names, dtype=object), dtype=str_dtype)
            if "gene_name" in var_df.columns:
                var_group.create_dataset(
                    "gene_name",
                    data=np.asarray(var_df["gene_name"].astype(str), dtype=object),
                    dtype=str_dtype,
                )
            if "highly_variable" in var_df.columns:
                var_group.create_dataset(
                    "highly_variable",
                    data=var_df["highly_variable"].to_numpy(dtype=bool),
                    dtype=bool,
                )
            var_columns = [name for name in ("gene_name", "highly_variable") if name in var_df.columns]
            var_group.attrs["_index"] = "_index"
            var_group.attrs["column-order"] = np.asarray(var_columns, dtype=object)
            var_group.attrs["encoding-type"] = "dataframe"
            var_group.attrs["encoding-version"] = "0.2.0"
            uns_group = handle.create_group("uns")
            uns_group.attrs["streamed_by"] = "scara.io.write_streaming_pair_h5ad"
            uns_group.attrs["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
    finally:
        pred_file.close()
        real_file.close()

    log(f"  paired write complete: {grand_total} cells per bundle")
    return {
        "pred_path": pred_path,
        "real_path": real_path,
        "n_cells": grand_total,
        "n_target_cells": int(n_total),
        "n_ctrl_cells": n_ctrl,
        "n_genes": n_genes,
        "dtype": np.dtype(dtype).name,
    }


def read_rows(matrix, rows: np.ndarray, hvg: np.ndarray | None) -> np.ndarray:
    """Read a bounded row subset while preserving duplicate manifest order."""
    rows = np.asarray(rows, dtype=np.int64)
    unique, inverse = np.unique(rows, return_inverse=True)
    block = matrix[unique]
    if sparse.issparse(block):
        block = block.toarray()
    block = np.asarray(block, dtype=np.float32)[inverse]
    return block if hvg is None else block[:, hvg]


def bounded_rows(matrix, rows, columns):
    rows = np.asarray(rows, np.int64)
    width = matrix.shape[1] if columns is None else len(columns)
    output = np.empty((len(rows), width), np.float32, order="C" if columns is None else "F")
    chunk = min(16384, max(1, (64 << 20) // (4 * matrix.shape[1])))
    for begin in range(0, len(rows), chunk):
        selected = rows[begin : begin + chunk]
        if columns is None:
            value = read_rows(matrix, selected, columns)
        else:
            unique, inverse = np.unique(selected, return_inverse=True)
            block = matrix[unique]
            if sparse.isspmatrix_csr(block):
                # CSR column slicing preserves duplicate-entry addition order
                # within each selected coordinate. Sum in the original dtype;
                # only then convert to canonical Float32 and restore row order.
                value = np.asarray(block[:, np.asarray(columns, np.int64)].toarray(), dtype=np.float32)[
                    inverse
                ]
            else:
                value = read_rows(matrix, selected, columns)
        output[begin : begin + len(selected)] = value
    return output
