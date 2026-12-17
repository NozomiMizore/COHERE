"""Rank checkpoints from a CSV of target-validation metrics."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata


FAMILIES = (("PDCorr", "MSE", "MAE"), ("PDS_L1", "PDS_L2", "PDS_cos"),
            ("DEOver", "DEPrec", "AUROC", "AUPRC"), ("DirAgr",))


def select(table):
    table = table.sort_values("update")
    if table.empty or table["update"].duplicated().any():
        raise ValueError("Provide one validation row per candidate update")
    ranks = []
    for family in FAMILIES:
        columns = []
        for metric in family:
            value = table[metric].to_numpy(dtype=float)
            if not np.isfinite(value).all():
                raise ValueError(f"Undefined validation metric: {metric}")
            columns.append(rankdata(value if metric in ("MSE", "MAE") else -value))
        ranks.append(np.mean(columns, axis=0))
    return int(table.iloc[np.argmin(np.mean(ranks, axis=0))]["update"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("validation", type=Path)
    print(select(pd.read_csv(parser.parse_args().validation)))
