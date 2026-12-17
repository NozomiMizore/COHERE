"""Runtime settings for native DE ranking at tied cutoffs."""

import os

from .config import HYPERPARAMETERS


PAPER_POLARS_THREADS = HYPERPARAMETERS["evaluation"]["polars_threads"]
EXTERNAL_DE_THREADS = HYPERPARAMETERS["evaluation"]["external_de_threads_per_worker"]


def paper_rank_environment():
    return dict(os.environ, POLARS_MAX_THREADS=str(PAPER_POLARS_THREADS))
