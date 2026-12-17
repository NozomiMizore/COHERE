"""Official metric pipeline on exact actual-population sufficient statistics.

No pseudo-cells, dummy AnnData or substituted ground truth are constructed.
"""

import numpy as np
from cell_eval._types._anndata import BulkArrays
from cell_eval._types import MetricType, initialize_de_comparison
from cell_eval._pipeline._runner import MetricPipeline
from cell_eval.metrics import metrics_registry

CHUNK = 16384
ALLOWED = {
    "pearson_delta",
    "mse",
    "mae",
    "mse_delta",
    "mae_delta",
    "discrimination_score_l1",
    "discrimination_score_l2",
    "discrimination_score_cosine",
}


def normalization_info(matrix):
    smallest = float("inf")
    largest = float("-inf")
    fraction = False
    for start in range(0, len(matrix), CHUNK):
        block = np.asarray(matrix[start : start + CHUNK], np.float32)
        smallest = min(smallest, float(np.min(block)))
        largest = max(largest, float(np.max(block)))
        if not fraction:
            fraction = bool(np.any(np.modf(block)[0] > 1e-3))
    return dict(minimum=smallest, maximum=largest, has_fraction=fraction)


def require_original_log1p(target, control_info):
    info = normalization_info(target)
    if (
        min(info["minimum"], control_info["minimum"]) < 0
        or max(info["maximum"], control_info["maximum"]) >= 15
    ):
        raise ValueError("Original official normalization branch must remain valid log1p")
    if not (info["has_fraction"] or control_info["has_fraction"]):
        raise ValueError("Integer-only population cannot use the log1p sufficient-statistics adapter")


def chunk_mean(matrix, first=CHUNK):
    """Exact official Boolean-selected C-block sums, including virtual boundary."""
    assert len(matrix) > 0 and 1 <= first <= CHUNK
    total = np.zeros(matrix.shape[1], np.float64)
    start = 0
    size = first
    while start < len(matrix):
        stop = min(start + size, len(matrix))
        block = np.array(matrix[start:stop], dtype=np.float32, order="C", copy=True)
        total += block.sum(axis=0, dtype=np.float64)
        start = stop
        size = CHUNK
    return total / np.float64(len(matrix))


class FullPopulationBulkStatistics:
    def __init__(self, pert, genes, pred, real, control):
        assert pred.shape == real.shape and pred.shape[1] == control.shape[1] == len(genes)
        self.control_pert = None
        self.perts = np.asarray([pert])
        self.genes = np.asarray(genes, dtype=str)
        first = CHUNK - (len(pred) % CHUNK)
        ctrl = chunk_mean(control, first)
        self.bulk = BulkArrays(str(pert), chunk_mean(real), chunk_mean(pred), ctrl, ctrl)

    def get_perts(self, include_control=False):
        if include_control:
            raise ValueError(
                "Control is represented by exact bulk vectors, not a perturbation competitor"
            )
        return self.perts

    def iter_bulk_arrays(self, embed_key=None):
        if embed_key is not None:
            raise ValueError("No embedding metric in registered raw-gene protocol")
        yield self.bulk


def official_rows(pert, genes, pred, real, control, de_pred, de_real, control_info):
    require_original_log1p(pred, control_info)
    require_original_log1p(real, control_info)
    for name in ("edistance", "pearson_edistance", "clustering_agreement"):
        metrics_registry.metrics.pop(name, None)
    assert set(metrics_registry.list_metrics(MetricType.ANNDATA_PAIR)) == ALLOWED
    actual = FullPopulationBulkStatistics(pert, genes, pred, real, control)
    comparison = initialize_de_comparison(real=de_real, pred=de_pred)
    pipeline = MetricPipeline(profile="full", break_on_error=True)
    pipeline.compute_de_metrics(comparison)
    pipeline.compute_anndata_metrics(actual)
    return pipeline.get_results(), pipeline.get_agg_results(), actual
