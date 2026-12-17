import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import pairwise_distances


def native_es(real_counts, pred_counts):
    real = np.asarray(real_counts, dtype=np.float64)
    pred = np.asarray(pred_counts, dtype=np.float64)
    if real.shape != pred.shape:
        raise ValueError("real/predicted DE counts must have the same shape")
    if not np.isfinite(real).all() or not np.isfinite(pred).all():
        raise ValueError("DE counts must be finite; absent predicted DE is a zero count")
    mask = real > 0
    if not mask.any():
        return 1.0
    x, y = real[mask], pred[mask]
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")
    return float(spearmanr(x, y).statistic)


def _pds(
    real: np.ndarray, pred: np.ndarray, genes: np.ndarray, perturbations: list[str], metric: str
) -> np.ndarray:
    values = np.empty(len(perturbations), np.float64)
    for index, perturbation in enumerate(perturbations):
        include = np.flatnonzero(genes != perturbation)
        distances = pairwise_distances(
            real[:, include], pred[index : index + 1, include], metric=metric
        ).ravel()
        order = np.argsort(distances)
        rank = int(np.flatnonzero(order == index)[0])
        values[index] = 1.0 - rank / len(perturbations)
    return values
