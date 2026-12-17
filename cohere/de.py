import math
import numba as nb
import numpy as np
import polars as pl
from pdex._math import bulk_matrix_geometric, log2_fold_change, percent_change


@nb.njit(cache=True)
def runs(x):
    x = np.sort(x)
    values = np.empty(len(x), x.dtype)
    counts = np.empty(len(x), np.int64)
    used = 0
    i = 0
    while i < len(x):
        j = i + 1
        while j < len(x) and x[j] == x[i]:
            j += 1
        values[used] = x[i]
        counts[used] = j - i
        used += 1
        i = j
    return values[:used], counts[:used]


@nb.njit(cache=True)
def gene_statistics(x, control_values, control_counts):
    xv, xc = runs(x)
    n1 = len(x)
    n2 = int(control_counts.sum())
    i, j, below = 0, 0, 0
    twice_u = 0
    ties = 0.0
    while i < len(xv) or j < len(control_values):
        if j == len(control_values) or (i < len(xv) and xv[i] < control_values[j]):
            a, b = xc[i], 0
            i += 1
        elif i == len(xv) or control_values[j] < xv[i]:
            a, b = 0, control_counts[j]
            j += 1
        else:
            a, b = xc[i], control_counts[j]
            i += 1
            j += 1
        twice_u += a * (2 * below + b)
        below += b
        t = float(a + b)
        ties += t * t * t - t
    u1 = twice_u / 2.0
    n = n1 + n2
    variance = n1 * n2 / 12.0 * ((n + 1.0) - ties / (n * (n - 1.0)))
    if variance <= 0:
        return u1, ties, variance, 0.0, 1.0
    z = (max(u1, n1 * n2 - u1) - n1 * n2 / 2.0 - 0.5) / math.sqrt(variance)
    p = 0.5 * math.erfc(z / math.sqrt(2.0)) * 2.0
    p = min(1.0, max(0.0, p))
    return u1, ties, variance, z, p


def control_index(control):
    control = np.asarray(control, np.float32)
    if control.ndim != 2 or not len(control) or not np.isfinite(control).all():
        raise ValueError("invalid control matrix")
    return [runs(control[:, gene]) for gene in range(control.shape[1])]


def statistics(target, index):
    target = np.asarray(target, np.float32)
    if (
        target.ndim != 2
        or not len(target)
        or target.shape[1] != len(index)
        or not np.isfinite(target).all()
    ):
        raise ValueError("invalid target matrix")
    values = np.asarray([gene_statistics(target[:, g], v, c) for g, (v, c) in enumerate(index)])
    u, ties, variance, z, p = values.T
    return dict(u1=u, p=p, q=bh(p))


def bh(p):
    from scipy.stats import false_discovery_control

    return false_discovery_control(p, method="bh")


def prepare_control(control, compute_mean=True):
    control = np.asarray(control, np.float32)
    result = dict(index=control_index(control), n=len(control))
    if compute_mean:
        result["mean"] = bulk_matrix_geometric(control, is_log1p=True)
    return result


def frame(target, control, genes, label):
    target = np.asarray(target, np.float32)
    if target.ndim != 2 or target.shape[1] != len(genes):
        raise ValueError("DE gene dimension mismatch")
    stat = statistics(target, control["index"])
    mean = bulk_matrix_geometric(target, is_log1p=True)
    lfc = log2_fold_change(mean, control["mean"], 0.0)
    pc = percent_change(mean, control["mean"], 0.0)
    values = dict(
        target=np.repeat(label, len(genes)),
        feature=np.asarray(genes, dtype=str),
        target_mean=mean,
        ref_mean=control["mean"],
        target_membership=np.repeat(len(target), len(genes)),
        ref_membership=np.repeat(control["n"], len(genes)),
        fold_change=lfc,
        log2_fold_change=lfc,
        percent_change=pc,
        p_value=stat["p"],
        statistic=stat["u1"],
        fdr=stat["q"],
    )
    return pl.DataFrame(values), stat
