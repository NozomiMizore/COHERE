#!/usr/bin/env python3
"""Shared model, losses, and realization primitives for R505-R509."""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


from .config import HYPERPARAMETERS


SCHEMA_CACHE = "r505_coherent_program_cache_v1"
SCHEMA_STATE = "r506_coherent_program_state_v1"


SEED = HYPERPARAMETERS["seed"]
REPRESENTATION = HYPERPARAMETERS["representation"]
REALIZATION = HYPERPARAMETERS["realization"]
EMPIRICAL = HYPERPARAMETERS["empirical"]
SCALE = REPRESENTATION["log_expression_scale"]
Z_MAX = REALIZATION["expression_cap"]
BOUND_EPS = 2 * REALIZATION["bound_epsilon"]
QUANTILE_INDICES = tuple(REPRESENTATION["quantile_indices"])
QUANTILE_LEVELS = tuple((index + 0.5) / REPRESENTATION["quantile_grid_size"]
                        for index in QUANTILE_INDICES)
FAMILY_INDEX = (0, 1, 2, 2, 2, 2, 2)


def digest(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def huber_center(values: np.ndarray, delta: float = REPRESENTATION["huber_delta"]) -> np.ndarray:
    """One-step coordinatewise Huber center with finite zero-scale fallback."""
    values = np.asarray(values, np.float32)
    if len(values) == 0:
        raise ValueError("cannot center an empty array")
    if len(values) == 1:
        return values[0].copy()
    centre = np.median(values, axis=0)
    mad = np.median(np.abs(values - centre), axis=0)
    scale = 1.4826 * mad
    safe = np.where(scale > 0, scale, 1.0)
    robust = centre + np.clip((values - centre) / safe, -delta, delta).mean(0) * scale
    arithmetic = values.mean(0, dtype=np.float64)
    return np.where(scale > 0, robust, arithmetic).astype(np.float32)


def structural_rows(delta: np.ndarray, perturbed_mean: np.ndarray,
                    zero: np.ndarray, quantiles: np.ndarray) -> np.ndarray:
    """Return delta, positive-logit, and five positive-quantile channels."""
    positive = np.clip(1.0 - np.asarray(zero, np.float32), 0.0, 1.0)
    floor_epsilon = REPRESENTATION["occurrence_floor_epsilon"]
    logit_epsilon = REPRESENTATION["occurrence_logit_epsilon"]
    pi_floor = np.clip(np.asarray(perturbed_mean, np.float32) / SCALE / Z_MAX,
                       0.0, 1.0 - floor_epsilon)
    residual_probability = np.clip(
        (positive - pi_floor) / np.maximum(1.0 - pi_floor, floor_epsilon),
        logit_epsilon, 1 - logit_epsilon)
    logit = np.log(residual_probability) - np.log1p(-residual_probability)
    selected = np.asarray(quantiles, np.float32)[..., list(QUANTILE_INDICES), :] / SCALE
    return np.concatenate((np.asarray(delta, np.float32)[..., None, :] / SCALE,
                           logit[..., None, :], selected), axis=-2)


def family_median_mad(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Family-level scalar normalizers computed over identity rows and modules."""
    values = np.asarray(values, np.float32)
    locations, scales = [], []
    for family in range(3):
        channels = [i for i, owner in enumerate(FAMILY_INDEX) if owner == family]
        flat = values[:, channels].reshape(-1)
        location = float(np.median(flat))
        mad = float(1.4826 * np.median(np.abs(flat - location)))
        locations.append(location)
        scales.append(mad if np.isfinite(mad) and mad > 1e-8 else 1.0)
    return np.asarray(locations, np.float32), np.asarray(scales, np.float32)


class RecipientOperator(nn.Module):
    """One recipient-context operator with shared modes across all families."""

    def __init__(self, rank: int, module_dim: int = REPRESENTATION["basis_dimension"]):
        super().__init__()
        self.rank = int(rank)
        self.left = nn.Parameter(torch.empty(module_dim, rank))
        self.right = nn.Parameter(torch.zeros(module_dim, rank))
        self.family_log_scale = nn.Parameter(torch.zeros(3))
        self.family_location = nn.Parameter(torch.zeros(3))
        nn.init.normal_(self.left, std=1.0 / math.sqrt(module_dim))

    def forward(self, centered: torch.Tensor) -> torch.Tensor:
        residual = (centered @ self.right) @ self.left.T
        owner = torch.as_tensor(FAMILY_INDEX, device=centered.device)
        scale = self.family_log_scale.exp()[owner][None, :, None]
        location = self.family_location[owner][None, :, None]
        return scale * (centered + residual) + location


class CoherentAligner(nn.Module):
    """Recipient-specific low-rank maps; no dataset or runtime fallback route."""

    def __init__(self, basal_keys: list[str], panel_counts: list[int],
                 source_centers: np.ndarray, target_centers: np.ndarray,
                 normalizer_location: np.ndarray, normalizer_scale: np.ndarray,
                 module_dim: int = REPRESENTATION["basis_dimension"]):
        super().__init__()
        if len(basal_keys) != len(panel_counts):
            raise ValueError("basal/count mismatch")
        self.basal_keys = list(basal_keys)
        self.basal_lookup = {key: i for i, key in enumerate(basal_keys)}
        self.operators = nn.ModuleList([
            RecipientOperator(
                0 if int(n) < REPRESENTATION["min_panel_size"]
                else min(REPRESENTATION["max_mixing_rank"], int(n) - 1, module_dim), module_dim)
            for n in panel_counts
        ])
        self.register_buffer("source_centers", torch.as_tensor(source_centers))
        self.register_buffer("target_centers", torch.as_tensor(target_centers))
        self.register_buffer("normalizer_location", torch.as_tensor(normalizer_location))
        self.register_buffer("normalizer_scale", torch.as_tensor(normalizer_scale))

    def normalize(self, value: torch.Tensor) -> torch.Tensor:
        owner = torch.as_tensor(FAMILY_INDEX, device=value.device)
        loc = self.normalizer_location[owner][None, :, None]
        scale = self.normalizer_scale[owner][None, :, None]
        return (value - loc) / scale

    def denormalize(self, value: torch.Tensor) -> torch.Tensor:
        owner = torch.as_tensor(FAMILY_INDEX, device=value.device)
        loc = self.normalizer_location[owner][None, :, None]
        scale = self.normalizer_scale[owner][None, :, None]
        return value * scale + loc

    def forward(self, source: torch.Tensor, basal_index: torch.Tensor) -> torch.Tensor:
        source_n = self.normalize(source)
        out = torch.empty_like(source_n)
        for index, operator in enumerate(self.operators):
            rows = basal_index == index
            if not bool(rows.any()):
                continue
            if operator.rank == 0:
                out[rows] = source_n[rows]
            else:
                centered = source_n[rows] - self.source_centers[index]
                out[rows] = self.target_centers[index] + operator(centered)
        return self.denormalize(out)


def reconstruct_genes(predicted_module: torch.Tensor,
                      source_module: torch.Tensor,
                      source_gene: torch.Tensor,
                      basis: torch.Tensor) -> torch.Tensor:
    return source_gene + torch.einsum(
        "bcm,gm->bcg", predicted_module - source_module, basis)


def monotone_quantiles(value: torch.Tensor) -> torch.Tensor:
    """Project five positive quantile knots to nonnegative monotone values."""
    return torch.cummax(value.clamp_min(0.0), dim=1).values


def pinball(prediction: torch.Tensor, target: torch.Tensor,
            levels: torch.Tensor) -> torch.Tensor:
    error = target - prediction
    tau = levels[None, :, None]
    return torch.maximum(tau * error, (tau - 1.0) * error).mean()


@dataclass
class LossTerms:
    total: torch.Tensor
    mean: torch.Tensor
    positive: torch.Tensor
    quantile: torch.Tensor
    geometry: torch.Tensor


def coherent_loss(predicted_gene: torch.Tensor, target_gene: torch.Tensor,
                  null_loss: torch.Tensor, variant: str,
                  control_mean: torch.Tensor | None = None) -> LossTerms:
    delta_pred, delta_target = predicted_gene[:, 0], target_gene[:, 0]
    smooth = F.smooth_l1_loss(delta_pred, delta_target)
    cosine = (1.0 - F.cosine_similarity(delta_pred, delta_target, dim=-1)).mean()
    mean_loss = 0.5 * (smooth + cosine)
    if control_mean is None:
        control_mean = torch.zeros_like(delta_pred)
    pred_mu = (control_mean + delta_pred).clamp(0.0, Z_MAX * (1 - BOUND_EPS))
    target_mu = (control_mean + delta_target).clamp(0.0, Z_MAX * (1 - BOUND_EPS))
    pred_floor, target_floor = pred_mu / Z_MAX, target_mu / Z_MAX
    pred_positive = pred_floor + (1 - pred_floor) * torch.sigmoid(predicted_gene[:, 1])
    target_positive = target_floor + (1 - target_floor) * torch.sigmoid(target_gene[:, 1])
    bce_epsilon = EMPIRICAL["occurrence_bce_epsilon"]
    positive_loss = F.binary_cross_entropy(
        pred_positive.clamp(bce_epsilon, 1 - bce_epsilon), target_positive)
    q_pred = monotone_quantiles(predicted_gene[:, 2:])
    levels = torch.as_tensor(
        QUANTILE_LEVELS,
        dtype=predicted_gene.dtype, device=predicted_gene.device)
    quantile_loss = pinball(q_pred, target_gene[:, 2:], levels)
    normalized = torch.stack((mean_loss, positive_loss, quantile_loss)) \
        / null_loss.clamp_min(EMPIRICAL["loss_scale_floor"])
    geometry = predicted_gene.new_zeros(())
    if variant == "c2" and len(predicted_gene) > 1:
        teacher = F.cosine_similarity(
            delta_target[:, None, :], delta_target[None, :, :], dim=-1)
        student = F.cosine_similarity(
            delta_pred[:, None, :], delta_target[None, :, :], dim=-1)
        p = F.softmax(teacher / EMPIRICAL["geometry_temperature"], dim=-1)
        geometry = F.kl_div(F.log_softmax(student / EMPIRICAL["geometry_temperature"], dim=-1),
                            p, reduction="batchmean")
    total = normalized.mean() + (EMPIRICAL["geometry_weight"] * geometry if variant == "c2" else 0.0)
    return LossTerms(total, mean_loss, positive_loss, quantile_loss, geometry)


def interpolate_knots(knots: np.ndarray, n_positive: int) -> np.ndarray:
    if n_positive <= 0:
        return np.empty(0, np.float64)
    levels = np.asarray(QUANTILE_LEVELS, np.float64)
    ranks = (np.arange(n_positive, dtype=np.float64) + 0.5) / n_positive
    return np.interp(ranks, levels, np.maximum.accumulate(
        np.maximum(knots, 0.0))).astype(np.float64)


def _bounded_scale(values: np.ndarray, target_sum: float,
                   upper: float) -> np.ndarray:
    """Scale a nonnegative ordered shape onto a capped simplex."""
    values = np.maximum(np.asarray(values, np.float64), 0.0)
    if target_sum <= 0:
        return np.zeros_like(values)
    if not len(values) or target_sum > len(values) * upper + 1e-8:
        raise ValueError("infeasible capped simplex")
    if not np.any(values > 0):
        values = np.ones_like(values)
    else:
        # Every requested positive rank must remain positive. Giving zero
        # knots a tiny order-preserving floor also makes the capped scaling
        # feasible when the requested mean needs all k ranks to carry mass.
        floor = max(float(values[values > 0].min()) * REALIZATION["positive_floor_fraction"],
                    REALIZATION["positive_floor_minimum"])
        values = np.maximum(values, floor)
    if np.any(np.diff(values) < -1e-12):
        raise ValueError("positive quantile shape is not monotone")
    lo, hi = 0.0, upper / max(float(values.min()), 1e-12)
    for _ in range(REALIZATION["bisection_steps"]):
        mid = 0.5 * (lo + hi)
        if np.minimum(values * mid, upper).sum() < target_sum:
            lo = mid
        else:
            hi = mid
    out = np.minimum(values * (0.5 * (lo + hi)), upper)
    if np.any(np.diff(out) < -1e-10):
        raise RuntimeError("capped scaling changed positive-rank ordering")
    return out


def realize_coherent(mu: np.ndarray, positive_logit: np.ndarray,
                     quantiles: np.ndarray, allocation_logits: np.ndarray,
                     upper: float = Z_MAX * (1.0 - BOUND_EPS)) \
                     -> tuple[np.ndarray, dict]:
    """Deterministic hurdle-quantile realization preserving requested means."""
    mu = np.clip(np.asarray(mu, np.float64), 0.0, upper)
    logits = np.asarray(allocation_logits, np.float64)
    quantiles = np.asarray(quantiles, np.float64)
    n_cells, n_genes = logits.shape
    if mu.shape != (n_genes,) or positive_logit.shape != (n_genes,) \
            or quantiles.shape != (5, n_genes):
        raise ValueError("coherent realization shape mismatch")
    pi_floor = mu / Z_MAX
    logit_limit = REALIZATION["positive_logit_limit"]
    raw_pi = 1.0 / (1.0 + np.exp(-np.clip(positive_logit, -logit_limit, logit_limit)))
    pi = pi_floor + (1.0 - pi_floor) * raw_pi
    requested = np.rint(pi * n_cells).astype(np.int64)
    floor = np.ceil(n_cells * mu / upper).astype(np.int64)
    support = np.maximum(requested, floor).clip(0, n_cells)
    output = np.zeros((n_cells, n_genes), np.float32)
    distortions = []
    for gene in range(n_genes):
        k = int(support[gene])
        if k == 0:
            continue
        order = np.argsort(logits[:, gene], kind="stable")[-k:]
        shape = interpolate_knots(quantiles[:, gene], k)
        values = _bounded_scale(shape, n_cells * float(mu[gene]), upper)
        if np.any(np.diff(values) < -1e-8):
            raise RuntimeError("positive-cell ordering changed during projection")
        output[order[np.argsort(logits[order, gene], kind="stable")], gene] = values
        baseline = shape / max(float(shape.mean()), 1e-12)
        realized = values / max(float(values.mean()), 1e-12)
        distortions.append(float(np.mean(np.abs(realized - baseline))))
    residual = float(np.max(np.abs(output.mean(0, dtype=np.float64) - mu)))
    audit = {
        "support_requested_sum": int(requested.sum()),
        "support_realized_sum": int((output > 0).sum()),
        "support_repair_genes": int(np.sum(requested < floor)),
        "projection_gene_count": int(np.sum(mu > 0)),
        "mean_residual_z": residual,
        "quantile_distortion_mean": float(np.mean(distortions)) if distortions else 0.0,
    }
    if residual > 2e-6 or np.any(output < 0) or np.any(output >= Z_MAX):
        raise RuntimeError(f"coherent realization contract failed: {audit}")
    return output, audit
