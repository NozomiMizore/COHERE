"""Fit global shrinkage from identity-held-out predictions."""

import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .config import HYPERPARAMETERS
from .response import BOUND_EPS, SEED, Z_MAX


SHRINKAGE = HYPERPARAMETERS["shrinkage"]
IDENTITY_FOLDS = HYPERPARAMETERS["identity"]["folds"]


def load_npz(path):
    with np.load(path, allow_pickle=True) as source:
        return dict(source)


def semantic_folds(dataset, identities):
    ordered = sorted(set(map(str, identities)), key=lambda name: hashlib.sha256(
        f"rsf42|{dataset}|{name}".encode()).hexdigest())
    assignment = {name: index % IDENTITY_FOLDS for index, name in enumerate(ordered)}
    return np.asarray([assignment[str(name)] for name in identities], np.int64)


def feasible_mean(control, base_delta, correction, alpha):
    return (control + base_delta + alpha * correction).clamp(0, Z_MAX * (1 - BOUND_EPS))


def fit(inputs, identity_inputs, folds, output, device, updates):
    data = load_npz(identity_inputs)
    identities = data["perturbations"].astype(str)
    assignment = semantic_folds(str(data["dataset"][0]), identities)
    basis = torch.as_tensor(data["module_basis"], device=device)
    residual = np.empty((len(identities), basis.shape[1]), np.float32)
    for fold in range(IDENTITY_FOLDS):
        with np.load(Path(folds) / f"fold_{fold}" / "heldout_predictions.npz") as held:
            rows = np.flatnonzero(assignment == fold)
            np.testing.assert_array_equal(held["indices"], rows)
            np.testing.assert_array_equal(held["identities"], identities[rows])
            residual[rows] = held["correction"]
    np.testing.assert_array_equal(inputs["perturbations"], identities)
    np.testing.assert_array_equal(inputs["basal_keys"], data["basal_keys"])
    target = inputs["target_delta"].astype(np.float32)
    rms = np.sqrt(np.square(target).mean(axis=1))
    groups = [np.flatnonzero(identities == name) for name in sorted(set(identities))]
    scale = max(float(np.median([rms[rows].mean() for rows in groups])), SHRINKAGE["target_scale_floor"])
    control = torch.as_tensor(inputs["control_mean"], dtype=torch.float32, device=device)
    base = torch.as_tensor(data["base_gene"][:, 0], dtype=torch.float32, device=device)
    target = torch.as_tensor(target, device=device)
    delta = torch.as_tensor(residual, device=device) @ basis.T
    alpha = SHRINKAGE["initial_alpha"]
    beta = torch.nn.Parameter(torch.tensor(np.log(alpha / (1 - alpha)), dtype=torch.float32, device=device))
    optimizer = torch.optim.Adam([beta], lr=SHRINKAGE["learning_rate"])
    rng = np.random.default_rng(SEED)
    for _ in range(updates):
        rows = [int(rng.choice(groups[int(rng.integers(len(groups)))])) for _ in range(SHRINKAGE["batch_size"])]
        predicted = feasible_mean(control[rows], base[rows], delta[rows], beta.sigmoid()) - control[rows]
        smooth = F.smooth_l1_loss(predicted / scale, target[rows] / scale, reduction="none").mean(-1)
        cosine = 1 - F.cosine_similarity(predicted, target[rows], dim=-1, eps=SHRINKAGE["cosine_epsilon"])
        loss = (.5 * (smooth + cosine)).mean()
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite shrinkage loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([beta], SHRINKAGE["gradient_clip"])
        optimizer.step()
    torch.save({"beta": beta.detach().cpu(), "update": updates}, output)
