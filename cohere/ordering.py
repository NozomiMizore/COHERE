"""R383B: capped-entmax conserved population allocator.

The decoder maps per-cell logits and a predicted population mean ``mu`` to
expressions that conserve the mean exactly (up to bisection tolerance) while
admitting exact zeros (Tsallis-1.5 sparsity) and strict upper bounds:

    cap_g  = (Z_MAX - eps) / (N * mu_g)          # per-cell allocation cap
    q_:g   = CappedEntmax(l_:g; cap_g)           # sums to one
    x_ig   = N * mu_g * q_ig                     # mean_i x_ig = mu_g

``mu_g = 0`` yields exact zeros.  The layer is differentiable a.e. through a
fixed bisection; contracts in ``self_test`` cover conservation, bounds,
sparsity, single-cell and near-bound cases, and permutation equivariance of
the exchangeable cell encoder.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import HYPERPARAMETERS
from .response import Z_MAX


ORDERING = HYPERPARAMETERS["ordering"]
BOUND_EPS = HYPERPARAMETERS["realization"]["bound_epsilon"]
BISECTION_STEPS = ORDERING["bisection_steps"]
LOG_EPS = ORDERING["anchor_log_epsilon"]


def _bisection_lambda(evaluate, cap: torch.Tensor, lo: torch.Tensor,
                      hi: torch.Tensor, steps: int) -> torch.Tensor:
    """Threshold search treated as a proximal operator: the returned lambda
    is detached so gradients flow only through the direct q(logits) path.
    Detaching avoids Jacobian blow-ups through the nested midpoint chain on
    discretized anchor logits (PBMC stability fix)."""
    with torch.no_grad():
        for _ in range(steps):
            mid = 0.5 * (lo + hi)
            too_much = evaluate(mid).sum(-1) >= 1.0
            lo = torch.where(too_much, mid, lo)
            hi = torch.where(too_much, hi, mid)
        return 0.5 * (lo + hi)


def capped_entmax(logits: torch.Tensor, cap: torch.Tensor,
                   steps: int = BISECTION_STEPS) -> torch.Tensor:
    """Tsallis-1.5 entmax over the last axis with per-call element caps.

    ``logits``: (..., N).  ``cap``: broadcastable to (..., N).  Returns
    ``q`` with ``q >= 0``, ``q <= cap``, ``sum_last(q) = 1`` (bisection
    tolerance) and exact zeros where the thresholded logits vanish.
    """
    scale = 0.5 * logits
    total_cap = torch.minimum(cap, torch.ones_like(cap) * float("inf")) \
        .sum(-1)
    if bool((total_cap < 1.0 - 1e-5).any()):
        raise ValueError("infeasible caps: sum(cap) < 1")
    lo = scale.amin(-1) - 2.0          # sum(q) >= 1 side
    hi = scale.amax(-1)                # sum(q) = 0 side

    def evaluate(mid: torch.Tensor) -> torch.Tensor:
        return torch.minimum(
            cap, (scale - mid.unsqueeze(-1)).clamp_min(0.0).square())

    lam = _bisection_lambda(evaluate, cap, lo, hi, steps).detach()
    q = (scale - lam.unsqueeze(-1)).clamp_min(0.0).square()
    return _clip_renormalize(q, cap)


def _clip_renormalize(q: torch.Tensor, cap: torch.Tensor,
                      passes: int = 4) -> torch.Tensor:
    """Enforce sum(q)=1, 0<=q<=cap simultaneously to fp tolerance.

    Undershoot is distributed proportionally to the remaining per-entry
    headroom, which never exceeds the cap when the deficit fits the total
    headroom (guaranteed by feasibility); overshoot is handled by plain
    renormalization, which only scales down.  Both directions are exact in
    real arithmetic; extra passes absorb fp32 rounding only.
    """
    q = q.clamp_min(0.0)
    q = torch.minimum(q, cap)
    for _ in range(passes):
        mass = q.sum(-1, keepdim=True)
        deficit = 1.0 - mass
        headroom = (cap - q).clamp_min(0.0)
        up = q + deficit * headroom / headroom.sum(
            -1, keepdim=True).clamp_min(1e-12)
        down = q / mass.clamp_min(1e-12)
        q = torch.where(deficit >= 0, up, down).clamp_min(0.0)
        q = torch.minimum(q, cap)
    return q


def capped_softmax(logits: torch.Tensor, cap: torch.Tensor,
                   steps: int = BISECTION_STEPS) -> torch.Tensor:
    """Softmax comparator: same caps and simplex, no exact zeros."""
    total_cap = cap.sum(-1)
    if bool((total_cap < 1.0 - 1e-5).any()):
        raise ValueError("infeasible caps: sum(cap) < 1")
    lo = logits.amin(-1) - 20.0
    hi = logits.amax(-1) + 20.0

    def evaluate(mid: torch.Tensor) -> torch.Tensor:
        return torch.minimum(cap, (logits - mid.unsqueeze(-1)).exp())

    lam = _bisection_lambda(evaluate, cap, lo, hi, steps).detach()
    # Apply the probability cap in log space before exponentiation.  This is
    # algebraically identical to min(cap, exp(logit - lambda)), including
    # exact zero caps, but avoids an inf intermediate whose clipped backward
    # would otherwise produce 0 * inf = NaN at near-boundary cap rows.
    log_cap = cap.clamp_min(torch.finfo(cap.dtype).tiny).log()
    log_cap = log_cap.masked_fill(cap <= 0, float("-inf"))
    q = torch.minimum(logits - lam.unsqueeze(-1), log_cap).exp()
    return _clip_renormalize(q, cap)


def conserved_allocate(logits: torch.Tensor, mu: torch.Tensor,
                       n_cells: int | torch.Tensor, sparse: bool = True
                       ) -> torch.Tensor:
    """Map cell logits and population means to mean-conserving expressions.

    ``logits``: (B, N, G); ``mu``: (B, G) in z coordinates; ``n_cells`` is
    the requested cohort size N (row-independent by contract).  Returns
    ``x``: (B, N, G) with ``0 <= x < Z_MAX`` and ``mean_N(x) = mu`` up to
    tolerance.  Genes with ``mu == 0`` return exact zeros.  Infeasible
    requested means (negative or at/above the bound) fail closed.
    """
    feasible_max = Z_MAX * (1.0 - 2.0 * BOUND_EPS)
    if bool((mu < 0).any()) or bool((mu > feasible_max).any()):
        worst = float(mu.min()) if bool((mu < 0).any()) else float(mu.max())
        raise ValueError(f"infeasible mu for conservation: {worst}")
    active = mu > 0
    n = float(n_cells) if not torch.is_tensor(n_cells) else float(n_cells)
    cap_value = (Z_MAX * (1.0 - BOUND_EPS)) / (n * mu.clamp_min(1e-30))
    cells_last = logits.transpose(-1, -2)          # (B, G, N)
    cap = cap_value.unsqueeze(-1).expand_as(cells_last)
    allocate = capped_entmax if sparse else capped_softmax
    out = torch.zeros_like(logits)
    if bool(active.any()):
        q = allocate(cells_last, cap).transpose(-1, -2)
        x = n * mu.unsqueeze(-2) * q
        out = torch.where(active.unsqueeze(-2), x, torch.zeros_like(x))
    if bool((out >= Z_MAX).any()) or bool((out < 0).any()):
        raise RuntimeError("allocation violated the [0, Z_MAX) bound")
    return out


def support_threshold(logits: torch.Tensor, support: torch.Tensor
                      ) -> torch.Tensor:
    """Per-gene k-th largest effective logit with deterministic ties.

    ``logits``: (B, N, G); ``support``: (B, G) integer support sizes in
    [1, N].  Ties are broken by a per-cell secondary key derived from the
    cell's own mean logit (a cell property that travels with the cell
    under permutation), making the threshold permutation-equivariant.
    """
    key = logits.mean(-1, keepdim=True)                     # (B, N, 1)
    effective = logits + ORDERING["tiebreak_scale"] * key
    values, _ = effective.topk(int(support.max().item()), dim=1)
    rows = torch.arange(effective.shape[0], device=logits.device)[:, None]
    columns = torch.arange(effective.shape[2], device=logits.device)[None, :]
    kth = support.clamp(1, effective.shape[1]) - 1
    return values[rows, kth, columns]


def support_gated_allocate(logits: torch.Tensor, mu: torch.Tensor,
                            occupancy: torch.Tensor, n_cells: int,
                            temperature: float = ORDERING["occupancy_temperature"],
                            straight_through: bool = True,
                            cap_mu: torch.Tensor | None = None,
                            ) -> tuple[torch.Tensor, dict]:
    """Support-gated capped-softmax allocation (B0 repaired decoder).

    Per gene the endpoint occupancy fixes a support size ``k``; cells are
    gated by a straight-through top-k threshold on the (tie-broken) logits
    and the budget is allocated over the support by capped softmax on the
    gated base measure ``l + log(w)``.  Mean conservation, strict bounds,
    and exact zeros are structural; ``mu=0`` returns exact zeros.  The
    returned audit records support repairs where the requested occupancy
    was below the feasibility floor ``ceil(N*mu/(Z_MAX*(1-eps)))``. Optional
    ``cap_mu`` supplies a non-differentiable coordinate for the structural cap;
    conserved mass and its gradients continue to use ``mu``.
    """
    mu = mu
    feasible_max = Z_MAX * (1.0 - 2.0 * BOUND_EPS)
    if bool((mu < 0).any()) or bool((mu > feasible_max).any()):
        worst = float(mu.min()) if bool((mu < 0).any()) else float(mu.max())
        raise ValueError(f"infeasible mu for conservation: {worst}")
    n = float(n_cells) if not torch.is_tensor(n_cells) else float(n_cells)
    active = mu > 0
    # Keep an internal one-cell numerical floor for inactive genes because the
    # vectorized capped-softmax still sees their cap rows. They remain exact
    # zero in the output and are excluded from the semantic repair count.
    floor = torch.ceil(
        n * mu / (Z_MAX * (1.0 - BOUND_EPS))
    ).clamp(1, int(n)).long()
    requested = (occupancy.clamp(0.0, 1.0) * n).round().long()
    support = torch.where(requested < floor, floor, requested).clamp(
        0, int(n))
    repair_count = int((active & (requested < floor)).sum())
    key = logits.mean(-1, keepdim=True)                     # (B, N, 1)
    effective = logits + ORDERING["tiebreak_scale"] * key
    support_clamped = support.clamp_min(1)
    k_max = int(support_clamped.max().item())
    values, indices = effective.topk(k_max, dim=1)          # (B, K, G)
    rows = torch.arange(effective.shape[0], device=logits.device)[:, None]
    columns = torch.arange(effective.shape[2], device=logits.device)[None, :]
    threshold = values[rows, (support_clamped - 1), columns]
    gate_hard_by_rank = (torch.arange(
        k_max, device=logits.device)[None, :, None]
        < support[:, None, :]).float()
    gate_hard = torch.zeros_like(logits)
    gate_hard.scatter_(1, indices, gate_hard_by_rank)
    gate_soft = torch.sigmoid((logits - threshold[:, None, :]) / temperature)
    # Clamping bounds the log-sigmoid gradient factor; far-below-threshold
    # cells need no gradient (the hard branch already carries selection),
    # and unbounded 1/sigmoid terms explode on discretized anchor logits.
    gate_soft = gate_soft.clamp(1e-4, 1.0 - 1e-4)
    soft_logits = logits + gate_soft.log()
    if straight_through:
        # Forward: excluded cells carry -1e9 so exp underflows to exactly
        # zero mass (exact zeros); backward: gradients flow through the
        # soft gate surrogate and the selected-branch logits.
        excluded = torch.full_like(logits, -1e9)
        hard_logits = torch.where(gate_hard > 0.5, logits, excluded)
        gated_logits = hard_logits + (soft_logits - soft_logits.detach())
    else:
        gated_logits = soft_logits
    cells_last = gated_logits.transpose(-1, -2)             # (B, G, N)
    if cap_mu is None:
        cap_value = (Z_MAX * (1.0 - BOUND_EPS)) / (
            n * mu.clamp_min(1e-30)
        )
    else:
        if cap_mu.shape != mu.shape:
            raise ValueError("cap_mu must match mu shape")
        # The cap is a structural feasibility constraint, like the discrete
        # support size above. DREAM-IFT supplies a detached cap coordinate so
        # its reciprocal cannot inject an undefined 0 * inf gradient at genes
        # whose conserved mean is exactly zero. Values above one are
        # equivalent to an unconstrained probability and are clipped to one.
        cap_floor = Z_MAX * (1.0 - BOUND_EPS) / n
        safe_cap_mu = torch.where(
            active, cap_mu.detach(), torch.ones_like(cap_mu),
        ).clamp_min(cap_floor)
        cap_value = (Z_MAX * (1.0 - BOUND_EPS)) / (n * safe_cap_mu)
    cap_value = torch.where(active, cap_value, torch.ones_like(cap_value))
    # Caps vanish outside the support so the deficit distribution can never
    # resurrect excluded cells.
    cap_gate = gate_hard if straight_through else gate_soft
    cap = cap_value.unsqueeze(-1) * cap_gate.transpose(-1, -2)
    out = torch.zeros_like(logits)
    if bool(active.any()):
        q = capped_softmax(cells_last, cap).transpose(-1, -2)
        x = n * mu.unsqueeze(-2) * q
        out = torch.where(active.unsqueeze(-2), x, torch.zeros_like(x))
        zero_support = (support <= 0) & active
        if bool(zero_support.any()):
            raise ValueError("active gene with zero support size")
    if bool((out >= Z_MAX).any()) or bool((out < 0).any()):
        raise RuntimeError("allocation violated the [0, Z_MAX) bound")
    audit = {"support_repairs": repair_count,
             "support_mean": float(support.float().mean()),
             "gate_zero_fraction": float(
                 (out == 0).float().mean())}
    return out, audit


class CellEncoder(nn.Module):
    """Exchangeable posterior encoder over a cell cohort.

    Inputs are anchor cohorts ``x0`` (B, N, G) in z coordinates.  Outputs
    per-cell module codes ``h`` (B, N, D), responder-state posterior logits
    (B, N, K), and a learned log-noise scale (B, N).  The encoder is
    permutation-equivariant by construction (token MLP + symmetric pool).
    """

    def __init__(self, basis: torch.Tensor, width: int = ORDERING["hidden_width"],
                 responder_states: int = ORDERING["default_constructor_states"], dropout: float = ORDERING["token_dropout"]) -> None:
        super().__init__()
        module_dim = basis.shape[1]
        self.register_buffer("basis", basis.clone().float())
        self.token = nn.Sequential(
            nn.Linear(2 * module_dim, width), nn.SiLU(),
            nn.Dropout(dropout), nn.Linear(width, width), nn.SiLU())
        self.pool = nn.Sequential(
            nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        self.cell = nn.Linear(2 * width, width)
        self.head = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, module_dim))
        self.state_head = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, responder_states))
        self.log_scale = nn.Parameter(torch.full((), ORDERING["initial_log_scale"]))

    def forward(self, x0: torch.Tensor) -> dict[str, torch.Tensor]:
        log_anchor = (x0 + LOG_EPS).log() @ self.basis
        occupancy = (x0 > 0).float() @ self.basis
        token = self.token(torch.cat((log_anchor, occupancy), dim=-1))
        pooled = self.pool(token.mean(dim=1))
        hidden = self.cell(torch.cat((token, pooled.unsqueeze(1).expand_as(
            token)), dim=-1))
        return {
            "h": self.head(hidden),
            "state_logits": self.state_head(hidden),
            "log_scale": self.log_scale.expand(hidden.shape[:-1]),
        }


class ConservedAllocator(nn.Module):
    """Decoder: anchors + module codes -> mean-conserving expressions.

    ``decode(h, state, x0, mu)`` computes anchor-relative logits, applies
    the responder-state modulation, and allocates ``mu`` across cells with
    the capped-entmax (or capped-softmax) simplex map.  ``mu`` is never
    modified, so the population mean is conserved by construction.
    """

    def __init__(self, basis: torch.Tensor, responder_states: int = ORDERING["default_constructor_states"],
                 sparse: bool = True) -> None:
        super().__init__()
        module_dim = basis.shape[1]
        self.register_buffer("basis", basis.clone().float())
        self.sparse = sparse
        self.state_gain = nn.Parameter(
            torch.zeros(responder_states, module_dim))
        self.state_scale = nn.Parameter(
            torch.ones(responder_states, module_dim))

    def logits(self, h: torch.Tensor, state: torch.Tensor,
               x0: torch.Tensor) -> torch.Tensor:
        """Anchor-relative allocation logits (B, N, G).

        ``state``: (B, N, K) posterior or sampled one-hot responder states.
        """
        modulation = state @ (self.state_gain * self.state_scale)
        return (x0 + LOG_EPS).log() + (h + modulation) @ self.basis.T

    def decode(self, h: torch.Tensor, state: torch.Tensor,
               x0: torch.Tensor, mu: torch.Tensor,
               occupancy: torch.Tensor | None = None
               ) -> torch.Tensor | tuple:
        logits = self.logits(h, state, x0)
        if occupancy is None:
            return conserved_allocate(logits, mu, x0.shape[1],
                                      sparse=self.sparse)
        return support_gated_allocate(logits, mu, occupancy, x0.shape[1])


def module_summary(cells: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
    """Mean module projection of a cell cohort (B, N, G) -> (B, D)."""
    return cells.mean(1) @ basis

