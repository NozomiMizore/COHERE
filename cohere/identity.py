#!/usr/bin/env python3
"""Semantic signed-support residual for DREAM-PROBE-COHERE-SAIR."""
from __future__ import annotations

import torch

from .config import HYPERPARAMETERS


SCHEMA_CACHE = "r520_sair_oof_cache_v1"
SCHEMA_STATE = "r521_sair_state_v1"


class SemanticIdentityResidual(torch.nn.Module):
    def __init__(self, embedding_dim: int, module_dim: int,
                 residual_scale: torch.Tensor):
        super().__init__()
        first_width, second_width = HYPERPARAMETERS["identity"]["hidden_widths"]
        self.encoder = torch.nn.Sequential(
            torch.nn.LayerNorm(embedding_dim),
            torch.nn.Linear(embedding_dim, first_width),
            torch.nn.GELU(),
            torch.nn.Linear(first_width, second_width),
        )
        self.support = torch.nn.Linear(second_width, module_dim)
        self.sign = torch.nn.Linear(second_width, module_dim)
        torch.nn.init.zeros_(self.support.weight)
        torch.nn.init.zeros_(self.support.bias)
        torch.nn.init.zeros_(self.sign.weight)
        torch.nn.init.zeros_(self.sign.bias)
        self.register_buffer("residual_scale", residual_scale.float())

    def forward(self, embedding: torch.Tensor) \
            -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hidden = self.encoder(embedding)
        support_logits = self.support(hidden)
        sign_logits = self.sign(hidden)
        correction = (torch.sigmoid(support_logits) * torch.tanh(sign_logits)
                      * self.residual_scale[None])
        return correction, support_logits, sign_logits
