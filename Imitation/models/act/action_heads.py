"""Configurable action heads for ACT."""

from __future__ import annotations

import torch
from torch import nn


class SharedLinearActionHead(nn.Linear):
    """Original ACT action head, kept as an ``nn.Linear`` for checkpoint compatibility."""


class SeparateMLPActionHead(nn.Module):
    """Predict base and finger actions from independent decoder feature branches."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.base_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.finger_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.base_action_head = nn.Linear(hidden_dim, 6)
        self.finger_action_head = nn.Linear(hidden_dim, 12)

    def forward(self, hs: torch.Tensor) -> torch.Tensor:
        base_action = self.base_action_head(self.base_mlp(hs))
        finger_action = self.finger_action_head(self.finger_mlp(hs))
        return torch.cat([base_action, finger_action], dim=-1)


class SeparateQueryLinearActionHead(nn.Module):
    """Predict base and finger actions from their own decoder query features."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.base_action_head = nn.Linear(hidden_dim, 6)
        self.finger_action_head = nn.Linear(hidden_dim, 12)

    def forward(self, base_hs: torch.Tensor, finger_hs: torch.Tensor) -> torch.Tensor:
        base_action = self.base_action_head(base_hs)
        finger_action = self.finger_action_head(finger_hs)
        return torch.cat([base_action, finger_action], dim=-1)


def build_action_head(mode: str, hidden_dim: int, action_dim: int) -> nn.Module:
    if mode == "shared":
        return SharedLinearActionHead(hidden_dim, action_dim)
    if mode == "separate_mlp":
        if action_dim != 18:
            raise ValueError(f"separate_mlp requires 18D actions, got action_dim={action_dim}.")
        return SeparateMLPActionHead(hidden_dim)
    if mode == "separate_query_linear":
        if action_dim != 18:
            raise ValueError(f"separate_query_linear requires 18D actions, got action_dim={action_dim}.")
        return SeparateQueryLinearActionHead(hidden_dim)
    raise ValueError(
        f"Unsupported action_head_mode: {mode}. "
        "Expected 'shared', 'separate_mlp', or 'separate_query_linear'."
    )
