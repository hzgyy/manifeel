"""Helpers for selecting the proprioception part used as policy state."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np


STATE_INPUT_MODES = ("full", "qpos_only", "qvel_only")


def normalize_state_input_mode(mode: Any = "full") -> str:
    mode = "full" if mode is None or str(mode) == "" else str(mode)
    if mode not in STATE_INPUT_MODES:
        raise ValueError(f"Unsupported state_input_mode: {mode}. Expected one of {STATE_INPUT_MODES}.")
    return mode


def infer_qpos_dim_from_hdf5_episode(ep) -> int:
    """Infer qpos/action dimension from one HDF5 episode."""
    raw_state_dim = int(ep["obs/state"].shape[-1])
    if "action" in ep:
        qpos_dim = int(ep["action"].shape[-1])
    else:
        if raw_state_dim % 2 != 0:
            raise ValueError("Cannot infer qpos_dim without action when obs/state dim is odd.")
        qpos_dim = raw_state_dim // 2
    if qpos_dim <= 0 or qpos_dim > raw_state_dim:
        raise ValueError(f"Invalid qpos_dim={qpos_dim} for raw_state_dim={raw_state_dim}.")
    return qpos_dim


def select_proprio_state(state: np.ndarray, mode: str = "full", qpos_dim: Optional[int] = None) -> np.ndarray:
    """Select full/qpos/qvel from obs/state before optional task-pose features are appended."""
    mode = normalize_state_input_mode(mode)
    state = np.asarray(state, dtype=np.float32)
    if mode == "full":
        return state
    if qpos_dim is None:
        raise ValueError(f"state_input_mode={mode} requires qpos_dim.")
    qpos_dim = int(qpos_dim)
    state_dim = int(state.shape[-1])
    if qpos_dim <= 0 or qpos_dim > state_dim:
        raise ValueError(f"Invalid qpos_dim={qpos_dim} for state_dim={state_dim}.")
    if mode == "qpos_only":
        return state[..., :qpos_dim]
    if qpos_dim >= state_dim:
        raise ValueError(f"state_input_mode=qvel_only requires qpos_dim < state_dim, got {qpos_dim} >= {state_dim}.")
    return state[..., qpos_dim:]


def selected_state_dim(raw_state_dim: int, mode: str = "full", qpos_dim: Optional[int] = None) -> int:
    mode = normalize_state_input_mode(mode)
    if mode == "full":
        return int(raw_state_dim)
    if qpos_dim is None:
        raise ValueError(f"state_input_mode={mode} requires qpos_dim.")
    qpos_dim = int(qpos_dim)
    raw_state_dim = int(raw_state_dim)
    if mode == "qpos_only":
        return qpos_dim
    if qpos_dim >= raw_state_dim:
        raise ValueError(
            f"state_input_mode=qvel_only requires qpos_dim < raw_state_dim, got {qpos_dim} >= {raw_state_dim}."
        )
    return raw_state_dim - qpos_dim
