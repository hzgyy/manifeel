#!/usr/bin/env python3
"""Evaluate a checkpoint using the same YAML profile used for training."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import isaacgym  # noqa: F401  # Must be imported before code that creates Isaac Gym tasks.
import dill
import hydra
import numpy as np
import torch
import wandb
from diffusion_policy.workspace.base_workspace import BaseWorkspace
from omegaconf import OmegaConf

from launch import REPO_ROOT, ProfileError, _as_repo_path, hydra_overrides, load_profile


def _json_value(value: Any) -> Any:
    if isinstance(value, wandb.sdk.data_types.video.Video):
        return value._path
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def _prepare_output(output_dir: Path, force: bool) -> None:
    if output_dir.exists():
        if not force:
            raise ProfileError(
                f"eval.output_dir already exists: {output_dir.relative_to(REPO_ROOT)}. "
                "Use --force to replace it."
            )
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)


def _select_policy_key(payload: dict, cfg: Any) -> str:
    """Choose the policy saved in a checkpoint and reject configuration mismatches."""
    if payload.get("checkpoint_type") == "manifeel_eval_only_v1":
        policy_key = payload.get("eval_policy_key")
        if policy_key not in {"model", "ema_model"}:
            raise ProfileError("eval-only checkpoint has an invalid or missing eval_policy_key")
        expected_key = "ema_model" if cfg.training.use_ema else "model"
        if policy_key != expected_key:
            raise ProfileError(
                "eval-only checkpoint policy does not match training.use_ema in the current profile "
                f"(checkpoint uses {policy_key}, profile selects {expected_key})"
            )
        if policy_key not in payload.get("state_dicts", {}):
            raise ProfileError(f"eval-only checkpoint is missing state_dicts.{policy_key}")
        return policy_key
    return "ema_model" if cfg.training.use_ema else "model"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, help="YAML path, relative to the repository root")
    parser.add_argument("--force", action="store_true", help="Replace an existing eval output directory")
    args = parser.parse_args()

    try:
        profile = load_profile(args.profile)
        checkpoint_value = profile["eval"].get("checkpoint")
        if checkpoint_value is None:
            raise ProfileError("eval.checkpoint is not set; update the profile with a checkpoint path")
        checkpoint = _as_repo_path(checkpoint_value, "eval.checkpoint", must_exist=True)
        output_dir = _as_repo_path(profile["eval"]["output_dir"], "eval.output_dir")
    except ProfileError as exc:
        parser.error(str(exc))

    # The custom resolver is used by the shipped training configurations.
    OmegaConf.register_new_resolver("eval", eval, replace=True)
    config_dir = REPO_ROOT / "manifeel" / "config"
    with hydra.initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        cfg = hydra.compose(
            config_name=profile["train"]["config_name"],
            overrides=hydra_overrides(profile, include_eval=True),
        )
        # Keep Hydra initialized while the runner composes its Isaac Gym config.
        OmegaConf.resolve(cfg)

        payload = torch.load(checkpoint, map_location="cpu", pickle_module=dill)
        try:
            policy_key = _select_policy_key(payload, cfg)
        except ProfileError as exc:
            parser.error(str(exc))
        workspace_class = hydra.utils.get_class(cfg._target_)
        workspace: BaseWorkspace = workspace_class(cfg, output_dir=str(output_dir))
        workspace.load_payload(payload, exclude_keys=None, include_keys=None)

        policy = getattr(workspace, policy_key, None)
        if policy is None:
            parser.error(f"checkpoint selected {policy_key}, but the workspace did not create it")
        device = torch.device(profile["eval"]["device"])
        policy.to(device)
        policy.eval()

        # Do not replace an existing result directory until config and checkpoint validation pass.
        try:
            _prepare_output(output_dir, args.force)
        except ProfileError as exc:
            parser.error(str(exc))

        env_runner = hydra.utils.instantiate(cfg.task.env_runner, output_dir=str(output_dir))
        runner_log = env_runner.run(policy)
        print(f"SR: {runner_log['test/mean_score']}")
        with (output_dir / "eval_log.json").open("w") as file:
            json.dump({key: _json_value(value) for key, value in runner_log.items()}, file, indent=2, sort_keys=True)


if __name__ == "__main__":
    main()
