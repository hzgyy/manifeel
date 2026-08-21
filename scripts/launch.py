#!/usr/bin/env python3
"""Load experiment profiles and launch ManiFeel training or evaluation."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

from omegaconf import OmegaConf


REPO_ROOT = Path(__file__).resolve().parent.parent

REQUIRED_SECTIONS = {"common", "train", "eval"}

ALLOWED_KEYS = {
    "device": {"gpu_index", "graphics_device_id"},
    "common": {"experiment_name", "task", "dataset_path", "isaacgym_config"},
    "train": {
        "config_name",
        "device",
        "seed",
        "num_epochs",
        "num_demos",
        "output_dir",
        "wandb_project",
        "wandb_mode",
        "checkpoint_mode",
        "initial_rgb_frame",
        "hydra_overrides",
    },
    "eval": {"checkpoint", "device", "output_dir", "hydra_overrides"},
}

ISAACGYM_RUNNER_TARGETS = {
    "manifeel.env_runner.vistac_pih_runner.ManifeelRunner",
    "manifeel.env_runner.vistac_pih_runner_unit.ManifeelRunner",
    "manifeel.env_runner.vistac_pih_runner_fix_ori.ManifeelRunner",
    "manifeel.env_runner.vistac_pih_runner_single.ManifeelRunner",
}


class ProfileError(ValueError):
    """Raised when a profile cannot be safely translated to an experiment."""


def _as_repo_path(value: str, field_name: str, *, must_exist: bool = False) -> Path:
    path = Path(value)
    if path.is_absolute():
        raise ProfileError(f"{field_name} must be relative to the repository root: {value}")
    resolved = (REPO_ROOT / path).resolve()
    try:
        resolved.relative_to(REPO_ROOT)
    except ValueError as exc:
        raise ProfileError(f"{field_name} must stay inside the repository: {value}") from exc
    if must_exist and not resolved.exists():
        raise ProfileError(f"{field_name} does not exist: {value}")
    return resolved


def _expect_string(section: Dict[str, Any], field: str) -> str:
    value = section.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ProfileError(f"{field} must be a non-empty string")
    return value


def _expect_int(section: Dict[str, Any], field: str) -> int:
    value = section.get(field)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ProfileError(f"{field} must be an integer")
    return value


def _expect_bool(section: Dict[str, Any], field: str) -> bool:
    value = section.get(field)
    if not isinstance(value, bool):
        raise ProfileError(f"{field} must be a boolean")
    return value


def _expect_override_list(section: Dict[str, Any], field: str) -> List[str]:
    value = section.get(field, [])
    if not isinstance(value, list) or not all(isinstance(item, str) and item for item in value):
        raise ProfileError(f"{field} must be a list of non-empty Hydra override strings")
    return value


def _uses_isaacgym_runner(task_name: str) -> bool:
    """Return whether the selected task instantiates one of our simulation runners."""
    task_config = REPO_ROOT / "manifeel" / "config" / "task" / f"{task_name}.yaml"
    if not task_config.is_file():
        return False
    try:
        task = OmegaConf.to_container(OmegaConf.load(task_config), resolve=False)
    except Exception:
        return False
    if not isinstance(task, dict):
        return False
    env_runner = task.get("env_runner")
    return isinstance(env_runner, dict) and env_runner.get("_target_") in ISAACGYM_RUNNER_TARGETS


def _validate_device_override(overrides: List[str], section_name: str) -> None:
    protected = ("training.device=", "+training.device=", "task.env_runner.isaacgym_overrides=", "+task.env_runner.isaacgym_overrides=")
    conflicts = [override for override in overrides if override.startswith(protected)]
    if conflicts:
        raise ProfileError(
            f"{section_name}.hydra_overrides cannot set device fields when device.gpu_index is used: "
            + ", ".join(conflicts)
        )


def _validate_checkpoint_override(overrides: List[str]) -> None:
    conflicts = [
        override
        for override in overrides
        if override.startswith(("checkpoint.save_mode=", "+checkpoint.save_mode="))
    ]
    if conflicts:
        raise ProfileError(
            "train.hydra_overrides cannot set checkpoint.save_mode when "
            "train.checkpoint_mode is used: "
            + ", ".join(conflicts)
        )


def load_profile(profile_path: str) -> Dict[str, Any]:
    profile = _as_repo_path(profile_path, "profile", must_exist=True)
    try:
        raw = OmegaConf.to_container(OmegaConf.load(profile), resolve=True)
    except Exception as exc:  # OmegaConf has several parser exception classes.
        raise ProfileError(f"could not parse profile '{profile_path}': {exc}") from exc

    if not isinstance(raw, dict):
        raise ProfileError("profile root must be a mapping")
    unknown_sections = set(raw) - set(ALLOWED_KEYS)
    missing_sections = REQUIRED_SECTIONS - set(raw)
    if unknown_sections:
        raise ProfileError(f"unknown profile section(s): {', '.join(sorted(unknown_sections))}")
    if missing_sections:
        raise ProfileError(f"missing profile section(s): {', '.join(sorted(missing_sections))}")

    for name, allowed in ALLOWED_KEYS.items():
        if name not in raw:
            continue
        section = raw[name]
        if not isinstance(section, dict):
            raise ProfileError(f"{name} must be a mapping")
        unexpected = set(section) - allowed
        if unexpected:
            raise ProfileError(f"unknown field(s) in {name}: {', '.join(sorted(unexpected))}")

    common = raw["common"]
    train = raw["train"]
    evaluation = raw["eval"]
    for field in ("experiment_name", "task", "dataset_path", "isaacgym_config"):
        _expect_string(common, field)
    for field in ("config_name", "output_dir", "wandb_project", "wandb_mode"):
        _expect_string(train, field)
    if _expect_int(train, "seed") < 0:
        raise ProfileError("train.seed must not be negative")
    for field in ("num_epochs", "num_demos"):
        if _expect_int(train, field) <= 0:
            raise ProfileError(f"train.{field} must be greater than zero")
    for field in ("output_dir",):
        _expect_string(evaluation, field)
    _expect_override_list(train, "hydra_overrides")
    _expect_override_list(evaluation, "hydra_overrides")
    checkpoint_mode = train.get("checkpoint_mode")
    if checkpoint_mode is not None:
        if checkpoint_mode not in {"full", "eval_only"}:
            raise ProfileError("train.checkpoint_mode must be 'full' or 'eval_only'")
        _validate_checkpoint_override(train["hydra_overrides"])
    if "initial_rgb_frame" in train:
        _expect_bool(train, "initial_rgb_frame")

    _as_repo_path(common["dataset_path"], "common.dataset_path")
    _as_repo_path(train["output_dir"], "train.output_dir")
    _as_repo_path(evaluation["output_dir"], "eval.output_dir")
    checkpoint = evaluation.get("checkpoint")
    if checkpoint is not None and (not isinstance(checkpoint, str) or not checkpoint.strip()):
        raise ProfileError("eval.checkpoint must be a non-empty string or null")
    if isinstance(checkpoint, str):
        _as_repo_path(checkpoint, "eval.checkpoint")
    device = raw.get("device")
    if device is None:
        _expect_string(train, "device")
        _expect_string(evaluation, "device")
    else:
        gpu_index = _expect_int(device, "gpu_index")
        if gpu_index < 0:
            raise ProfileError("device.gpu_index must not be negative")
        graphics_device_id = _expect_int(device, "graphics_device_id")
        if graphics_device_id < 0:
            raise ProfileError("device.graphics_device_id must not be negative")
        if os.environ.get("CUDA_VISIBLE_DEVICES", "").strip():
            raise ProfileError(
                "device.gpu_index uses physical CUDA ordinals and "
                "device.graphics_device_id uses Vulkan ordinals, but "
                "CUDA_VISIBLE_DEVICES is set. CUDA remapping does not remap Vulkan "
                "devices; run 'unset CUDA_VISIBLE_DEVICES' and retry."
            )
        device_string = f"cuda:{gpu_index}"
        train["device"] = device_string
        evaluation["device"] = device_string
        _validate_device_override(train["hydra_overrides"], "train")
        _validate_device_override(evaluation["hydra_overrides"], "eval")

    return {"common": common, "train": train, "eval": evaluation, "device": device}


def isaacgym_overrides(profile: Dict[str, Any]) -> List[str]:
    """Build inner Isaac Gym config overrides for an explicit device profile."""
    device = profile.get("device")
    if device is None or not _uses_isaacgym_runner(profile["common"]["task"]):
        return []
    gpu_index = device["gpu_index"]
    graphics_device_id = device["graphics_device_id"]
    return [
        f"sim_device=cuda:{gpu_index}",
        f"rl_device=cuda:{gpu_index}",
        f"graphics_device_id={graphics_device_id}",
    ]


def hydra_overrides(profile: Dict[str, Any], *, include_eval: bool = False) -> List[str]:
    common = profile["common"]
    train = profile["train"]
    overrides = [
        f"task={common['task']}",
        f"exp_name={common['experiment_name']}",
        f"dataset_path={common['dataset_path']}",
        f"isaacgym_cfg_name={common['isaacgym_config']}",
        f"training.seed={train['seed']}",
        f"training.device={train['device']}",
        f"training.num_epochs={train['num_epochs']}",
        f"task.dataset.max_train_episodes={train['num_demos']}",
        f"hydra.run.dir={train['output_dir']}",
        f"logging.project={train['wandb_project']}",
        f"logging.mode={train['wandb_mode']}",
    ]
    if "checkpoint_mode" in train:
        overrides.append(f"checkpoint.save_mode={train['checkpoint_mode']}")
    if "initial_rgb_frame" in train:
        overrides.append(
            "task.env_runner.initial_rgb_frame="
            + str(train["initial_rgb_frame"]).lower()
        )
    overrides.extend(train["hydra_overrides"])
    if include_eval:
        overrides.extend(profile["eval"]["hydra_overrides"])
    gym_overrides = isaacgym_overrides(profile)
    if gym_overrides:
        overrides.append(
            "+task.env_runner.isaacgym_overrides=" + json.dumps(gym_overrides, separators=(",", ":"))
        )
    return overrides


def training_command(profile: Dict[str, Any]) -> List[str]:
    return [
        sys.executable,
        str(REPO_ROOT / "train.py"),
        "--config-name",
        profile["train"]["config_name"],
        *hydra_overrides(profile),
    ]


def evaluation_command(profile_path: str, force: bool) -> List[str]:
    command = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "eval_from_config.py"),
        "--profile",
        profile_path,
    ]
    if force:
        command.append("--force")
    return command


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "eval"))
    parser.add_argument("--profile", required=True, help="YAML path, relative to the repository root")
    parser.add_argument("--dry-run", action="store_true", help="Print the command without executing it")
    parser.add_argument("--force", action="store_true", help="Replace an existing eval output directory")
    args = parser.parse_args()

    try:
        profile = load_profile(args.profile)
        if args.action == "eval":
            checkpoint = profile["eval"].get("checkpoint")
            if checkpoint is None:
                raise ProfileError("eval.checkpoint is not set; update the profile with a checkpoint path")
            if not args.dry_run:
                _as_repo_path(checkpoint, "eval.checkpoint", must_exist=True)
        command = training_command(profile) if args.action == "train" else evaluation_command(args.profile, args.force)
    except ProfileError as exc:
        parser.error(str(exc))

    gym_overrides = isaacgym_overrides(profile)
    if gym_overrides:
        print("Isaac Gym overrides:", ", ".join(gym_overrides), flush=True)
    print("+", shlex.join(command), flush=True)
    if args.dry_run:
        return
    subprocess.run(command, cwd=REPO_ROOT, check=True)


if __name__ == "__main__":
    main()
