#!/usr/bin/env python3
"""Load experiment profiles and launch ManiFeel training or evaluation."""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

from omegaconf import OmegaConf


REPO_ROOT = Path(__file__).resolve().parent.parent

ALLOWED_KEYS = {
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
        "hydra_overrides",
    },
    "eval": {"checkpoint", "device", "output_dir", "hydra_overrides"},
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


def _expect_override_list(section: Dict[str, Any], field: str) -> List[str]:
    value = section.get(field, [])
    if not isinstance(value, list) or not all(isinstance(item, str) and item for item in value):
        raise ProfileError(f"{field} must be a list of non-empty Hydra override strings")
    return value


def load_profile(profile_path: str) -> Dict[str, Dict[str, Any]]:
    profile = _as_repo_path(profile_path, "profile", must_exist=True)
    try:
        raw = OmegaConf.to_container(OmegaConf.load(profile), resolve=True)
    except Exception as exc:  # OmegaConf has several parser exception classes.
        raise ProfileError(f"could not parse profile '{profile_path}': {exc}") from exc

    if not isinstance(raw, dict):
        raise ProfileError("profile root must be a mapping")
    unknown_sections = set(raw) - set(ALLOWED_KEYS)
    missing_sections = set(ALLOWED_KEYS) - set(raw)
    if unknown_sections:
        raise ProfileError(f"unknown profile section(s): {', '.join(sorted(unknown_sections))}")
    if missing_sections:
        raise ProfileError(f"missing profile section(s): {', '.join(sorted(missing_sections))}")

    for name, allowed in ALLOWED_KEYS.items():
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
    for field in ("config_name", "device", "output_dir", "wandb_project", "wandb_mode"):
        _expect_string(train, field)
    if _expect_int(train, "seed") < 0:
        raise ProfileError("train.seed must not be negative")
    for field in ("num_epochs", "num_demos"):
        if _expect_int(train, field) <= 0:
            raise ProfileError(f"train.{field} must be greater than zero")
    for field in ("device", "output_dir"):
        _expect_string(evaluation, field)
    _expect_override_list(train, "hydra_overrides")
    _expect_override_list(evaluation, "hydra_overrides")

    _as_repo_path(common["dataset_path"], "common.dataset_path")
    _as_repo_path(train["output_dir"], "train.output_dir")
    _as_repo_path(evaluation["output_dir"], "eval.output_dir")
    checkpoint = evaluation.get("checkpoint")
    if checkpoint is not None and (not isinstance(checkpoint, str) or not checkpoint.strip()):
        raise ProfileError("eval.checkpoint must be a non-empty string or null")
    if isinstance(checkpoint, str):
        _as_repo_path(checkpoint, "eval.checkpoint")
    return {"common": common, "train": train, "eval": evaluation}


def hydra_overrides(profile: Dict[str, Dict[str, Any]], *, include_eval: bool = False) -> List[str]:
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
    overrides.extend(train["hydra_overrides"])
    if include_eval:
        overrides.extend(profile["eval"]["hydra_overrides"])
    return overrides


def training_command(profile: Dict[str, Dict[str, Any]]) -> List[str]:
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

    print("+", shlex.join(command), flush=True)
    if args.dry_run:
        return
    subprocess.run(command, cwd=REPO_ROOT, check=True)


if __name__ == "__main__":
    main()
