"""
Wandb logger utilities for imitation training.
"""

import os
from typing import Any, Dict

from omegaconf import OmegaConf

try:
    import wandb
except ImportError:
    wandb = None


class WandbLogger:
    """Thin wrapper around wandb for grouped metric logging."""

    STEP_KEYS = {
        'global_step': 'trainer/global_step',
        'epoch': 'trainer/epoch',
    }

    def __init__(self, wandb_cfg, full_cfg, output_dir: str):
        self.run = None
        self.enabled = bool(wandb_cfg.enabled)

        if not self.enabled:
            print("Wandb logging disabled.")
            return

        if wandb is None:
            raise ImportError(
                "wandb is required for logging. Install dependencies with `pip install -r requirements.txt`."
            )

        os.makedirs(output_dir, exist_ok=True)

        init_kwargs = {
            'project': wandb_cfg.project,
            'name': wandb_cfg.name or os.path.basename(output_dir),
            'group': wandb_cfg.group,
            'job_type': wandb_cfg.job_type,
            'mode': wandb_cfg.mode,
            'dir': output_dir,
            'config': OmegaConf.to_container(full_cfg, resolve=True),
        }

        if wandb_cfg.entity is not None:
            init_kwargs['entity'] = wandb_cfg.entity
        if wandb_cfg.notes is not None:
            init_kwargs['notes'] = wandb_cfg.notes
        if wandb_cfg.tags:
            init_kwargs['tags'] = list(wandb_cfg.tags)

        self.run = wandb.init(**init_kwargs)
        self.run.define_metric(self.STEP_KEYS['global_step'])
        self.run.define_metric(self.STEP_KEYS['epoch'])
        self.run.define_metric('Step/*', step_metric=self.STEP_KEYS['global_step'])
        self.run.define_metric('Epoch/*', step_metric=self.STEP_KEYS['epoch'])

        if wandb_cfg.log_code:
            self.run.log_code(root=os.getcwd())

        print(
            f"Wandb initialized: project={wandb_cfg.project}, "
            f"group={wandb_cfg.group}, name={self.run.name}, "
            f"tags={list(wandb_cfg.tags)}, mode={wandb_cfg.mode}"
        )

    def log_metrics(self, metrics: Dict[str, Any], step_type: str, step: int):
        """Log a group of metrics to wandb with a shared step axis."""
        if self.run is None:
            return

        if step_type not in self.STEP_KEYS:
            raise ValueError(f"Unsupported step type: {step_type}")

        payload = {self.STEP_KEYS[step_type]: step}
        for key, value in metrics.items():
            payload[key] = self._normalize_value(value)
        self.run.log(payload)

    def close(self):
        """Finish the active wandb run."""
        if self.run is not None:
            self.run.finish()
            self.run = None

    @staticmethod
    def _normalize_value(value: Any):
        """Convert tensor-like scalars into plain Python values."""
        if hasattr(value, 'item'):
            return value.item()
        return value
