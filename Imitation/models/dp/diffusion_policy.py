from typing import Dict

import torch
import torch.nn.functional as F
from diffusers import DDIMScheduler, DDPMScheduler
from omegaconf import OmegaConf
from torch import nn

from Imitation.models.act.backbone import build_backbone
from .conditional_unet1d import ConditionalUnet1D


class DiffusionPolicy(nn.Module):
    """Minimal multimodal Diffusion Policy for DexManip imitation training.

    The policy follows the same external contract as ACT/VitacFormer:
    training calls ``compute_loss(batch, criterion)`` and evaluation calls
    ``get_action(batch)`` to obtain a normalized action chunk.
    """

    def __init__(self, **kwargs):
        super().__init__()
        config = OmegaConf.create(kwargs)

        self.camera_names = list(config.camera_names)
        self.state_dim = int(config.state_dim)
        self.action_dim = int(config.action_dim)
        self.tactile_dim = int(config.get("tactile_dim", 0) or 0)
        self.chunk_size = int(config.chunk_size)
        self.hidden_dim = int(config.hidden_dim)
        self.global_cond_dim = int(config.global_cond_dim)
        self.use_tactile = bool(config.get("use_tactile", True))
        self.base_action_dim = int(config.get("base_action_dim", 6))
        self.train_backbone = bool(config.get("train_backbone", False))

        self.backbones = nn.ModuleList([build_backbone(config) for _ in self.camera_names])
        if not self.train_backbone:
            self._freeze_backbones()
        self.input_proj = nn.Conv2d(self.backbones[0].num_channels, self.hidden_dim, kernel_size=1)

        self.state_encoder = nn.Sequential(
            nn.Linear(self.state_dim, self.hidden_dim),
            nn.Mish(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        if self.use_tactile:
            if self.tactile_dim <= 0:
                raise ValueError("DiffusionPolicy use_tactile=True requires tactile_dim > 0.")
            self.tactile_encoder = nn.Sequential(
                nn.Linear(self.tactile_dim, self.hidden_dim),
                nn.Mish(),
                nn.Linear(self.hidden_dim, self.hidden_dim),
            )
        else:
            self.tactile_encoder = None

        cond_in_dim = self.hidden_dim * len(self.camera_names) + self.hidden_dim
        if self.use_tactile:
            cond_in_dim += self.hidden_dim
        self.cond_encoder = nn.Sequential(
            nn.Linear(cond_in_dim, self.global_cond_dim),
            nn.Mish(),
            nn.Linear(self.global_cond_dim, self.global_cond_dim),
        )

        self.denoiser = ConditionalUnet1D(
            input_dim=self.action_dim,
            global_cond_dim=self.global_cond_dim,
            diffusion_step_embed_dim=int(config.diffusion_step_embed_dim),
            down_dims=list(config.down_dims),
            kernel_size=int(config.kernel_size),
            n_groups=int(config.n_groups),
            cond_predict_scale=bool(config.cond_predict_scale),
        )

        self.train_noise_scheduler = DDPMScheduler(
            num_train_timesteps=int(config.num_train_timesteps),
            beta_schedule=str(config.beta_schedule),
            prediction_type=str(config.prediction_type),
            clip_sample=bool(config.clip_sample),
        )
        self.noise_scheduler = self.train_noise_scheduler
        self.num_inference_steps = int(config.num_inference_steps)
        self.eval_scheduler = str(config.get("eval_scheduler", "ddpm")).lower()
        self.ddim_eta = float(config.get("ddim_eta", 0.0))
        self.sample_scheduler = self._build_sample_scheduler(config)

    def _build_sample_scheduler(self, config):
        """Use DDPM for training noise and optionally DDIM for faster eval sampling."""
        scheduler_kwargs = dict(
            num_train_timesteps=int(config.num_train_timesteps),
            beta_schedule=str(config.beta_schedule),
            prediction_type=str(config.prediction_type),
            clip_sample=bool(config.clip_sample),
        )
        if self.eval_scheduler == "ddpm":
            return DDPMScheduler(**scheduler_kwargs)
        if self.eval_scheduler == "ddim":
            return DDIMScheduler(**scheduler_kwargs)
        raise ValueError(f"Unsupported eval_scheduler '{self.eval_scheduler}'. Use 'ddpm' or 'ddim'.")

    def train(self, mode: bool = True):
        """Keep frozen visual backbones in eval mode after ``model.train()``."""
        super().train(mode)
        if not self.train_backbone:
            self._freeze_backbones()
        return self

    def _freeze_backbones(self):
        """Disable gradients and batch/dropout state updates for visual encoders."""
        for backbone in self.backbones:
            for param in backbone.parameters():
                param.requires_grad_(False)
            backbone.eval()

    def _squeeze_obs_history(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Match ACT/VitacFormer handling for optional obs history dimension."""
        if len(batch["state"].shape) == 3:
            batch["state"] = batch["state"].squeeze(1)
        if len(batch["images"].shape) == 6:
            batch["images"] = batch["images"].squeeze(1)
        if "tactile" in batch and len(batch["tactile"].shape) == 3:
            batch["tactile"] = batch["tactile"].squeeze(1)
        return batch

    def _encode_condition(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Encode images, proprioception, and optional tactile into one condition vector."""
        batch = self._squeeze_obs_history(batch)
        image = batch["images"]
        qpos = batch["state"]

        image_features = []
        for cam_id, _ in enumerate(self.camera_names):
            # DP only needs the final visual feature map; skip position encoding.
            if self.train_backbone:
                features = self.backbones[cam_id][0](image[:, cam_id])
            else:
                with torch.no_grad():
                    features = self.backbones[cam_id][0](image[:, cam_id])
            feature = self.input_proj(features["0"])
            image_features.append(feature.flatten(2).mean(dim=-1))

        cond_parts = [torch.cat(image_features, dim=-1), self.state_encoder(qpos)]
        if self.use_tactile:
            if "tactile" not in batch:
                raise KeyError("DiffusionPolicy use_tactile=True requires batch['tactile'].")
            cond_parts.append(self.tactile_encoder(batch["tactile"]))
        cond = self.cond_encoder(torch.cat(cond_parts, dim=-1))
        return cond

    def compute_loss(self, batch: Dict[str, torch.Tensor], criterion: nn.Module):
        """Train the denoiser to predict sampled Gaussian noise."""
        cond = self._encode_condition(batch)
        action_gt = batch["action"][:, :self.chunk_size]
        is_pad = batch["is_pad"][:, :self.chunk_size]

        noise = torch.randn_like(action_gt)
        timesteps = torch.randint(
            0,
            self.train_noise_scheduler.config.num_train_timesteps,
            (action_gt.shape[0],),
            device=action_gt.device,
            dtype=torch.long,
        )
        noisy_action = self.train_noise_scheduler.add_noise(action_gt, noise, timesteps)
        pred_noise = self.denoiser(noisy_action, timesteps, global_cond=cond)

        valid_mask = (~is_pad).unsqueeze(-1).float()
        per_dim_loss = F.mse_loss(pred_noise, noise, reduction="none") * valid_mask
        denom = valid_mask.sum().clamp_min(1.0)
        diffusion_loss = per_dim_loss.sum() / (denom * self.action_dim)

        base_dim = min(self.base_action_dim, self.action_dim)
        base_loss = per_dim_loss[..., :base_dim].sum() / (denom * max(base_dim, 1))
        finger_dim = max(self.action_dim - base_dim, 1)
        finger_loss = per_dim_loss[..., base_dim:].sum() / (denom * finger_dim)

        loss_scalar = {
            "base_loss": base_loss.detach().cpu(),
            "finger_loss": finger_loss.detach().cpu(),
            "diffusion_loss": diffusion_loss.detach().cpu(),
        }
        return diffusion_loss, loss_scalar

    def get_action(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Sample a normalized action chunk conditioned on the current observation."""
        cond = self._encode_condition(batch)
        sample = torch.randn(
            cond.shape[0],
            self.chunk_size,
            self.action_dim,
            device=cond.device,
            dtype=cond.dtype,
        )

        self.sample_scheduler.set_timesteps(self.num_inference_steps, device=cond.device)
        for timestep in self.sample_scheduler.timesteps:
            pred_noise = self.denoiser(sample, timestep, global_cond=cond)
            if self.eval_scheduler == "ddim":
                sample = self.sample_scheduler.step(
                    pred_noise, timestep, sample, eta=self.ddim_eta
                ).prev_sample
            else:
                sample = self.sample_scheduler.step(pred_noise, timestep, sample).prev_sample
        return sample
