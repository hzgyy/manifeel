# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
"""
VitacFormer: Vision-Tactile Transformer for Action Prediction
"""
import torch
from torch import nn
from .backbone import build_backbone
from .transformer import build_transformer, TransformerEncoder, TransformerEncoderLayer
from typing import Dict, Optional, Tuple

import numpy as np


def reparametrize(mu, logvar, generator: Optional[torch.Generator] = None):
    std = logvar.div(2).exp()
    if generator is None:
        eps = torch.randn_like(std)
    else:
        eps = torch.randn(std.shape, generator=generator, dtype=torch.float32)
        eps = eps.to(device=std.device, dtype=std.dtype)
    return mu + std * eps


def get_sinusoid_encoding_table(n_position, d_hid):
    def get_position_angle_vec(position):
        return [position / np.power(10000, 2 * (hid_j // 2) / d_hid) for hid_j in range(d_hid)]

    sinusoid_table = np.array([get_position_angle_vec(pos_i) for pos_i in range(n_position)])
    sinusoid_table[:, 0::2] = np.sin(sinusoid_table[:, 0::2])  # dim 2i
    sinusoid_table[:, 1::2] = np.cos(sinusoid_table[:, 1::2])  # dim 2i+1

    return torch.FloatTensor(sinusoid_table).unsqueeze(0)


def build_encoder(config):
    d_model = config.hidden_dim
    dropout = config.dropout
    nhead = config.nheads
    dim_feedforward = config.dim_feedforward
    num_encoder_layers = config.enc_layers
    normalize_before = config.pre_norm
    activation = "relu"

    encoder_layer = TransformerEncoderLayer(d_model, nhead, dim_feedforward,
                                            dropout, activation, normalize_before)
    encoder_norm = nn.LayerNorm(d_model) if normalize_before else None
    encoder = TransformerEncoder(encoder_layer, num_encoder_layers, encoder_norm)

    return encoder


class VitacFormer(nn.Module):
    """
    VitacFormer: Vision-Tactile Transformer for Action Prediction

    This model extends ACT by incorporating tactile sensing:
    1. Uses current tactile as input context
    2. Optionally predicts future tactile with a first transformer pass
    3. Predicts actions with a second transformer pass
    """

    def __init__(self, **kwargs):
        """
        Initializes the model.

        Additional parameters compared to DETRVAE:
            num_tac_queries: Number of future tactile queries. Zero disables
                future tactile prediction.
            tactile_dim: Dimension of each tactile reading
        """
        super().__init__()

        # Convert kwargs to DictConfig for cleaner access
        from omegaconf import OmegaConf
        config = OmegaConf.create(kwargs)

        # Vision backbones
        self.backbones = []
        for _ in config.camera_names:
            backbone = build_backbone(config)
            self.backbones.append(backbone)
        self.camera_names = config.camera_names

        # VAE encoder
        self.encoder = build_encoder(config)
        self.latent_seed = config.get("latent_seed", None)
        self.latent_generator = None
        if self.latent_seed is not None:
            self.latent_seed = int(self.latent_seed)
            self.latent_generator = torch.Generator(device="cpu")
            self.latent_generator.manual_seed(self.latent_seed)
            print(f"Latent generator seed: {self.latent_seed}")

        # Transformer
        config.use_tactile = True
        self.transformer = build_transformer(config)
        self.chunk_size = config.chunk_size

        self.state_dim = config.state_dim
        self.action_dim = config.action_dim

        self.hidden_dim = self.transformer.d_model
        self.action_head = nn.Linear(self.hidden_dim, self.action_dim)
        self.query_embed = nn.Embedding(self.chunk_size, self.hidden_dim)

        # Basic projections
        self.input_proj = nn.Conv2d(self.backbones[0].num_channels, self.hidden_dim, kernel_size=1)
        self.backbones = nn.ModuleList(self.backbones)
        self.input_proj_robot_state = nn.Linear(self.state_dim, self.hidden_dim)

        # VAE components
        self.latent_dim = 32
        self.cls_embed = nn.Embedding(1, self.hidden_dim)
        self.encoder_action_proj = nn.Linear(self.action_dim, self.hidden_dim)
        self.encoder_joint_proj = nn.Linear(self.state_dim, self.hidden_dim)
        self.latent_proj = nn.Linear(self.hidden_dim, self.latent_dim*2)
        self.register_buffer('pos_table', get_sinusoid_encoding_table(1 + 1 + self.chunk_size, self.hidden_dim))
        self.latent_out_proj = nn.Linear(self.latent_dim, self.hidden_dim)

        # Tactile parameters
        self.num_tac_queries = config.num_tac_queries
        self.predict_tactile = self.num_tac_queries > 0
        self.tactile_dim = config.tactile_dim
        self.tactile_dim_all = self.num_tac_queries * self.tactile_dim

        # Current tactile is always consumed by VitacFormer.
        self.input_proj_tactile = nn.Linear(self.tactile_dim, self.hidden_dim)

        # Tactile prediction modules
        if self.predict_tactile:
            self.predict_proj_tactile = nn.Linear(self.tactile_dim_all, self.hidden_dim)
            self.tactile_head = nn.Linear(self.hidden_dim, self.tactile_dim)
            self.query_embed_tactile = nn.Embedding(self.num_tac_queries, self.hidden_dim)
        else:
            self.predict_proj_tactile = None
            self.tactile_head = None
            self.query_embed_tactile = None

        # Position embeddings for [tactile_input, tactile_pred, latent, proprio].
        self.additional_pos_embed = nn.Embedding(4, self.hidden_dim)

    def forward(self, batch: Dict[str, torch.Tensor]):
        """
        Forward pass of VitacFormer model

        Args:
            batch: Dict with keys:
                - state: [B, state_dim] or [B, 1, state_dim]
                - images: [B, num_cams, C, H, W] or [B, 1, num_cams, C, H, W]
                - tactile: [B, tactile_dim] or [B, 1, tactile_dim] (required)
                - action: [B, T, action_dim] (training only)
                - tactile_next: [B, T, tactile_dim] (training only, when num_tac_queries > 0)

        Returns:
            a_hat: [B, chunk_size, action_dim]
            mu: [B, latent_dim]
            logvar: [B, latent_dim]
            tactile_hat: [B, num_tac_queries, tactile_dim] or None
        """
        # Drop obs_history_len=1 dimensions while keeping the camera axis intact.
        while len(batch['state'].shape) > 2 and batch['state'].shape[1] == 1:
            batch['state'] = batch['state'].squeeze(1)
        while len(batch['images'].shape) > 5 and batch['images'].shape[1] == 1:
            batch['images'] = batch['images'].squeeze(1)
        if 'tactile' in batch:
            while len(batch['tactile'].shape) > 2 and batch['tactile'].shape[1] == 1:
                batch['tactile'] = batch['tactile'].squeeze(1)

        image = batch['images']
        qpos = batch['state']
        if image.shape[1] != len(self.camera_names):
            raise ValueError(
                f"Image camera count mismatch: got image shape {tuple(image.shape)}, "
                f"but model has camera_names={self.camera_names}"
            )
        if self.training:
            actions = batch['action'][:, :self.chunk_size]

        bs, _ = qpos.shape

        # Obtain latent z from action sequence
        if self.training:
            action_embed = self.encoder_action_proj(actions)
            qpos_embed = self.encoder_joint_proj(qpos)
            qpos_embed = torch.unsqueeze(qpos_embed, axis=1)
            cls_embed = self.cls_embed.weight
            cls_embed = torch.unsqueeze(cls_embed, axis=0).repeat(bs, 1, 1)
            encoder_input = torch.cat([cls_embed, qpos_embed, action_embed], axis=1)
            encoder_input = encoder_input.permute(1, 0, 2)

            pos_embed = self.pos_table.clone().detach()
            pos_embed = pos_embed.permute(1, 0, 2)
            encoder_output = self.encoder(encoder_input, pos=pos_embed)
            encoder_output = encoder_output[0]
            latent_info = self.latent_proj(encoder_output)
            mu = latent_info[:, :self.latent_dim]
            logvar = latent_info[:, self.latent_dim:]
            latent_sample = reparametrize(mu, logvar, self.latent_generator)
            latent_input = self.latent_out_proj(latent_sample)
        else:
            mu = logvar = torch.zeros([bs, self.latent_dim], dtype=torch.float32).to(qpos.device)
            latent_sample = torch.zeros([bs, self.latent_dim], dtype=torch.float32).to(qpos.device)
            latent_input = self.latent_out_proj(latent_sample)

        # Image observation features and position embeddings
        all_cam_features = []
        all_cam_pos = []
        for cam_id, cam_name in enumerate(self.camera_names):
            features, pos = self.backbones[cam_id](image[:, cam_id])
            features = features[0]
            pos = pos[0]
            all_cam_features.append(self.input_proj(features))
            all_cam_pos.append(pos)

        # Proprioception features
        proprio_input = self.input_proj_robot_state(qpos)

        # Fold camera dimension into width dimension
        src = torch.cat(all_cam_features, axis=3)
        pos = torch.cat(all_cam_pos, axis=3)

        # Initialize tactile variables
        tactile_pred_input = None
        tactile_hat = None

        # Step 1: Process current tactile as input (always present in VitacFormer)
        tactile = batch['tactile']  # [B, tactile_dim]
        tactile_input = self.input_proj_tactile(tactile)  # [B, hidden_dim]

        # Step 2: Predict future tactile (if enabled)
        if self.predict_tactile:
            # First transformer pass: predict tactile
            hs_tactile = self.transformer(
                src, None,
                self.query_embed_tactile.weight,
                pos, latent_input, proprio_input,
                self.additional_pos_embed.weight,
                tactile_input,  # Current tactile context
                None  # No predicted tactile yet (first pass)
            )[-1]

            # Predict tactile from transformer output
            tactile_hat = self.tactile_head(hs_tactile)  # [B, num_tac_queries, tactile_dim]

            # Prepare predicted tactile as input for action prediction
            B, T, D = tactile_hat.shape
            tactile_pred_input = tactile_hat.view(B, T * D)  # Flatten
            tactile_pred_input = self.predict_proj_tactile(tactile_pred_input)  # [B, hidden_dim]

        # Step 3: Predict actions (always executed)
        hs = self.transformer(
            src, None,
            self.query_embed.weight,
            pos, latent_input, proprio_input,
            self.additional_pos_embed.weight,
            tactile_input,      # Current tactile context
            tactile_pred_input  # Predicted tactile context (or None)
        )[-1]

        a_hat = self.action_head(hs)

        return a_hat, mu, logvar, tactile_hat

    def get_action(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Inference method for action prediction

        Args:
            batch: Input batch

        Returns:
            a_hat: Predicted actions [B, chunk_size, action_dim]
        """
        a_hat, mu, logvar, tactile_hat = self.forward(batch)
        return a_hat

    def compute_loss(self, batch: Dict[str, torch.Tensor], criterion: nn.Module) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Compute training loss

        Args:
            batch: Training batch with ground truth
            criterion: Loss function (e.g., MSELoss)

        Returns:
            total_loss: Combined loss for backprop
            loss_scalar: Dict of individual loss components for logging
        """
        a_hat, mu, logvar, tactile_hat = self.forward(batch)

        # Action loss
        action_gt = batch['action'][:, :self.chunk_size]
        is_pad = batch['is_pad'][:, :self.chunk_size]
        mask = (~is_pad).unsqueeze(-1).float()

        a_hat = a_hat * mask
        action_gt = action_gt * mask

        base_loss = criterion(a_hat[..., :6], action_gt[..., :6])
        finger_loss = criterion(a_hat[..., 6:], action_gt[..., 6:])
        loss_action = base_loss + finger_loss

        # Tactile loss (only if predicting and training)
        loss_tactile = torch.tensor(0.0).to(loss_action.device)
        if self.predict_tactile and self.training:
            tactile_gt = batch['tactile_next'][:, :self.num_tac_queries]
            tactile_is_pad = batch.get('tactile_next_is_pad')
            if tactile_is_pad is not None:
                tactile_mask = (~tactile_is_pad[:, :self.num_tac_queries]).unsqueeze(-1).float()
                tactile_hat = tactile_hat * tactile_mask
                tactile_gt = tactile_gt * tactile_mask
            loss_tactile = criterion(tactile_hat, tactile_gt)

        # KL divergence loss
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        kl_loss = kl_loss / mu.shape[0]

        # Total loss
        total_loss = loss_action + loss_tactile + 10 * kl_loss

        # Loss scalars for logging
        loss_scalar = {
            'base_loss': base_loss.clone().detach().cpu(),
            'finger_loss': finger_loss.clone().detach().cpu(),
            'tactile_loss': loss_tactile.clone().detach().cpu(),
            'kl_loss': kl_loss.clone().detach().cpu()
        }

        return total_loss, loss_scalar


def build(config):
    """Build VitacFormer model from config"""
    model = VitacFormer(config)

    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("number of parameters: %.2fM" % (n_parameters/1e6,))

    return model
