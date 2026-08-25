# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
"""
DETR model and criterion classes.
"""
import torch
from torch import nn
from .backbone import build_backbone
from .transformer import build_transformer, TransformerEncoder, TransformerEncoderLayer
from .auxiliary_heads import UpsampleRgbDecoder
from .action_heads import build_action_head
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


class DETRVAE(nn.Module):
    """ This is the DETR module that performs object detection """
    def __init__(self, **kwargs):
        """ Initializes the model.
        Parameters:
            backbones: torch module of the backbone to be used. See backbone.py
            transformer: torch module of the transformer architecture. See transformer.py
            state_dim: robot state dimension of the environment
            chunk_size: number of action queries predicted at each step
            aux_loss: True if auxiliary decoding losses (loss at each decoder layer) are to be used.
        """
        super().__init__()

        # Convert kwargs to DictConfig for cleaner access
        from omegaconf import OmegaConf
        config = OmegaConf.create(kwargs)

        self.backbones = []
        for _ in config.camera_names:
            backbone = build_backbone(config)
            self.backbones.append(backbone)
        self.camera_names = config.camera_names

        self.encoder = build_encoder(config)
        self.transformer = build_transformer(config)
        self.chunk_size = config.chunk_size
        self.latent_seed = config.get("latent_seed", None)
        self.latent_generator = None
        if self.latent_seed is not None:
            self.latent_seed = int(self.latent_seed)
            self.latent_generator = torch.Generator(device="cpu")
            self.latent_generator.manual_seed(self.latent_seed)
            print(f"Latent generator seed: {self.latent_seed}")

        self.state_dim = config.state_dim
        self.action_dim = config.action_dim

        self.hidden_dim = self.transformer.d_model
        self.action_head_mode = str(config.get("action_head_mode", "shared"))
        self.action_head = build_action_head(
            self.action_head_mode,
            self.hidden_dim,
            self.action_dim,
        )
        if self.action_head_mode == "separate_query_linear":
            self.base_query_embed = nn.Embedding(self.chunk_size, self.hidden_dim)
            self.finger_query_embed = nn.Embedding(self.chunk_size, self.hidden_dim)
        else:
            self.query_embed = nn.Embedding(self.chunk_size, self.hidden_dim)
        self.use_rgb_reconstruction_aux = bool(config.get("use_rgb_reconstruction_aux", False))
        self.rgb_reconstruction_loss_weight = float(config.get("rgb_reconstruction_loss_weight", 0.05))
        self.rgb_reconstruction_loss_mode = str(config.get("rgb_reconstruction_loss_mode", "uniform"))
        self.rgb_reconstruction_size = int(config.get("rgb_reconstruction_size", 56))
        self.rgb_reconstruction_saliency_alpha = float(config.get("rgb_reconstruction_saliency_alpha", 10.0))
        if self.rgb_reconstruction_loss_mode not in {"uniform", "saliency_weighted"}:
            raise ValueError(
                "rgb_reconstruction_loss_mode must be 'uniform' or 'saliency_weighted', "
                f"got {self.rgb_reconstruction_loss_mode}"
            )

        self.input_proj = nn.Conv2d(self.backbones[0].num_channels, self.hidden_dim, kernel_size=1)
        self.backbones = nn.ModuleList(self.backbones)
        self.rgb_reconstruction_decoder = None
        if self.use_rgb_reconstruction_aux:
            self.rgb_reconstruction_decoder = UpsampleRgbDecoder(
                self.hidden_dim,
                output_size=self.rgb_reconstruction_size,
            )
        self.input_proj_robot_state = nn.Linear(self.state_dim, self.hidden_dim)

        # encoder extra parameters
        self.latent_dim = 32 # final size of latent z # TODO tune
        self.cls_embed = nn.Embedding(1, self.hidden_dim) # extra cls token embedding
        
        self.encoder_action_proj = nn.Linear(self.action_dim, self.hidden_dim) # project action to embedding
        self.encoder_joint_proj = nn.Linear(self.state_dim, self.hidden_dim)  # project qpos to embedding
        
        self.latent_proj = nn.Linear(self.hidden_dim, self.latent_dim*2) # project hidden state to latent std, var
        self.register_buffer('pos_table', get_sinusoid_encoding_table(1 + 1 + self.chunk_size, self.hidden_dim)) # [CLS], qpos, a_seq

        # decoder extra parameters
        self.latent_out_proj = nn.Linear(self.latent_dim, self.hidden_dim) # project latent sample to embedding
        self.additional_pos_embed = nn.Embedding(2, self.hidden_dim) # learned position embedding for proprio and latent

    def _decode_rgb_reconstruction(self, memory: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if not self.use_rgb_reconstruction_aux:
            return None
        if memory is None:
            raise RuntimeError("RGB reconstruction aux requested transformer memory, but memory is None.")
        image_tokens = memory[2:]
        side = int(np.sqrt(image_tokens.shape[0]))
        if side * side != image_tokens.shape[0]:
            raise ValueError(f"Expected square image memory tokens, got {image_tokens.shape[0]}.")
        image_memory = image_tokens.permute(1, 2, 0).reshape(memory.shape[1], self.hidden_dim, side, side)
        return self.rgb_reconstruction_decoder(image_memory)

    def _decoder_query_embed(self) -> torch.Tensor:
        if self.action_head_mode == "separate_query_linear":
            return torch.cat([self.base_query_embed.weight, self.finger_query_embed.weight], dim=0)
        return self.query_embed.weight

    def _predict_action(self, hs: torch.Tensor) -> torch.Tensor:
        if self.action_head_mode == "separate_query_linear":
            base_hs, finger_hs = hs.split(self.chunk_size, dim=1)
            return self.action_head(base_hs, finger_hs)
        return self.action_head(hs)

    def forward(self, batch: Dict[str, torch.Tensor]):
        """
        Forward pass of DETRVAE model

        Args:
            batch: Dict with keys:
                - state: [B, state_dim] or [B, 1, state_dim]
                - images: [B, num_cams, C, H, W] or [B, 1, num_cams, C, H, W]
                - action: [B, T, action_dim] (training only)

        Returns:
            a_hat: [B, chunk_size, action_dim] predicted actions
            mu: [B, latent_dim] latent mean
            logvar: [B, latent_dim] latent log variance
        """
        # Drop obs_history_len=1 dimensions while keeping the camera axis intact.
        while len(batch['state'].shape) > 2 and batch['state'].shape[1] == 1:
            batch['state'] = batch['state'].squeeze(1)
        while len(batch['images'].shape) > 5 and batch['images'].shape[1] == 1:
            batch['images'] = batch['images'].squeeze(1)

        image = batch['images']  # [B, num_cams, C, H, W]
        qpos = batch['state']  # [B, state_dim]
        if image.shape[1] != len(self.camera_names):
            raise ValueError(
                f"Image camera count mismatch: got image shape {tuple(image.shape)}, "
                f"but model has camera_names={self.camera_names}"
            )
        if self.training:
            actions = batch['action'][:, :self.chunk_size] # [B, T, action_dim]
        env_state = None
        
        bs, _ = qpos.shape
        ### Obtain latent z from action sequence
        if self.training:
            # project action sequence to embedding dim, and concat with a CLS token
            action_embed = self.encoder_action_proj(actions) # (bs, seq, hidden_dim)
            qpos_embed = self.encoder_joint_proj(qpos)  # (bs, hidden_dim)
            qpos_embed = torch.unsqueeze(qpos_embed, axis=1)  # (bs, 1, hidden_dim)
            cls_embed = self.cls_embed.weight # (1, hidden_dim)
            cls_embed = torch.unsqueeze(cls_embed, axis=0).repeat(bs, 1, 1) # (bs, 1, hidden_dim)
            encoder_input = torch.cat([cls_embed, qpos_embed, action_embed], axis=1) # (bs, seq+2, hidden_dim)
            encoder_input = encoder_input.permute(1, 0, 2) # (seq+2, bs, hidden_dim)
            
            # obtain position embedding
            pos_embed = self.pos_table.clone().detach()
            pos_embed = pos_embed.permute(1, 0, 2)  # (seq+2, 1, hidden_dim)
            # query model
            encoder_output = self.encoder(encoder_input, pos=pos_embed)
            encoder_output = encoder_output[0] # take cls output only
            latent_info = self.latent_proj(encoder_output)
            mu = latent_info[:, :self.latent_dim]
            logvar = latent_info[:, self.latent_dim:]
            latent_sample = reparametrize(mu, logvar, self.latent_generator)
            latent_input = self.latent_out_proj(latent_sample)
        else:
            mu = logvar = torch.zeros([bs, self.latent_dim], dtype=torch.float32).to(qpos.device)
            latent_sample = torch.zeros([bs, self.latent_dim], dtype=torch.float32).to(qpos.device)
            latent_input = self.latent_out_proj(latent_sample)

        if self.backbones is not None:
            # Image observation features and position embeddings
            all_cam_features = []
            all_cam_pos = []
            # assert len(self.camera_names)==4
            for cam_id, cam_name in enumerate(self.camera_names):
                features, pos = self.backbones[cam_id](image[:, cam_id]) # HARDCODED
                features = features[0] # take the last layer feature
                pos = pos[0]
                all_cam_features.append(self.input_proj(features))
                all_cam_pos.append(pos)

            # proprioception features
            proprio_input = self.input_proj_robot_state(qpos)
            # fold camera dimension into width dimension
            src = torch.cat(all_cam_features, axis=3)
            pos = torch.cat(all_cam_pos, axis=3)

            # Predict actions
            output = self.transformer(
                src, None,
                self._decoder_query_embed(),
                pos, latent_input, proprio_input,
                self.additional_pos_embed.weight,
                None,  # No tactile
                None,  # No predicted tactile
                return_memory=self.use_rgb_reconstruction_aux,
            )
            if self.use_rgb_reconstruction_aux:
                hs, memory = output
                hs = hs[-1]
            else:
                hs, memory = output[-1], None
        else:
            qpos = self.input_proj_robot_state(qpos)
            env_state = self.input_proj_env_state(env_state)
            transformer_input = torch.cat([qpos, env_state], axis=1) # seq length = 2
            hs = self.transformer(transformer_input, None, self._decoder_query_embed(), self.pos.weight)[-1]
            memory = None
        a_hat = self._predict_action(hs)
        rgb_reconstruction = self._decode_rgb_reconstruction(memory)
        return a_hat, mu, logvar, rgb_reconstruction

    def get_action(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        a_hat, mu, logvar,_ = self.forward(batch)
        return a_hat

    def _compute_rgb_reconstruction_loss(
        self,
        rgb_reconstruction: Optional[torch.Tensor],
        batch: Dict[str, torch.Tensor],
        device: torch.device,
    ) -> torch.Tensor:
        if rgb_reconstruction is None or "rgb_reconstruction_target" not in batch:
            return torch.tensor(0.0, device=device)
        target = batch["rgb_reconstruction_target"].to(device=device, dtype=rgb_reconstruction.dtype)
        if target.shape != rgb_reconstruction.shape:
            raise ValueError(
                f"rgb_reconstruction_target shape {tuple(target.shape)} does not match "
                f"prediction shape {tuple(rgb_reconstruction.shape)}"
            )
        loss = torch.abs(rgb_reconstruction - target)
        if self.rgb_reconstruction_loss_mode == "saliency_weighted":
            if "rgb_reconstruction_saliency" not in batch:
                raise KeyError("saliency_weighted RGB reconstruction requires batch['rgb_reconstruction_saliency'].")
            saliency = batch["rgb_reconstruction_saliency"].to(device=device, dtype=rgb_reconstruction.dtype)
            if saliency.shape[-2:] != target.shape[-2:]:
                raise ValueError(
                    f"rgb_reconstruction_saliency spatial shape {tuple(saliency.shape)} "
                    f"does not match target {tuple(target.shape)}"
                )
            weight = 1.0 + self.rgb_reconstruction_saliency_alpha * saliency
            loss = loss * weight
        return loss.mean()
    
    def compute_loss(self, batch: Dict[str, torch.Tensor], criterion: nn.Module) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Args:
            batch: Dict with keys including 'state', 'images', 'action'
            criterion: Loss function
        Returns:
            loss: Computed loss to backpropagate
            loss_scalar: Dict of individual loss components to log
        """
        a_hat, mu, logvar, rgb_reconstruction = self.forward(batch)
        action_gt = batch['action'][:, :self.chunk_size] # [B, T, action_dim]
        
        is_pad = batch['is_pad'][:, :self.chunk_size]  # [B, T]
        mask = (~is_pad).unsqueeze(-1).float()  # [B, T, 1], convert bool to float
        a_hat = a_hat * mask  # Mask
        action_gt = action_gt * mask  # Mask        

        base_loss = criterion(a_hat[..., :min(6, self.action_dim)], action_gt[..., :min(6, self.action_dim)])
        # ManiFeel USB controls a 6D Cartesian delta and has no gripper action.
        # The original Charger task has one or more dimensions after index 6.
        # Do not compute an MSE over an empty trailing tensor: reduction='mean'
        # would turn that otherwise valid 6D loss into NaN.
        if self.action_dim > 6:
            finger_loss = criterion(a_hat[..., 6:], action_gt[..., 6:])
        else:
            finger_loss = torch.zeros((), device=base_loss.device, dtype=base_loss.dtype)
        loss_action = base_loss + finger_loss

        # KL divergence loss
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        kl_loss = kl_loss / mu.shape[0]  # normalize by batch size
        rgb_reconstruction_loss = self._compute_rgb_reconstruction_loss(
            rgb_reconstruction,
            batch,
            loss_action.device,
        )
        weighted_rgb_reconstruction_loss = self.rgb_reconstruction_loss_weight * rgb_reconstruction_loss

        total_loss = loss_action + 10 * kl_loss + weighted_rgb_reconstruction_loss

        loss_scalar = {
            'base_loss': base_loss.clone().detach().cpu(),
            'finger_loss': finger_loss.clone().detach().cpu(),
            'kl_loss': kl_loss.clone().detach().cpu()
        }
        if self.use_rgb_reconstruction_aux:
            loss_scalar.update({
                'rgb_reconstruction_loss': rgb_reconstruction_loss.clone().detach().cpu(),
                'rgb_reconstruction_weighted_loss': weighted_rgb_reconstruction_loss.clone().detach().cpu(),
            })

        return total_loss, loss_scalar

def build_encoder(config):
    d_model = config.hidden_dim # 256
    dropout = config.dropout # 0.1
    nhead = config.nheads # 8
    dim_feedforward = config.dim_feedforward # 2048
    num_encoder_layers = config.enc_layers # 4 # TODO shared with VAE decoder
    normalize_before = config.pre_norm # False
    activation = "relu"

    encoder_layer = TransformerEncoderLayer(d_model, nhead, dim_feedforward,
                                            dropout, activation, normalize_before)
    encoder_norm = nn.LayerNorm(d_model) if normalize_before else None
    encoder = TransformerEncoder(encoder_layer, num_encoder_layers, encoder_norm)

    return encoder


def build(config):
    model = DETRVAE(config)

    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("number of parameters: %.2fM" % (n_parameters/1e6,))

    return model
