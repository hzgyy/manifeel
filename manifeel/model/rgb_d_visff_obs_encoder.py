"""RGB-depth early fusion plus ManiFeel's original TacFF observation branch."""

from __future__ import annotations

from typing import Dict, Sequence

import torch
import torch.nn as nn
import torchvision

from diffusion_policy.common.pytorch_util import replace_submodules
from diffusion_policy.model.common.module_attr_mixin import ModuleAttrMixin
from manifeel.model.front_spatial_encoder import FrontSpatialResNet18


class RGBDVisFFObsEncoder(ModuleAttrMixin):
    """Fuse front RGB/depth before one ResNet and encode TacFF with its own ResNet."""

    def __init__(
        self,
        shape_meta: dict,
        front_key: str = "front",
        fusion_keys: Sequence[str] = ("front_fingertip_depth",),
        tactile_key: str = "tactile_force_field_right",
        resnet_name: str = "resnet18",
        weights: str | None = "IMAGENET1K_V1",
        tactile_weights: str | None = None,
        use_group_norm: bool = True,
        imagenet_norm: bool = True,
        tactile_imagenet_norm: bool = True,
        front_spatial: bool = False,
        **_legacy_encoder_options,
    ):
        super().__init__()
        obs_meta = shape_meta["obs"]
        self.front_key = front_key
        self.fusion_keys = list(fusion_keys)
        self.tactile_key = tactile_key
        if front_key not in obs_meta or tuple(obs_meta[front_key]["shape"])[0] != 3:
            raise ValueError(f"front_key '{front_key}' must be a 3-channel observation in shape_meta")
        if tactile_key not in obs_meta:
            raise ValueError(f"tactile_key '{tactile_key}' is missing from shape_meta")
        if len(set(self.fusion_keys)) != len(self.fusion_keys) or front_key in self.fusion_keys:
            raise ValueError("fusion_keys must be unique and must not include front_key")

        front_shape = tuple(obs_meta[front_key]["shape"])
        fusion_channels = 0
        for key in self.fusion_keys:
            if key not in obs_meta:
                raise ValueError(f"fusion key '{key}' is missing from shape_meta")
            shape = tuple(obs_meta[key]["shape"])
            if len(shape) != 3 or shape[1:] != front_shape[1:]:
                raise ValueError(f"fusion key '{key}' must have shape (C,{front_shape[1]},{front_shape[2]}), got {shape}")
            fusion_channels += shape[0]

        tactile_shape = tuple(obs_meta[tactile_key]["shape"])
        if tactile_shape != (3, 10, 14):
            raise ValueError(f"{tactile_key} must have ManiFeel TacFF shape (3,10,14), got {tactile_shape}")

        self.key_shape_map = {key: tuple(value["shape"]) for key, value in obs_meta.items()}
        self.lowdim_keys = sorted(
            key for key, value in obs_meta.items()
            if value.get("type", "low_dim") == "low_dim"
        )
        self.rgbd_backbone = self._make_rgbd_backbone(
            resnet_name=resnet_name,
            weights=weights,
            fusion_channels=fusion_channels,
            use_group_norm=use_group_norm,
            front_spatial=front_spatial,
        )
        self.tactile_backbone = self._make_backbone(
            resnet_name=resnet_name,
            weights=tactile_weights,
            use_group_norm=use_group_norm,
        )
        self.imagenet_norm = imagenet_norm
        self.tactile_imagenet_norm = tactile_imagenet_norm
        self.register_buffer("imagenet_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("imagenet_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    @staticmethod
    def _make_backbone(resnet_name: str, weights: str | None, use_group_norm: bool) -> nn.Module:
        backbone = getattr(torchvision.models, resnet_name)(weights=weights)
        backbone.fc = nn.Identity()
        if use_group_norm:
            backbone = replace_submodules(
                root_module=backbone,
                predicate=lambda module: isinstance(module, nn.BatchNorm2d),
                func=lambda module: nn.GroupNorm(
                    num_groups=module.num_features // 16,
                    num_channels=module.num_features,
                ),
            )
        return backbone

    @classmethod
    def _make_rgbd_backbone(
        cls,
        resnet_name: str,
        weights: str | None,
        fusion_channels: int,
        use_group_norm: bool,
        front_spatial: bool,
    ) -> nn.Module:
        if front_spatial:
            if resnet_name != "resnet18":
                raise ValueError("front_spatial currently supports resnet18 only")
            return FrontSpatialResNet18(
                in_channels=3 + fusion_channels,
                weights=weights,
                use_group_norm=use_group_norm,
            )
        backbone = getattr(torchvision.models, resnet_name)(weights=weights)
        old_conv = backbone.conv1
        expanded_conv = nn.Conv2d(
            3 + fusion_channels,
            old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            dilation=old_conv.dilation,
            groups=old_conv.groups,
            bias=old_conv.bias is not None,
            padding_mode=old_conv.padding_mode,
        )
        with torch.no_grad():
            expanded_conv.weight.zero_()
            expanded_conv.weight[:, :3].copy_(old_conv.weight)
            if old_conv.bias is not None:
                expanded_conv.bias.copy_(old_conv.bias)
        backbone.conv1 = expanded_conv
        backbone.fc = nn.Identity()
        if use_group_norm:
            backbone = replace_submodules(
                root_module=backbone,
                predicate=lambda module: isinstance(module, nn.BatchNorm2d),
                func=lambda module: nn.GroupNorm(
                    num_groups=module.num_features // 16,
                    num_channels=module.num_features,
                ),
            )
        return backbone

    @staticmethod
    def _recover_image_range(value: torch.Tensor) -> torch.Tensor:
        """Undo ManiFeelDataset's fixed [0,1] -> [-1,1] image normalizer."""
        return (value + 1.0) * 0.5

    def _fused_rgbd(self, obs_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
        front = obs_dict[self.front_key]
        if tuple(front.shape[1:]) != self.key_shape_map[self.front_key]:
            raise ValueError(f"{self.front_key} expected {self.key_shape_map[self.front_key]}, got {tuple(front.shape[1:])}")
        front = self._recover_image_range(front)
        if self.imagenet_norm:
            front = (front - self.imagenet_mean) / self.imagenet_std
        images = [front]
        for key in self.fusion_keys:
            value = obs_dict[key]
            if tuple(value.shape[1:]) != self.key_shape_map[key]:
                raise ValueError(f"{key} expected {self.key_shape_map[key]}, got {tuple(value.shape[1:])}")
            images.append(self._recover_image_range(value))
        return torch.cat(images, dim=1)

    def _tactile_image(self, obs_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
        tactile = obs_dict[self.tactile_key]
        if tuple(tactile.shape[1:]) != self.key_shape_map[self.tactile_key]:
            raise ValueError(f"{self.tactile_key} expected {self.key_shape_map[self.tactile_key]}, got {tuple(tactile.shape[1:])}")
        # Preserve the original MultiImageObsEncoder preprocessing: TacFF stays
        # in the generic image-normalizer output range before ImageNet normalization.
        if self.tactile_imagenet_norm:
            tactile = (tactile - self.imagenet_mean) / self.imagenet_std
        return tactile

    def forward(self, obs_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
        rgbd = self._fused_rgbd(obs_dict)
        features = [self.rgbd_backbone(rgbd), self.tactile_backbone(self._tactile_image(obs_dict))]
        batch_size = rgbd.shape[0]
        for key in self.lowdim_keys:
            value = obs_dict[key]
            if value.shape[0] != batch_size or tuple(value.shape[1:]) != self.key_shape_map[key]:
                raise ValueError(f"{key} has incompatible shape {tuple(value.shape)}")
            features.append(value)
        return torch.cat(features, dim=-1)

    @torch.no_grad()
    def output_shape(self):
        example = {
            key: torch.zeros((1,) + shape, dtype=self.dtype, device=self.device)
            for key, shape in self.key_shape_map.items()
        }
        return self.forward(example).shape[1:]
