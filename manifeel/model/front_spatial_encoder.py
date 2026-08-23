"""Spatially-aware ResNet-18 backbones for front-camera observations."""

from __future__ import annotations

from typing import Dict, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from diffusion_policy.common.pytorch_util import replace_submodules
from diffusion_policy.model.vision.multi_image_obs_encoder import MultiImageObsEncoder


class FrontSpatialResNet18(nn.Module):
    """ResNet-18 with semantic and spatial front-camera features.

    The spatial branch predicts 32 image keypoints from layer3; the semantic
    branch retains ResNet's layer4 global feature.  Their fusion always has
    dimension 512, matching ManiFeel's original ResNet-18 output.
    """

    def __init__(
        self,
        in_channels: int = 3,
        weights: str | None = "IMAGENET1K_V1",
        use_group_norm: bool = True,
    ):
        super().__init__()
        if in_channels < 3:
            raise ValueError(f"FrontSpatialResNet18 requires at least 3 input channels, got {in_channels}")

        resnet = torchvision.models.resnet18(weights=weights)
        if in_channels != 3:
            old_conv = resnet.conv1
            conv1 = nn.Conv2d(
                in_channels,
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
                conv1.weight.zero_()
                conv1.weight[:, :3].copy_(old_conv.weight)
                if old_conv.bias is not None:
                    conv1.bias.copy_(old_conv.bias)
            resnet.conv1 = conv1

        # Keep ResNet stages explicit: torchvision's forward() would apply its
        # own avgpool before we can obtain the layer3 feature map.
        self.conv1 = resnet.conv1
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4

        self.spatial_proj = nn.Conv2d(256, 32, kernel_size=1)
        self.semantic_pool = nn.AdaptiveAvgPool2d(1)
        self.fuse = nn.Linear(512 + 64, 512)
        self.output_norm = nn.LayerNorm(512)

        coord = torch.linspace(-1.0, 1.0, steps=16)
        y_grid, x_grid = torch.meshgrid(coord, coord, indexing="ij")
        # meshgrid can return expanded views with overlapping storage.  Buffers
        # must own contiguous storage so load_state_dict can copy into them.
        self.register_buffer("spatial_x_grid", x_grid.contiguous().view(1, 1, 16, 16))
        self.register_buffer("spatial_y_grid", y_grid.contiguous().view(1, 1, 16, 16))

        if use_group_norm:
            replace_submodules(
                root_module=self,
                predicate=lambda module: isinstance(module, nn.BatchNorm2d),
                func=lambda module: nn.GroupNorm(
                    num_groups=module.num_features // 16,
                    num_channels=module.num_features,
                ),
            )

    def _spatial_features(self, layer3: torch.Tensor) -> torch.Tensor:
        if layer3.shape[1:] != (256, 16, 16):
            raise ValueError(
                "FrontSpatialResNet18 expects layer3 features of shape "
                f"(B,256,16,16), got {tuple(layer3.shape)}"
            )
        logits = self.spatial_proj(layer3)
        weights = F.softmax(logits.flatten(start_dim=2), dim=-1).view_as(logits)
        x = (weights * self.spatial_x_grid).sum(dim=(2, 3))
        y = (weights * self.spatial_y_grid).sum(dim=(2, 3))
        return torch.cat((x, y), dim=1)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        if image.ndim != 4 or image.shape[1:] != (self.conv1.in_channels, 256, 256):
            raise ValueError(
                "FrontSpatialResNet18 expects image shape "
                f"(B,{self.conv1.in_channels},256,256), got {tuple(image.shape)}"
            )
        x = self.conv1(image)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        layer3 = self.layer3(x)
        spatial = self._spatial_features(layer3)
        layer4 = self.layer4(layer3)
        semantic = self.semantic_pool(layer4).flatten(start_dim=1)
        return self.output_norm(self.fuse(torch.cat((semantic, spatial), dim=1)))


class FrontSpatialMultiImageObsEncoder(MultiImageObsEncoder):
    """Use :class:`FrontSpatialResNet18` only for the named front RGB key."""

    def __init__(
        self,
        shape_meta: dict,
        rgb_model: Union[nn.Module, Dict[str, nn.Module]],
        front_key: str = "front",
        front_weights: str | None = "IMAGENET1K_V1",
        resize_shape: Union[Tuple[int, int], Dict[str, tuple], None] = None,
        crop_shape: Union[Tuple[int, int], Dict[str, tuple], None] = None,
        random_crop: bool = True,
        use_group_norm: bool = True,
        share_rgb_model: bool = False,
        imagenet_norm: bool = True,
    ):
        if share_rgb_model:
            raise ValueError("FrontSpatialMultiImageObsEncoder requires share_rgb_model=false")
        if front_key not in shape_meta["obs"]:
            raise ValueError(f"front key '{front_key}' is missing from shape_meta")
        if tuple(shape_meta["obs"][front_key]["shape"]) != (3, 256, 256):
            raise ValueError(f"front key '{front_key}' must have shape (3,256,256)")

        super().__init__(
            shape_meta=shape_meta,
            rgb_model=rgb_model,
            resize_shape=resize_shape,
            crop_shape=crop_shape,
            random_crop=random_crop,
            use_group_norm=use_group_norm,
            share_rgb_model=False,
            imagenet_norm=imagenet_norm,
        )
        self.key_model_map[front_key] = FrontSpatialResNet18(
            in_channels=3,
            weights=front_weights,
            use_group_norm=use_group_norm,
        )
