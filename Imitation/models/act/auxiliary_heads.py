import torch
from torch import nn


class UpsampleRgbDecoder(nn.Module):
    """Decode 7x7 transformer image memory into a low-resolution RGB image."""

    def __init__(self, hidden_dim: int, output_size: int = 56):
        super().__init__()
        if output_size <= 0 or output_size % 7 != 0:
            raise ValueError(f"rgb reconstruction output_size must be a positive multiple of 7, got {output_size}")

        blocks = []
        channels = hidden_dim
        size = 7
        while size < output_size:
            next_channels = max(64, channels // 2)
            blocks.extend(
                [
                    nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                    nn.Conv2d(channels, next_channels, kernel_size=3, padding=1),
                    nn.ReLU(inplace=True),
                ]
            )
            channels = next_channels
            size *= 2

        if size != output_size:
            raise ValueError(f"Cannot decode 7x7 memory to output_size={output_size} with x2 upsampling.")

        blocks.append(nn.Conv2d(channels, 3, kernel_size=3, padding=1))
        blocks.append(nn.Sigmoid())
        self.decoder = nn.Sequential(*blocks)

    def forward(self, image_memory: torch.Tensor) -> torch.Tensor:
        return self.decoder(image_memory)
