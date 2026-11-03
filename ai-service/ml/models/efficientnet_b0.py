"""Torchvision EfficientNet-B0 construction."""

from __future__ import annotations

from torch import nn
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0


def build_efficientnet_b0(
    *, num_classes: int, input_channels: int = 3, pretrained: bool = False
) -> nn.Module:
    if pretrained and input_channels != 3:
        raise ValueError("Pretrained EfficientNet-B0 weights require 3 input channels")
    weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model = efficientnet_b0(weights=weights)
    if input_channels != 3:
        old = model.features[0][0]
        model.features[0][0] = nn.Conv2d(
            input_channels, old.out_channels, old.kernel_size, old.stride, old.padding,
            old.dilation, old.groups, old.bias is not None, old.padding_mode,
        )
    final = model.classifier[-1]
    model.classifier[-1] = nn.Linear(final.in_features, num_classes)
    return model
