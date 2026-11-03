"""Torchvision MobileNetV3-Small construction."""

from __future__ import annotations

from torch import nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small


def build_mobilenet_v3_small(
    *, num_classes: int, input_channels: int = 3, pretrained: bool = False
) -> nn.Module:
    if pretrained and input_channels != 3:
        raise ValueError("Pretrained MobileNetV3-Small weights require 3 input channels")
    weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    model = mobilenet_v3_small(weights=weights)
    if input_channels != 3:
        old = model.features[0][0]
        model.features[0][0] = nn.Conv2d(
            input_channels, old.out_channels, old.kernel_size, old.stride, old.padding,
            old.dilation, old.groups, old.bias is not None, old.padding_mode,
        )
    final = model.classifier[-1]
    model.classifier[-1] = nn.Linear(final.in_features, num_classes)
    return model
