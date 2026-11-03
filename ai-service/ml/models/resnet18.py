"""Torchvision ResNet-18 construction."""

from __future__ import annotations

from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


def build_resnet18(
    *, num_classes: int, input_channels: int = 3, pretrained: bool = False
) -> nn.Module:
    if pretrained and input_channels != 3:
        raise ValueError("Pretrained ResNet-18 weights require 3 input channels")
    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = resnet18(weights=weights)
    if input_channels != 3:
        old = model.conv1
        model.conv1 = nn.Conv2d(
            input_channels, old.out_channels, old.kernel_size, old.stride, old.padding,
            old.dilation, old.groups, old.bias is not None, old.padding_mode,
        )
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model
