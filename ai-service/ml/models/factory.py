"""Central construction API for supported torchvision architectures."""

from __future__ import annotations

from torch import nn

from ml.config import AppConfig
from ml.models.efficientnet_b0 import build_efficientnet_b0
from ml.models.mobilenetv3 import build_mobilenet_v3_small
from ml.models.resnet18 import build_resnet18

_BUILDERS = {
    "mobilenet_v3_small": build_mobilenet_v3_small,
    "efficientnet_b0": build_efficientnet_b0,
    "resnet18": build_resnet18,
}


def create_model(model_identifier: str, config: AppConfig) -> nn.Module:
    """Build one configured model; pretrained weights are explicitly opt-in."""
    try:
        builder = _BUILDERS[model_identifier]
    except KeyError as exc:
        supported = ", ".join(_BUILDERS)
        raise ValueError(
            f"Unknown model identifier {model_identifier!r}; supported identifiers: {supported}"
        ) from exc

    if model_identifier != config.model.architecture:
        raise ValueError(
            f"Requested model {model_identifier!r} does not match configured architecture "
            f"{config.model.architecture!r}"
        )
    return builder(
        num_classes=config.model.num_classes,
        input_channels=config.model.input_channels,
        pretrained=config.model.pretrained,
    )


def create_configured_model(config: AppConfig) -> nn.Module:
    """Build the architecture selected by the Objective 1 configuration."""
    return create_model(config.model.architecture, config)
