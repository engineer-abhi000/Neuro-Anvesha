"""Model metadata derived from actual instantiated modules."""

from __future__ import annotations

from dataclasses import dataclass

from torch import nn

from ml.config import AppConfig


@dataclass(frozen=True)
class ModelMetadata:
    model_identifier: str
    architecture_variant: str
    total_parameters: int
    trainable_parameters: int
    num_classes: int
    expected_input_dimensions: tuple[int, int, int]


ARCHITECTURE_VARIANTS = {
    "mobilenet_v3_small": "torchvision MobileNetV3-Small",
    "efficientnet_b0": "torchvision EfficientNet-B0",
    "resnet18": "torchvision ResNet-18",
}


def get_model_metadata(model: nn.Module, model_identifier: str, config: AppConfig) -> ModelMetadata:
    """Report architecture and parameter facts from a constructed model/config."""
    try:
        variant = ARCHITECTURE_VARIANTS[model_identifier]
    except KeyError as exc:
        raise ValueError(f"Unknown model identifier {model_identifier!r}") from exc

    parameters = tuple(model.parameters())
    return ModelMetadata(
        model_identifier=model_identifier,
        architecture_variant=variant,
        total_parameters=sum(parameter.numel() for parameter in parameters),
        trainable_parameters=sum(parameter.numel() for parameter in parameters if parameter.requires_grad),
        num_classes=config.model.num_classes,
        expected_input_dimensions=(
            config.model.input_channels,
            config.experiment.image_height,
            config.experiment.image_width,
        ),
    )
