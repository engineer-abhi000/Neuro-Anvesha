"""Deterministic image conversion plus a separate configurable train transform."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from PIL import Image, ImageOps
import torch
from torch import Tensor


@dataclass(frozen=True)
class ImageTransformConfig:
    width: int
    height: int
    mean: tuple[float, float, float]
    std: tuple[float, float, float]


class EvaluationTransform:
    """Deterministic EXIF orientation, RGB conversion, resize and normalization."""

    def __init__(self, config: ImageTransformConfig) -> None:
        if config.width <= 0 or config.height <= 0:
            raise ValueError("Image width and height must be positive")
        if len(config.mean) != 3 or len(config.std) != 3:
            raise ValueError("RGB normalization requires three mean and std values")
        if any(value <= 0 for value in config.std):
            raise ValueError("Normalization std values must be positive")
        self.config = config
        self._mean = torch.tensor(config.mean, dtype=torch.float32).view(3, 1, 1)
        self._std = torch.tensor(config.std, dtype=torch.float32).view(3, 1, 1)

    def __call__(self, image: Image.Image) -> Tensor:
        image = ImageOps.exif_transpose(image).convert("RGB")
        image = image.resize((self.config.width, self.config.height), Image.Resampling.BILINEAR)
        # Copy into a bytearray-backed tensor, then convert to float so the
        # returned tensor does not depend on the lifetime of the PIL object.
        pixels = bytearray(image.tobytes())
        tensor = torch.frombuffer(pixels, dtype=torch.uint8)
        tensor = tensor.reshape(self.config.height, self.config.width, 3)
        tensor = tensor.permute(2, 0, 1).to(dtype=torch.float32).div_(255.0)
        return (tensor - self._mean) / self._std


class TrainingTransform:
    """Training-only augmentation wrapper, separate from evaluation transforms.

    Horizontal reflection is disabled by default: while it preserves coarse
    class labels in some tasks, it reverses laterality and may alter clinical
    interpretation. Enable only after protocol review confirms laterality is
    not an outcome of interest.
    """

    def __init__(
        self,
        base: EvaluationTransform,
        *,
        horizontal_flip_probability: float = 0.0,
    ) -> None:
        if not 0.0 <= horizontal_flip_probability <= 1.0:
            raise ValueError("horizontal_flip_probability must be between 0 and 1")
        self.base = base
        self.horizontal_flip_probability = horizontal_flip_probability

    def __call__(self, image: Image.Image) -> Tensor:
        tensor = self.base(image)
        if (
            self.horizontal_flip_probability > 0.0
            and torch.rand(()) < self.horizontal_flip_probability
        ):
            tensor = tensor.flip(-1)
        return tensor


def build_transforms(
    config: ImageTransformConfig,
    *,
    horizontal_flip_probability: float = 0.0,
) -> tuple[TrainingTransform, EvaluationTransform]:
    """Return distinct training and deterministic validation/test transforms."""
    evaluation = EvaluationTransform(config)
    training = TrainingTransform(
        evaluation,
        horizontal_flip_probability=horizontal_flip_probability,
    )
    return training, evaluation
