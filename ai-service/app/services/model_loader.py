"""Fail-closed loading of trusted Objective 1 training checkpoints."""

from __future__ import annotations

import hashlib
import math
import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any
from uuid import UUID

CHECKPOINT_ENV = "NEUROANVESHA_MODEL_CHECKPOINT"
CHECKPOINT_SHA256_ENV = "NEUROANVESHA_MODEL_CHECKPOINT_SHA256"
DEVICE_ENV = "NEUROANVESHA_MODEL_DEVICE"
SUPPORTED_MODELS = ("mobilenet_v3_small", "efficientnet_b0", "resnet18")


class CheckpointLoadError(ValueError):
    """Raised when a checkpoint is missing, unsafe, or incompatible."""


@dataclass(frozen=True)
class LoadedModel:
    model: Any
    model_identifier: str
    model_version_id: UUID
    class_names: tuple[str, ...]
    input_dimensions: tuple[int, int, int]
    image_width: int
    image_height: int
    normalization_mean: tuple[float, float, float]
    normalization_std: tuple[float, float, float]
    device: Any
    device_name: str
    checkpoint_sha256: str


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_checkpoint(
    checkpoint_path: str | Path,
    *,
    expected_sha256: str | None = None,
    requested_device: str = "auto",
) -> LoadedModel:
    """Load a compatible M4 checkpoint. Checkpoints must be trusted files.

    ``weights_only=True`` prevents arbitrary Python object deserialization.
    Checkpoint paths are configuration, never request data.
    """
    path = Path(checkpoint_path).expanduser().resolve()
    if not path.is_file():
        raise CheckpointLoadError("Configured model checkpoint does not exist.")
    digest = _sha256(path)
    if expected_sha256 and digest.lower() != expected_sha256.strip().lower():
        raise CheckpointLoadError("Configured model checkpoint SHA-256 does not match.")

    try:
        import torch

        payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise CheckpointLoadError("Configured model checkpoint could not be safely loaded.") from exc

    if not isinstance(payload, dict) or payload.get("format_version") != 1:
        raise CheckpointLoadError("Unsupported model checkpoint format.")
    if payload.get("run_mode") == "training_only_smoke_test" or payload.get("research_performance_claims") is False:
        raise CheckpointLoadError("Training-only smoke-test checkpoints cannot serve inference.")

    model_identifier = payload.get("model_identifier")
    if model_identifier not in SUPPORTED_MODELS:
        raise CheckpointLoadError("Checkpoint architecture is unsupported.")
    raw_model_version_id = payload.get("model_version_id")
    if not isinstance(raw_model_version_id, str):
        raise CheckpointLoadError("Checkpoint model-version identity metadata is missing.")
    try:
        model_version_id = UUID(raw_model_version_id)
    except (ValueError, AttributeError, TypeError) as exc:
        raise CheckpointLoadError("Checkpoint model-version identity metadata is invalid.") from exc
    configuration = payload.get("configuration")
    if not isinstance(configuration, dict):
        raise CheckpointLoadError("Checkpoint configuration metadata is missing.")
    experiment = configuration.get("experiment")
    model_settings = configuration.get("model")
    preprocessing = configuration.get("preprocessing")
    if not all(isinstance(item, dict) for item in (experiment, model_settings, preprocessing)):
        raise CheckpointLoadError("Checkpoint experiment/model/preprocessing metadata is invalid.")
    if model_settings.get("architecture") != model_identifier:
        raise CheckpointLoadError("Checkpoint architecture metadata is inconsistent.")
    class_names = experiment.get("class_names")
    if (
        not isinstance(class_names, (list, tuple))
        or len(class_names) != 4
        or any(not isinstance(name, str) for name in class_names)
        or len(set(class_names)) != 4
    ):
        raise CheckpointLoadError("Checkpoint must define four unique classes in order.")
    if model_settings.get("num_classes") != 4 or model_settings.get("input_channels") != 3:
        raise CheckpointLoadError("Checkpoint must describe a four-class RGB model.")
    if model_settings.get("pretrained") is not False:
        raise CheckpointLoadError("Inference checkpoints must use the trained state without pretrained downloads.")

    width = experiment.get("image_width")
    height = experiment.get("image_height")
    if not isinstance(width, int) or not isinstance(height, int) or width <= 0 or height <= 0:
        raise CheckpointLoadError("Checkpoint input dimensions are invalid.")
    mean = preprocessing.get("normalization_mean")
    std = preprocessing.get("normalization_std")
    if (
        not isinstance(mean, (list, tuple)) or len(mean) != 3
        or not isinstance(std, (list, tuple)) or len(std) != 3
        or any(not isinstance(value, (float, int)) for value in (*mean, *std))
        or any(not math.isfinite(float(value)) for value in (*mean, *std))
        or any(float(value) <= 0 for value in std)
    ):
        raise CheckpointLoadError("Checkpoint normalization metadata is invalid.")

    try:
        from ml.config import DEFAULT_CONFIG_PATH, load_config

        base_config = load_config(DEFAULT_CONFIG_PATH, environ={})
    except Exception as exc:
        raise CheckpointLoadError("Objective 1 configuration could not be loaded.") from exc
    if tuple(class_names) != base_config.experiment.class_names:
        raise CheckpointLoadError("Checkpoint class order does not match the canonical Objective 1 order.")

    used_splits = payload.get("used_splits")
    if not isinstance(used_splits, (list, tuple)) or not {"train", "validation"}.issubset(set(used_splits)):
        raise CheckpointLoadError("Checkpoint does not contain a completed train/validation run.")
    if "test" in used_splits:
        raise CheckpointLoadError("A checkpoint selected using test data cannot serve inference.")
    metric = payload.get("metric_value")
    if not isinstance(metric, (int, float)) or not math.isfinite(float(metric)):
        raise CheckpointLoadError("Checkpoint validation metric metadata is missing.")
    if not isinstance(payload.get("epoch"), int) or payload["epoch"] < 1:
        raise CheckpointLoadError("Checkpoint epoch metadata is invalid.")
    dataset_version = payload.get("dataset_version")
    if not isinstance(dataset_version, str) or not dataset_version.strip() or "synthetic" in dataset_version.lower():
        raise CheckpointLoadError("Checkpoint dataset metadata is missing or synthetic.")
    epoch_metrics = payload.get("epoch_metrics")
    if not isinstance(epoch_metrics, dict) or not isinstance(epoch_metrics.get("validation_metrics"), dict):
        raise CheckpointLoadError("Checkpoint validation metrics metadata is missing.")
    if not isinstance(payload.get("model_state_dict"), dict):
        raise CheckpointLoadError("Checkpoint model weights are missing.")
    metadata = payload.get("model_metadata")
    expected_dimensions = (3, height, width)
    if (
        not isinstance(metadata, dict)
        or metadata.get("model_identifier") != model_identifier
        or metadata.get("num_classes") != 4
        or tuple(metadata.get("expected_input_dimensions", ())) != expected_dimensions
    ):
        raise CheckpointLoadError("Checkpoint model metadata does not match its architecture or input configuration.")

    try:
        from ml.device import detect_device
        from ml.models.factory import create_model
        from ml.preprocessing.transforms import EvaluationTransform, ImageTransformConfig

        # A checkpoint must not report ready when its serving decoder/transform
        # dependencies are missing from the runtime.
        _ = EvaluationTransform, ImageTransformConfig

        config = replace(
            base_config,
            experiment=replace(
                base_config.experiment,
                class_names=tuple(str(value) for value in class_names),
                image_width=width,
                image_height=height,
            ),
            model=replace(
                base_config.model,
                architecture=model_identifier,
                num_classes=4,
                input_channels=3,
                pretrained=False,
            ),
            preprocessing=replace(
                base_config.preprocessing,
                normalization_mean=tuple(float(value) for value in mean),
                normalization_std=tuple(float(value) for value in std),
            ),
        )
        device_info = detect_device(requested_device)
        device = torch.device(device_info.selected)
        model = create_model(model_identifier, config)
        model.load_state_dict(payload["model_state_dict"], strict=True)
        model.to(device)
        model.eval()
    except Exception as exc:
        raise CheckpointLoadError("Checkpoint weights or runtime configuration are incompatible.") from exc

    return LoadedModel(
        model=model,
        model_identifier=model_identifier,
        model_version_id=model_version_id,
        class_names=tuple(str(value) for value in class_names),
        input_dimensions=(3, height, width),
        image_width=width,
        image_height=height,
        normalization_mean=tuple(float(value) for value in mean),
        normalization_std=tuple(float(value) for value in std),
        device=device,
        device_name=device_info.device_name,
        checkpoint_sha256=digest,
    )


def load_configured_model(environ: dict[str, str] | None = None) -> LoadedModel | None:
    """Load the configured checkpoint or return unavailable when none is set."""
    env = os.environ if environ is None else environ
    checkpoint = env.get(CHECKPOINT_ENV)
    if not checkpoint:
        return None
    return load_checkpoint(
        checkpoint,
        expected_sha256=env.get(CHECKPOINT_SHA256_ENV),
        requested_device=env.get(DEVICE_ENV, "auto").lower(),
    )
