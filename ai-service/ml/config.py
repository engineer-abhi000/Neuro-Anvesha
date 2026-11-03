"""Load initial experiment settings and environment overrides."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "objective1.example.toml"
MANIFEST_ENV = "NEUROANVESHA_DATASET_MANIFEST"
CHECKPOINT_DIR_ENV = "NEUROANVESHA_CHECKPOINT_DIR"


class ConfigError(ValueError):
    """Raised when the experiment configuration is incomplete or invalid."""


@dataclass(frozen=True)
class DatasetConfig:
    manifest_path: str | None


@dataclass(frozen=True)
class ExperimentConfig:
    class_names: tuple[str, ...]
    image_width: int
    image_height: int
    random_seed: int
    epochs: int
    learning_rate: float
    device: str


@dataclass(frozen=True)
class PreprocessingConfig:
    normalization_mean: tuple[float, float, float]
    normalization_std: tuple[float, float, float]
    training_horizontal_flip_probability: float


@dataclass(frozen=True)
class DataLoaderConfig:
    batch_size: int
    num_workers: int
    pin_memory: bool
    drop_last: bool


@dataclass(frozen=True)
class ModelConfig:
    architecture: str
    num_classes: int
    input_channels: int
    pretrained: bool


@dataclass(frozen=True)
class TrainingConfig:
    optimizer: str
    weight_decay: float
    momentum: float
    scheduler: str
    scheduler_step_size: int
    scheduler_gamma: float
    plateau_factor: float
    plateau_patience: int
    early_stopping_metric: str
    early_stopping_mode: str
    early_stopping_patience: int
    early_stopping_min_delta: float
    deterministic: bool
    checkpoint_directory: str


@dataclass(frozen=True)
class AppConfig:
    dataset: DatasetConfig
    experiment: ExperimentConfig
    preprocessing: PreprocessingConfig
    data_loader: DataLoaderConfig
    model: ModelConfig
    training: TrainingConfig


def load_config(
    path: Path = DEFAULT_CONFIG_PATH,
    *,
    environ: Mapping[str, str] | None = None,
) -> AppConfig:
    """Read TOML settings; an environment variable can override the manifest.

    Loading configuration never opens or validates the dataset manifest itself.
    """
    try:
        with path.open("rb") as stream:
            raw = tomllib.load(stream)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ConfigError(f"Could not read configuration: {path}") from exc

    dataset = raw.get("dataset", {})
    experiment = raw.get("experiment", {})
    preprocessing = raw.get("preprocessing", {})
    data_loader = raw.get("data_loader", {})
    model = raw.get("model", {})
    training = raw.get("training", {})
    env = os.environ if environ is None else environ
    manifest = env.get(MANIFEST_ENV) or dataset.get("manifest_path") or None
    checkpoint_directory = (
        env.get(CHECKPOINT_DIR_ENV)
        or training.get("checkpoint_directory")
        or "~/.neuroanvesha/checkpoints"
    )

    try:
        class_names = tuple(str(name) for name in experiment["class_names"])
        settings = ExperimentConfig(
            class_names=class_names,
            image_width=int(experiment["image_width"]),
            image_height=int(experiment["image_height"]),
            random_seed=int(experiment["random_seed"]),
            epochs=int(experiment["epochs"]),
            learning_rate=float(experiment["learning_rate"]),
            device=str(experiment["device"]).lower(),
        )
        mean = tuple(float(value) for value in preprocessing["normalization_mean"])
        std = tuple(float(value) for value in preprocessing["normalization_std"])
        preprocessing_settings = PreprocessingConfig(
            normalization_mean=mean,  # type: ignore[arg-type]
            normalization_std=std,  # type: ignore[arg-type]
            training_horizontal_flip_probability=float(
                preprocessing["training_horizontal_flip_probability"]
            ),
        )
        loader_settings = DataLoaderConfig(
            batch_size=int(data_loader["batch_size"]),
            num_workers=int(data_loader["num_workers"]),
            pin_memory=bool(data_loader["pin_memory"]),
            drop_last=bool(data_loader["drop_last"]),
        )
        model_settings = ModelConfig(
            architecture=str(model.get("architecture", "resnet18")).lower(),
            num_classes=int(model.get("num_classes", len(class_names))),
            input_channels=int(model.get("input_channels", 3)),
            pretrained=bool(model.get("pretrained", False)),
        )
        training_settings = TrainingConfig(
            optimizer=str(training.get("optimizer", "adam")).lower(),
            weight_decay=float(training.get("weight_decay", 0.0001)),
            momentum=float(training.get("momentum", 0.9)),
            scheduler=str(training.get("scheduler", "step_lr")).lower(),
            scheduler_step_size=int(training.get("scheduler_step_size", 3)),
            scheduler_gamma=float(training.get("scheduler_gamma", 0.1)),
            plateau_factor=float(training.get("plateau_factor", 0.5)),
            plateau_patience=int(training.get("plateau_patience", 2)),
            early_stopping_metric=str(training.get("early_stopping_metric", "f1_macro")).lower(),
            early_stopping_mode=str(training.get("early_stopping_mode", "max")).lower(),
            early_stopping_patience=int(training.get("early_stopping_patience", 5)),
            early_stopping_min_delta=float(training.get("early_stopping_min_delta", 0.0)),
            deterministic=bool(training.get("deterministic", True)),
            checkpoint_directory=str(checkpoint_directory),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ConfigError("Experiment, preprocessing, or data-loader settings are missing or invalid") from exc

    if len(settings.class_names) != 4 or len(set(settings.class_names)) != 4:
        raise ConfigError("Exactly four unique class names are required")
    if settings.image_width <= 0 or settings.image_height <= 0:
        raise ConfigError("Image dimensions must be positive")
    if settings.epochs <= 0 or settings.learning_rate <= 0:
        raise ConfigError("Epochs and learning rate must be positive")
    if settings.device not in {"auto", "cpu", "cuda"}:
        raise ConfigError("device must be auto, cpu, or cuda")
    if len(mean) != 3 or len(std) != 3 or any(value <= 0 for value in std):
        raise ConfigError("Normalization mean and std must each contain three channels; std must be positive")
    if not 0.0 <= preprocessing_settings.training_horizontal_flip_probability <= 1.0:
        raise ConfigError("Training horizontal-flip probability must be between 0 and 1")
    if loader_settings.batch_size <= 0 or loader_settings.num_workers < 0:
        raise ConfigError("Data-loader batch size must be positive and num_workers cannot be negative")
    if model_settings.num_classes != len(settings.class_names):
        raise ConfigError("model.num_classes must match the configured class_names count")
    if model_settings.input_channels <= 0:
        raise ConfigError("model.input_channels must be positive")
    if model_settings.architecture not in {"mobilenet_v3_small", "efficientnet_b0", "resnet18"}:
        raise ConfigError(
            "model.architecture must be one of: mobilenet_v3_small, efficientnet_b0, resnet18"
        )
    if training_settings.optimizer not in {"adam", "sgd"}:
        raise ConfigError("training.optimizer must be adam or sgd")
    if training_settings.weight_decay < 0 or training_settings.momentum < 0:
        raise ConfigError("training.weight_decay and training.momentum cannot be negative")
    if training_settings.scheduler not in {"none", "step_lr", "reduce_on_plateau"}:
        raise ConfigError("training.scheduler must be none, step_lr, or reduce_on_plateau")
    if training_settings.scheduler_step_size <= 0 or not 0 < training_settings.scheduler_gamma < 1:
        raise ConfigError("StepLR requires a positive step size and scheduler_gamma between 0 and 1")
    if not 0 < training_settings.plateau_factor < 1 or training_settings.plateau_patience < 0:
        raise ConfigError("ReduceLROnPlateau requires factor between 0 and 1 and nonnegative patience")
    if training_settings.early_stopping_metric not in {
        "accuracy", "precision_macro", "recall_macro", "f1_macro", "validation_loss"
    }:
        raise ConfigError("Unsupported training.early_stopping_metric")
    if training_settings.early_stopping_mode not in {"min", "max"}:
        raise ConfigError("training.early_stopping_mode must be min or max")
    if training_settings.early_stopping_patience < 0 or training_settings.early_stopping_min_delta < 0:
        raise ConfigError("Early-stopping patience and min_delta cannot be negative")
    if not training_settings.checkpoint_directory.strip():
        raise ConfigError("A checkpoint directory must be configured or supplied via NEUROANVESHA_CHECKPOINT_DIR")

    return AppConfig(
        dataset=DatasetConfig(manifest_path=manifest),
        experiment=settings,
        preprocessing=preprocessing_settings,
        data_loader=loader_settings,
        model=model_settings,
        training=training_settings,
    )
