"""Shared, reproducible train/validation engine for the supported classifiers."""

from __future__ import annotations

import os
import platform
import random
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import torch
from torch import nn
from torch.utils.data import DataLoader

from ml.config import AppConfig
from ml.device import DeviceInfo, detect_device
from ml.evaluation.metrics import classification_metrics
from ml.models.metadata import get_model_metadata
from ml.training.checkpoint import CheckpointManager
from ml.training.early_stopping import EarlyStopping
from ml.training.optim import create_optimizer, create_scheduler


@dataclass(frozen=True)
class EpochMetrics:
    epoch: int
    training_loss: float
    validation_loss: float
    validation_metrics: dict[str, object]
    learning_rate: float


@dataclass(frozen=True)
class TrainingResult:
    model_identifier: str
    device: DeviceInfo
    epochs_completed: int
    best_epoch: int
    best_metric_name: str
    best_metric_value: float
    stopped_early: bool
    history: tuple[EpochMetrics, ...]
    best_checkpoint: Path
    latest_checkpoint: Path
    history_file: Path


@dataclass(frozen=True)
class TrainingSmokeTestResult:
    run_mode: str
    model_identifier: str
    device: DeviceInfo
    epochs_completed: int
    training_records_used: int
    training_loss: float
    checkpoint: Path
    history_file: Path


def seed_everything(seed: int, *, deterministic: bool = True) -> None:
    """Seed supported RNGs and request deterministic PyTorch algorithms.

    Bitwise equality is not guaranteed across different devices, PyTorch builds,
    drivers, or hardware. CUBLAS configuration is set before this function
    initializes CUDA RNG state when deterministic mode is requested.
    """
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    try:
        import numpy as np
    except ImportError:
        np = None
    if np is not None:
        np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = deterministic
        torch.backends.cudnn.benchmark = not deterministic
    torch.use_deterministic_algorithms(deterministic, warn_only=True)


def _run_id() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}-{uuid4().hex[:8]}"


def _software_versions() -> dict[str, str]:
    try:
        import torchvision

        torchvision_version = torchvision.__version__
    except (ImportError, OSError):
        torchvision_version = "unavailable"
    return {
        "python": platform.python_version(),
        "pytorch": torch.__version__,
        "torchvision": torchvision_version,
    }


def _dataset_version(loader: DataLoader) -> str | None:
    dataset = loader.dataset
    while hasattr(dataset, "dataset"):
        dataset = dataset.dataset
    records = getattr(dataset, "records", None)
    versions = {record.dataset_version for record in records or () if hasattr(record, "dataset_version")}
    return next(iter(versions)) if len(versions) == 1 else None


def _batch_loss_and_size(loss: torch.Tensor, batch_size: int) -> float:
    return float(loss.detach().item()) * batch_size


def _train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    model.train()
    loss_total = 0.0
    sample_count = 0
    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, dtype=torch.int64, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()
        count = targets.size(0)
        loss_total += _batch_loss_and_size(loss, count)
        sample_count += count
    if sample_count == 0:
        raise ValueError("Training DataLoader yielded no samples")
    return loss_total / sample_count


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    *,
    device: torch.device,
    class_names: tuple[str, ...],
) -> tuple[float, dict[str, object]]:
    """Evaluate without gradients and return sample-weighted loss and metrics."""
    model.eval()
    criterion = nn.CrossEntropyLoss()
    loss_total = 0.0
    sample_count = 0
    targets_all: list[torch.Tensor] = []
    predictions_all: list[torch.Tensor] = []
    with torch.inference_mode():
        for inputs, targets in loader:
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, dtype=torch.int64, non_blocking=True)
            logits = model(inputs)
            loss = criterion(logits, targets)
            count = targets.size(0)
            loss_total += _batch_loss_and_size(loss, count)
            sample_count += count
            targets_all.append(targets.detach().cpu())
            predictions_all.append(logits.argmax(dim=1).detach().cpu())
    if sample_count == 0:
        raise ValueError("Validation DataLoader yielded no samples")
    metrics = classification_metrics(
        torch.cat(targets_all),
        torch.cat(predictions_all),
        class_names=class_names,
    )
    return loss_total / sample_count, metrics


def _metric_value(
    metric_name: str,
    validation_loss: float,
    validation_metrics: dict[str, object],
) -> float:
    if metric_name == "validation_loss":
        return validation_loss
    value = validation_metrics.get(metric_name)
    if not isinstance(value, (int, float)):
        raise ValueError(f"Validation metric {metric_name!r} is unavailable")
    return float(value)


def _checkpoint_payload(
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    config: AppConfig,
    model_identifier: str,
    device_info: DeviceInfo,
    epoch: int,
    metric_name: str,
    metric_value: float,
    epoch_metrics: EpochMetrics,
    history: list[dict[str, object]],
    run_metadata: dict[str, object],
) -> dict[str, object]:
    return {
        "format_version": 1,
        "model_identifier": model_identifier,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "epoch": epoch,
        "seed": config.experiment.random_seed,
        "metric_name": metric_name,
        "metric_value": metric_value,
        "epoch_metrics": asdict(epoch_metrics),
        "configuration": asdict(config),
        "device_info": asdict(device_info),
        "software_versions": _software_versions(),
        "history": history,
        **run_metadata,
    }


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    config: AppConfig,
    *,
    model_identifier: str | None = None,
    checkpoint_manager: CheckpointManager | None = None,
) -> TrainingResult:
    """Train using train and validation data only; test loaders are not accepted."""
    identifier = model_identifier or config.model.architecture
    if identifier != config.model.architecture:
        raise ValueError(
            f"Model identifier {identifier!r} does not match configured architecture "
            f"{config.model.architecture!r}"
        )

    seed_everything(config.experiment.random_seed, deterministic=config.training.deterministic)
    # Factory-created loaders have independent shuffle/worker generators; reset
    # them at each fit so reusing loader objects with the same seed is repeatable.
    for loader in (train_loader, validation_loader):
        if loader.generator is not None:
            loader.generator.manual_seed(config.experiment.random_seed)
    device_info = detect_device(config.experiment.device)
    device = torch.device(device_info.selected)
    model.to(device)
    optimizer = create_optimizer(model, config)
    scheduler = create_scheduler(optimizer, config)
    stopper = EarlyStopping(
        patience=config.training.early_stopping_patience,
        mode=config.training.early_stopping_mode,
        min_delta=config.training.early_stopping_min_delta,
    )
    manager = checkpoint_manager or CheckpointManager(
        Path(config.training.checkpoint_directory).expanduser(), _run_id()
    )
    started_at = datetime.now(timezone.utc)
    timer_started = time.perf_counter()
    model_metadata = asdict(get_model_metadata(model, identifier, config))
    run_metadata: dict[str, object] = {
        "run_identifier": manager.run_id,
        "dataset_manifest": config.dataset.manifest_path,
        "dataset_version": _dataset_version(train_loader),
        "used_splits": ["train", "validation"],
        "model_metadata": model_metadata,
        "started_at_utc": started_at.isoformat(),
        "checkpoint_locations": {
            "best": str(manager.best_path),
            "latest": str(manager.latest_path),
            "history": str(manager.history_path),
        },
    }
    history: list[dict[str, object]] = []
    epoch_records: list[EpochMetrics] = []
    criterion = nn.CrossEntropyLoss()
    stopped_early = False

    for epoch in range(1, config.experiment.epochs + 1):
        current_lr = float(optimizer.param_groups[0]["lr"])
        training_loss = _train_epoch(model, train_loader, optimizer, criterion, device)
        validation_loss, validation_metrics = evaluate(
            model,
            validation_loader,
            device=device,
            class_names=config.experiment.class_names,
        )
        monitored_value = _metric_value(
            config.training.early_stopping_metric, validation_loss, validation_metrics
        )
        should_stop = stopper.update(monitored_value, epoch)
        improved = stopper.best_epoch == epoch
        epoch_record = EpochMetrics(
            epoch=epoch,
            training_loss=training_loss,
            validation_loss=validation_loss,
            validation_metrics=validation_metrics,
            learning_rate=current_lr,
        )
        epoch_records.append(epoch_record)
        history.append(asdict(epoch_record))

        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(validation_loss)
            else:
                scheduler.step()

        payload = _checkpoint_payload(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            config=config,
            model_identifier=identifier,
            device_info=device_info,
            epoch=epoch,
            metric_name=config.training.early_stopping_metric,
            metric_value=monitored_value,
            epoch_metrics=epoch_record,
            history=history,
            run_metadata={**run_metadata, "elapsed_seconds": time.perf_counter() - timer_started},
        )
        history_document = {
            "model_identifier": identifier,
            **run_metadata,
            "elapsed_seconds": time.perf_counter() - timer_started,
            "seed": config.experiment.random_seed,
            "configuration": asdict(config),
            "device_info": asdict(device_info),
            "software_versions": _software_versions(),
            "history": history,
            "best_epoch": stopper.best_epoch,
            "best_metric_name": config.training.early_stopping_metric,
            "best_metric_value": stopper.best_value,
        }
        manager.save_epoch(payload, history_document, is_best=improved)
        if should_stop:
            stopped_early = True
            break

    if stopper.best_epoch is None or stopper.best_value is None:
        raise RuntimeError("Training completed without a validation checkpoint")
    return TrainingResult(
        model_identifier=identifier,
        device=device_info,
        epochs_completed=len(epoch_records),
        best_epoch=stopper.best_epoch,
        best_metric_name=config.training.early_stopping_metric,
        best_metric_value=stopper.best_value,
        stopped_early=stopped_early,
        history=tuple(epoch_records),
        best_checkpoint=manager.best_path,
        latest_checkpoint=manager.latest_path,
        history_file=manager.history_path,
    )


def run_training_only_smoke_test(
    model: nn.Module,
    train_loader: DataLoader,
    config: AppConfig,
    *,
    model_identifier: str,
    checkpoint_manager: CheckpointManager,
) -> TrainingSmokeTestResult:
    """Run exactly one optimizer epoch on a train-split loader, with no validation.

    This mode records a technical smoke run only. It computes no research
    metrics, performs no validation selection, and writes only a latest state.
    """
    if model_identifier != config.model.architecture:
        raise ValueError("Smoke-test model identifier must match configured architecture")
    dataset = train_loader.dataset
    while hasattr(dataset, "dataset"):
        dataset = dataset.dataset
    if getattr(dataset, "split", None) != "train":
        raise ValueError("Training-only smoke test requires a loader backed by the train split")
    seed_everything(config.experiment.random_seed, deterministic=config.training.deterministic)
    if train_loader.generator is not None:
        train_loader.generator.manual_seed(config.experiment.random_seed)
    device_info = detect_device(config.experiment.device)
    device = torch.device(device_info.selected)
    model.to(device)
    optimizer = create_optimizer(model, config)
    started_at = datetime.now(timezone.utc)
    timer_started = time.perf_counter()
    model_metadata = asdict(get_model_metadata(model, model_identifier, config))
    training_records_used = len(train_loader.dataset)
    training_loss = _train_epoch(
        model,
        train_loader,
        optimizer,
        nn.CrossEntropyLoss(),
        device,
    )
    history = {
        "run_mode": "training_only_smoke_test",
        "research_performance_claims": False,
        "model_identifier": model_identifier,
        "run_identifier": checkpoint_manager.run_id,
        "dataset_manifest": config.dataset.manifest_path,
        "dataset_version": _dataset_version(train_loader),
        "used_splits": ["train"],
        "model_metadata": model_metadata,
        "started_at_utc": started_at.isoformat(),
        "elapsed_seconds": time.perf_counter() - timer_started,
        "checkpoint_locations": {
            "best": None,
            "latest": str(checkpoint_manager.latest_path),
            "history": str(checkpoint_manager.history_path),
        },
        "seed": config.experiment.random_seed,
        "training_split_only": True,
        "training_records_used": training_records_used,
        "validation_metrics": None,
        "test_metrics": None,
        "configuration": asdict(config),
        "device_info": asdict(device_info),
        "software_versions": _software_versions(),
        "history": [{"epoch": 1, "training_loss": training_loss}],
    }
    payload = {
        "format_version": 1,
        "run_mode": "training_only_smoke_test",
        "research_performance_claims": False,
        "model_identifier": model_identifier,
        "run_identifier": checkpoint_manager.run_id,
        "dataset_manifest": config.dataset.manifest_path,
        "dataset_version": _dataset_version(train_loader),
        "used_splits": ["train"],
        "model_metadata": model_metadata,
        "started_at_utc": started_at.isoformat(),
        "elapsed_seconds": time.perf_counter() - timer_started,
        "checkpoint_locations": {
            "best": None,
            "latest": str(checkpoint_manager.latest_path),
            "history": str(checkpoint_manager.history_path),
        },
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": None,
        "epoch": 1,
        "seed": config.experiment.random_seed,
        "training_loss": training_loss,
        "training_split_only": True,
        "training_records_used": training_records_used,
        "validation_metrics": None,
        "test_metrics": None,
        "configuration": asdict(config),
        "device_info": asdict(device_info),
        "software_versions": _software_versions(),
    }
    checkpoint_manager.save_epoch(payload, history, is_best=False)
    return TrainingSmokeTestResult(
        run_mode="training_only_smoke_test",
        model_identifier=model_identifier,
        device=device_info,
        epochs_completed=1,
        training_records_used=training_records_used,
        training_loss=training_loss,
        checkpoint=checkpoint_manager.latest_path,
        history_file=checkpoint_manager.history_path,
    )
