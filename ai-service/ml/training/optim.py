"""Configured optimizer and learning-rate scheduler construction."""

from __future__ import annotations

import torch
from torch import nn

from ml.config import AppConfig


def create_optimizer(model: nn.Module, config: AppConfig) -> torch.optim.Optimizer:
    settings = config.training
    learning_rate = config.experiment.learning_rate
    if settings.optimizer == "adam":
        return torch.optim.Adam(
            model.parameters(), lr=learning_rate, weight_decay=settings.weight_decay
        )
    if settings.optimizer == "sgd":
        return torch.optim.SGD(
            model.parameters(),
            lr=learning_rate,
            momentum=settings.momentum,
            weight_decay=settings.weight_decay,
        )
    raise ValueError(f"Unsupported optimizer {settings.optimizer!r}; expected 'adam' or 'sgd'")


def create_scheduler(
    optimizer: torch.optim.Optimizer, config: AppConfig
) -> torch.optim.lr_scheduler.LRScheduler | torch.optim.lr_scheduler.ReduceLROnPlateau | None:
    settings = config.training
    if settings.scheduler == "none":
        return None
    if settings.scheduler == "step_lr":
        return torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=settings.scheduler_step_size,
            gamma=settings.scheduler_gamma,
        )
    if settings.scheduler == "reduce_on_plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=settings.plateau_factor,
            patience=settings.plateau_patience,
        )
    raise ValueError(f"Unsupported scheduler {settings.scheduler!r}")
