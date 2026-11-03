"""Training routines (implemented in later milestones)."""
"""Shared training engine, checkpointing, optimizer, and reproducibility tools."""

from ml.training.trainer import (
    EpochMetrics,
    TrainingResult,
    TrainingSmokeTestResult,
    evaluate,
    fit,
    run_training_only_smoke_test,
    seed_everything,
)

__all__ = [
    "EpochMetrics",
    "TrainingResult",
    "TrainingSmokeTestResult",
    "evaluate",
    "fit",
    "run_training_only_smoke_test",
    "seed_everything",
]
