"""Single shared entry point for Objective 1 experiments and train-only smoke runs."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, is_dataclass, replace
from pathlib import Path
from typing import Any

from ml.config import (
    CHECKPOINT_DIR_ENV,
    MANIFEST_ENV,
    AppConfig,
    load_config,
)
from ml.data.loader import create_dataloaders
from ml.models.factory import create_configured_model
from ml.training.checkpoint import CheckpointManager
from ml.training.trainer import (
    TrainingResult,
    TrainingSmokeTestResult,
    fit,
    run_training_only_smoke_test,
    seed_everything,
)

SUPPORTED_MODELS = ("mobilenet_v3_small", "efficientnet_b0", "resnet18")


def run_experiment(
    model_identifier: str,
    experiment_config: AppConfig | str | Path,
    manifest_path: str | Path,
    run_identifier: str,
    output_directory: str | Path,
    *,
    training_only_smoke_test: bool = False,
    smoke_test_max_training_records: int = 8,
    resume_checkpoint: str | Path | None = None,
) -> TrainingResult | TrainingSmokeTestResult:
    """Run one configured experiment using the existing M2–M4 components.

    No test-split loader is constructed. Smoke-test mode constructs only a
    training-split loader and runs one epoch without validation metrics.
    """
    if model_identifier not in SUPPORTED_MODELS:
        raise ValueError(
            f"Unknown model identifier {model_identifier!r}; supported: {', '.join(SUPPORTED_MODELS)}"
        )
    if smoke_test_max_training_records <= 0:
        raise ValueError("smoke_test_max_training_records must be positive")

    output_path = Path(output_directory).expanduser().resolve()
    manifest = Path(manifest_path).expanduser().resolve()
    if isinstance(experiment_config, AppConfig):
        config = experiment_config
    else:
        config = load_config(
            Path(experiment_config),
            environ={
                MANIFEST_ENV: str(manifest),
                CHECKPOINT_DIR_ENV: str(output_path),
            },
        )

    if config.model.pretrained:
        raise ValueError("M5.1 does not download pretrained weights; set model.pretrained = false")
    config = replace(
        config,
        dataset=replace(config.dataset, manifest_path=str(manifest)),
        model=replace(config.model, architecture=model_identifier),
        training=replace(config.training, checkpoint_directory=str(output_path)),
    )
    if training_only_smoke_test:
        config = replace(config, experiment=replace(config.experiment, epochs=1))
    checkpoint_manager = CheckpointManager(output_path, run_identifier)

    # Seed before model construction so random initialization is part of the
    # reproducible experiment, not just the subsequent data/training loop.
    seed_everything(config.experiment.random_seed, deterministic=config.training.deterministic)

    requested_splits = ("train",) if training_only_smoke_test else ("train", "validation")
    loaders = create_dataloaders(
        config,
        requested_splits,
        training_sample_limit=(smoke_test_max_training_records if training_only_smoke_test else None),
    )
    model = create_configured_model(config)
    if training_only_smoke_test:
        if resume_checkpoint is not None:
            raise ValueError("Checkpoint resumption is not supported in training-only smoke-test mode")
        return run_training_only_smoke_test(
            model,
            loaders["train"],
            config,
            model_identifier=model_identifier,
            checkpoint_manager=checkpoint_manager,
        )
    return fit(
        model,
        loaders["train"],
        loaders["validation"],
        config,
        model_identifier=model_identifier,
        checkpoint_manager=checkpoint_manager,
        resume_from=resume_checkpoint,
    )


def _json_default(value: Any) -> Any:
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, Path):
        return str(value)
    return str(value)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run one NeuroAnvesha Objective 1 experiment")
    parser.add_argument("--model", required=True, choices=SUPPORTED_MODELS)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output-directory", required=True, type=Path)
    parser.add_argument(
        "--resume-from",
        type=Path,
        default=None,
        help="Resume from a compatible latest training checkpoint; writes under this run ID",
    )
    parser.add_argument(
        "--training-only-smoke-test",
        action="store_true",
        help="one training-only epoch; no validation/test samples or research metrics",
    )
    parser.add_argument(
        "--smoke-test-max-training-records",
        type=int,
        default=8,
        help="maximum training-partition records used in training-only smoke-test mode (default: 8)",
    )
    args = parser.parse_args(argv)
    result = run_experiment(
        args.model,
        args.config,
        args.manifest,
        args.run_id,
        args.output_directory,
        resume_checkpoint=args.resume_from,
        training_only_smoke_test=args.training_only_smoke_test,
        smoke_test_max_training_records=args.smoke_test_max_training_records,
    )
    print(json.dumps(asdict(result), indent=2, default=_json_default))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
