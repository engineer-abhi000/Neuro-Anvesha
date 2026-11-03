"""Run a labeled, CPU-only Objective 1 demonstration on generated images."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
import sys
import tempfile
from uuid import uuid4

import torch

SERVICE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SERVICE_ROOT))

from ml.config import DEFAULT_CONFIG_PATH, load_config
from ml.evaluation.compare import compare_runs
from ml.models.factory import create_configured_model
from ml.training.checkpoint import restore_checkpoint
from ml.training.run_experiment import SUPPORTED_MODELS, run_experiment
from ml.training.trainer import TrainingResult
from tests.synthetic_manifest import SyntheticManifest


def run_demo(output_directory: Path) -> dict[str, object]:
    output_directory = output_directory.expanduser().resolve()
    repository_root = Path(__file__).resolve().parents[1]
    if output_directory == repository_root or repository_root in output_directory.parents:
        raise ValueError("Synthetic demo output must be outside the Git repository")
    if not output_directory.is_dir():
        raise ValueError(f"Output directory must already exist and be writable: {output_directory}")

    demo_id = f"objective1-synthetic-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid4().hex[:8]}"
    run_output = output_directory
    base = load_config(DEFAULT_CONFIG_PATH, environ={})
    config = replace(
        base,
        experiment=replace(
            base.experiment,
            image_width=32,
            image_height=32,
            random_seed=2026,
            epochs=1,
            learning_rate=0.001,
            device="cpu",
        ),
        data_loader=replace(base.data_loader, batch_size=4, num_workers=0),
        model=replace(base.model, num_classes=4, input_channels=3, pretrained=False),
        training=replace(base.training, scheduler="none", deterministic=True),
    )

    histories: list[Path] = []
    runs: dict[str, dict[str, object]] = {}
    with SyntheticManifest() as fixture:
        for model_identifier in SUPPORTED_MODELS:
            model_config = replace(
                config,
                model=replace(config.model, architecture=model_identifier),
            )
            result = run_experiment(
                model_identifier=model_identifier,
                experiment_config=model_config,
                manifest_path=fixture.manifest_path,
                run_identifier=f"{demo_id}-{model_identifier}",
                output_directory=run_output,
            )
            if not isinstance(result, TrainingResult):
                raise RuntimeError(f"Expected train/validation result for {model_identifier}")

            restored = create_configured_model(model_config).cpu()
            payload = restore_checkpoint(result.best_checkpoint, restored, map_location="cpu")
            if payload.get("model_identifier") != model_identifier:
                raise RuntimeError(f"Restored checkpoint model mismatch for {model_identifier}")
            history_document = json.loads(result.history_file.read_text(encoding="utf-8"))
            history_document["run_mode"] = "synthetic_train_validation_demo"
            history_document["run_label"] = "SYNTHETIC SMOKE TEST — NOT RESEARCH RESULTS"
            history_document["research_performance_claims"] = False
            result.history_file.write_text(
                json.dumps(history_document, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            histories.append(result.history_file)
            runs[model_identifier] = {
                "epochs_completed": result.epochs_completed,
                "best_epoch": result.best_epoch,
                "device": result.device.selected,
                "training_loss": result.history[-1].training_loss,
                "validation_loss": result.history[-1].validation_loss,
                "best_checkpoint": str(result.best_checkpoint),
                "latest_checkpoint": str(result.latest_checkpoint),
                "history_file": str(result.history_file),
                "best_checkpoint_restored": True,
            }

    # This explicitly separate synthetic summary is the only path that opts in
    # to ranking the demo's synthetic validation records.
    comparison = compare_runs(histories, include_synthetic=True)
    report: dict[str, object] = {
        "run_id": demo_id,
        "run_label": "SYNTHETIC SMOKE TEST — NOT RESEARCH RESULTS",
        "research_performance_claims": False,
        "training_records_per_run": 4,
        "validation_records_per_run": 4,
        "test_records_used_for_training_or_selection": 0,
        "epochs_per_model": 1,
        "device": "cpu",
        "input_dimensions": [3, 32, 32],
        "random_seed": config.experiment.random_seed,
        "output_directory": str(run_output),
        "runs": runs,
        "synthetic_validation_comparison": comparison,
    }
    report_path = run_output / f"{demo_id}-synthetic-comparison.json"
    if report_path.exists():
        raise FileExistsError(f"Refusing to overwrite synthetic demo report: {report_path}")
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=Path(tempfile.gettempdir()),
        help="existing external output directory; all files use a unique synthetic run prefix",
    )
    args = parser.parse_args(argv)
    run_demo(args.output_directory)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
