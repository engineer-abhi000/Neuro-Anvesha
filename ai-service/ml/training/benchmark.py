"""Run Objective 1 lightweight model benchmarks and select the winning architecture."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ml.config import AppConfig, load_config
from ml.evaluation.compare import compare_runs, format_markdown_table
from ml.training.run_experiment import SUPPORTED_MODELS, run_experiment


def run_benchmark(
    models: tuple[str, ...],
    config_path: Path | AppConfig,
    manifest_path: Path,
    output_directory: Path,
    *,
    benchmark_id: str | None = None,
    epochs: int | None = None,
    batch_size: int | None = None,
    learning_rate: float | None = None,
    smoke_test: bool = False,
    smoke_test_max_records: int = 8,
) -> dict[str, Any]:
    """Execute benchmarks across the specified lightweight models under identical conditions."""
    output_dir = Path(output_directory).expanduser().resolve()
    repository_root = Path(__file__).resolve().parents[3]
    try:
        output_dir.relative_to(repository_root)
    except ValueError:
        pass
    else:
        raise ValueError(
            f"Benchmark output directory must be outside the Git repository: {output_dir}"
        )
    if not models or len(set(models)) != len(models):
        raise ValueError("models must contain one or more unique model identifiers")
    unknown_models = [model for model in models if model not in SUPPORTED_MODELS]
    if unknown_models:
        raise ValueError(f"Unsupported model identifiers: {unknown_models}")
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = Path(manifest_path).expanduser().resolve()

    if isinstance(config_path, AppConfig):
        base_config = config_path
    else:
        base_config = load_config(Path(config_path))

    # Apply benchmark overrides if specified
    cfg = base_config
    if epochs is not None:
        cfg = replace(cfg, experiment=replace(cfg.experiment, epochs=epochs))
    if batch_size is not None:
        cfg = replace(cfg, data_loader=replace(cfg.data_loader, batch_size=batch_size))
    if learning_rate is not None:
        cfg = replace(cfg, experiment=replace(cfg.experiment, learning_rate=learning_rate))

    prefix = benchmark_id or f"obj1-benchmark-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"

    run_results = {}
    history_files = []

    print(f"========================================================================")
    print(f"Starting Objective 1 Benchmark Suite: {prefix}")
    print(f"Models: {', '.join(models)}")
    print(f"Manifest: {manifest}")
    print(f"Checkpoints Dir: {output_dir}")
    effective_epochs = 1 if smoke_test else cfg.experiment.epochs
    print(f"Epochs: {effective_epochs} | Batch Size: {cfg.data_loader.batch_size} | Seed: {cfg.experiment.random_seed}")
    print(f"Mode: {'SMOKE TEST ONLY' if smoke_test else 'FULL EVALUATION (Train + Val)'}")
    print(f"========================================================================\n")

    for idx, model_id in enumerate(models, 1):
        run_id = f"{prefix}-{model_id}"
        print(f"[{idx}/{len(models)}] Running model: {model_id} (run_id: {run_id})...")
        result = run_experiment(
            model_identifier=model_id,
            experiment_config=cfg,
            manifest_path=manifest,
            run_identifier=run_id,
            output_directory=output_dir,
            training_only_smoke_test=smoke_test,
            smoke_test_max_training_records=smoke_test_max_records,
        )
        run_results[model_id] = result
        history_files.append(result.history_file)
        print(f"   Completed {model_id}. History: {result.history_file.name}\n")

    # Perform comparative analysis
    print(f"========================================================================")
    print(f"Objective 1 Benchmark Comparison:")
    print(f"========================================================================")
    comparison = compare_runs(history_files)
    table = format_markdown_table(comparison)
    print(table)
    print(f"========================================================================\n")

    # Save benchmark summary file
    summary_path = output_dir / f"{prefix}-comparison.json"
    summary_path.write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    print(f"Saved benchmark summary to: {summary_path}")

    return {
        "benchmark_id": prefix,
        "models_benchmarked": list(models),
        "comparison": comparison,
        "summary_file": str(summary_path),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Objective 1 multi-model benchmark suite")
    parser.add_argument("--models", nargs="+", default=list(SUPPORTED_MODELS), choices=SUPPORTED_MODELS,
                        help="List of model architectures to benchmark (default: all 3)")
    parser.add_argument("--config", type=Path, default=Path("configs/objective1.example.toml"),
                        help="Path to experiment configuration TOML")
    parser.add_argument("--manifest", type=Path, required=True,
                        help="Path to versioned dataset manifest CSV")
    parser.add_argument("--output-directory", type=Path, required=True,
                        help="External checkpoint output directory")
    parser.add_argument("--benchmark-id", type=str, default=None,
                        help="Unique prefix identifier for this benchmark run")
    parser.add_argument("--epochs", type=int, default=None,
                        help="Override number of training epochs")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="Override batch size")
    parser.add_argument("--learning-rate", type=float, default=None,
                        help="Override initial learning rate")
    parser.add_argument("--smoke-test", action="store_true",
                        help="Run short training-only smoke test across all models")
    parser.add_argument("--smoke-test-max-records", type=int, default=8,
                        help="Maximum training records for smoke test (default: 8)")
    args = parser.parse_args(argv)

    run_benchmark(
        models=tuple(args.models),
        config_path=args.config,
        manifest_path=args.manifest,
        output_directory=args.output_directory,
        benchmark_id=args.benchmark_id,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        smoke_test=args.smoke_test,
        smoke_test_max_records=args.smoke_test_max_records,
    )
    return 0


if __name__ == "__main__":
    import sys
    raise SystemExit(main(sys.argv[1:]))
