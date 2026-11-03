"""Compare Objective 1 benchmark runs and select the best lightweight model based on validation metrics."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

def _valid_number(value: Any, *, minimum: float, maximum: float | None = None) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    number = float(value)
    return math.isfinite(number) and number >= minimum and (maximum is None or number <= maximum)


def load_run_history(history_path: Path) -> dict[str, Any]:
    """Load and validate an experiment history JSON file."""
    path = Path(history_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"History file not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if "model_identifier" not in data or "history" not in data:
        raise ValueError(f"File {path.name} is not a valid experiment history JSON file")
    data["_source_path"] = str(path)
    return data


def extract_benchmark_summary(
    history_data: dict[str, Any], *, include_synthetic: bool = False
) -> dict[str, Any]:
    """Extract comparative validation metrics from a single run history."""
    model_id = history_data["model_identifier"]
    epochs = history_data.get("history", [])
    best_epoch = history_data.get("best_epoch")
    best_metric_name = history_data.get("best_metric_name", "f1_macro")
    best_metric_value = history_data.get("best_metric_value")

    def non_evaluative(reason: str) -> dict[str, Any]:
        return {
            "model_identifier": model_id,
            "architecture": model_id,
            "is_evaluative": False,
            "evaluation_status": reason,
            "total_parameters": None,
            "trainable_parameters": None,
            "epochs_completed": len(epochs) if isinstance(epochs, list) else 0,
            "best_epoch": None,
            "validation_f1_macro": None,
            "validation_accuracy": None,
            "validation_precision_macro": None,
            "validation_recall_macro": None,
            "validation_loss": None,
            "per_class_f1": {},
            "source_file": history_data.get("_source_path", ""),
        }

    if history_data.get("research_performance_claims") is False and not include_synthetic:
        return non_evaluative("synthetic_run_excluded_from_research_ranking")

    # Training-only smoke histories deliberately omit a selected epoch and
    # validation metrics. They must never be ranked as evaluation runs.
    if not isinstance(epochs, list) or not epochs or best_epoch is None:
        return non_evaluative("validation_metrics_not_available")
    if not isinstance(best_epoch, int) or best_epoch <= 0:
        return non_evaluative("invalid_best_epoch")

    # Find the best epoch record
    best_record = next(
        (ep for ep in epochs if isinstance(ep, dict) and ep.get("epoch") == best_epoch),
        None,
    )
    if best_record is None:
        return non_evaluative("best_epoch_missing_from_history")
    val_metrics = best_record.get("validation_metrics") or {}
    val_loss = best_record.get("validation_loss")

    required_metrics = ("f1_macro", "accuracy", "precision_macro", "recall_macro")
    if not isinstance(val_metrics, dict) or any(
        not _valid_number(val_metrics.get(name), minimum=0.0, maximum=1.0)
        for name in required_metrics
    ):
        return non_evaluative("missing_or_invalid_validation_metrics")
    if not _valid_number(val_loss, minimum=0.0):
        return non_evaluative("missing_or_invalid_validation_loss")
    metric_maximum = None if best_metric_name == "validation_loss" else 1.0
    metric_minimum = 0.0
    if best_metric_name not in {"accuracy", "precision_macro", "recall_macro", "f1_macro", "validation_loss"} or not _valid_number(
        best_metric_value,
        minimum=metric_minimum,
        maximum=metric_maximum,
    ):
        return non_evaluative("missing_or_invalid_selected_metric")

    # Prefer metadata captured from the actual trained model. Older histories
    # remain comparable but cannot report parameter counts.
    model_metadata = history_data.get("model_metadata")
    total_params = None
    trainable_params = None
    if isinstance(model_metadata, dict):
        total = model_metadata.get("total_parameters")
        trainable = model_metadata.get("trainable_parameters")
        if isinstance(total, int) and not isinstance(total, bool) and total > 0:
            total_params = total
        if (
            isinstance(trainable, int)
            and not isinstance(trainable, bool)
            and 0 <= trainable <= (total_params if total_params is not None else trainable)
        ):
            trainable_params = trainable

    per_class_f1 = {}
    if "per_class" in val_metrics and isinstance(val_metrics["per_class"], dict):
        for cls_name, cls_scores in val_metrics["per_class"].items():
            if isinstance(cls_scores, dict) and "f1" in cls_scores:
                per_class_f1[cls_name] = cls_scores["f1"]

    return {
        "model_identifier": model_id,
        "architecture": model_id,
        "is_evaluative": True,
        "evaluation_status": "valid_validation_metrics",
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "epochs_completed": len(epochs),
        "best_epoch": best_epoch,
        "best_metric_name": best_metric_name,
        "validation_f1_macro": val_metrics.get("f1_macro"),
        "validation_accuracy": val_metrics.get("accuracy"),
        "validation_precision_macro": val_metrics.get("precision_macro"),
        "validation_recall_macro": val_metrics.get("recall_macro"),
        "validation_loss": val_loss,
        "per_class_f1": per_class_f1,
        "source_file": history_data.get("_source_path", ""),
    }


def compare_runs(
    history_paths: list[Path], *, include_synthetic: bool = False
) -> dict[str, Any]:
    """Compare multiple runs and rank them by validation macro F1."""
    summaries = []
    for p in history_paths:
        data = load_run_history(p)
        summaries.append(extract_benchmark_summary(data, include_synthetic=include_synthetic))

    evaluative_runs = [s for s in summaries if s["is_evaluative"]]

    # Rank evaluative runs: highest validation_f1_macro, then lowest validation_loss
    def _rank_key(item: dict[str, Any]):
        f1 = item.get("validation_f1_macro")
        f1 = float(f1) if _valid_number(f1, minimum=0.0, maximum=1.0) else 0.0
        loss = item.get("validation_loss") if item.get("validation_loss") is not None else float("inf")
        return (f1, -loss)

    ranked_runs = sorted(evaluative_runs, key=_rank_key, reverse=True)
    winner = ranked_runs[0] if ranked_runs else None

    return {
        "total_runs_evaluated": len(evaluative_runs),
        "ranked_runs": ranked_runs,
        "non_evaluative_runs": [s for s in summaries if not s["is_evaluative"]],
        "winning_model": winner["model_identifier"] if winner else None,
        "selection_metric": "validation_f1_macro",
        "selection_rationale": (
            f"Selected {winner['model_identifier']} with highest validation Macro F1 = "
            f"{winner['validation_f1_macro']:.4f} at epoch {winner['best_epoch']}."
            if winner and winner.get("validation_f1_macro") is not None
            else "No evaluative validation runs available."
        ),
    }


def format_markdown_table(comparison: dict[str, Any]) -> str:
    """Format benchmark comparison results as a GitHub Markdown table."""
    runs = comparison.get("ranked_runs", [])
    if not runs:
        return "No evaluative benchmark runs found to compare."

    headers = [
        "Rank",
        "Model",
        "Val Macro F1",
        "Val Accuracy",
        "Val Loss",
        "Best Epoch",
        "Total Params",
    ]
    rows = []
    for rank, r in enumerate(runs, 1):
        f1 = f"{r['validation_f1_macro']:.4f}" if r["validation_f1_macro"] is not None else "N/A"
        acc = f"{r['validation_accuracy']:.4f}" if r["validation_accuracy"] is not None else "N/A"
        loss = f"{r['validation_loss']:.4f}" if r["validation_loss"] is not None else "N/A"
        epoch = f"{r['best_epoch']} / {r['epochs_completed']}"
        params = f"{r['total_parameters']:,}" if r["total_parameters"] else "N/A"
        model_name = f"**{r['model_identifier']}** (Selected)" if rank == 1 else r['model_identifier']
        rows.append(f"| {rank} | {model_name} | {f1} | {acc} | {loss} | {epoch} | {params} |")

    lines = [
        f"| {' | '.join(headers)} |",
        f"| {' | '.join(['---'] * len(headers))} |",
    ] + rows
    lines.append("")
    lines.append(f"> **Objective 1 Decision:** {comparison['selection_rationale']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare Objective 1 benchmark runs and select best model")
    parser.add_argument("history_files", nargs="*", type=Path, help="Paths to individual *-history.json files")
    parser.add_argument("--history-dir", type=Path, help="Directory containing *-history.json files")
    parser.add_argument("--json", action="store_true", help="Output comparison as JSON")
    args = parser.parse_args(argv)

    files = list(args.history_files)
    if args.history_dir:
        dir_path = args.history_dir.expanduser().resolve()
        files.extend(dir_path.glob("*-history.json"))

    if not files:
        parser.error("At least one history file or --history-dir is required")

    result = compare_runs(files)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(format_markdown_table(result))
    return 0


if __name__ == "__main__":
    import sys
    raise SystemExit(main(sys.argv[1:]))
