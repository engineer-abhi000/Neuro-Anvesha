"""Regression tests for validation ranking and smoke-test histories."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from uuid import uuid4

from ml.evaluation.compare import compare_runs, extract_benchmark_summary, format_markdown_table
from ml.training.benchmark import run_benchmark


class BenchmarkComparisonTests(unittest.TestCase):
    def setUp(self):
        self.created_paths: list[Path] = []

    def tearDown(self):
        for path in self.created_paths:
            if path.exists():
                path.unlink()

    def write_history(self, name: str, data: dict) -> Path:
        path = Path(__file__).resolve().parent / f".m6-compare-{uuid4().hex}-{name}.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        self.created_paths.append(path)
        return path

    def history(self, **updates):
        data = {
            "model_identifier": "resnet18",
            "history": [
                {
                    "epoch": 1,
                    "training_loss": 1.1,
                    "validation_loss": 0.9,
                    "validation_metrics": {
                        "f1_macro": 0.75,
                        "accuracy": 0.8,
                        "precision_macro": 0.76,
                        "recall_macro": 0.75,
                        "per_class": {},
                    },
                }
            ],
            "best_epoch": 1,
            "best_metric_name": "f1_macro",
            "best_metric_value": 0.75,
        }
        data.update(updates)
        return data

    def test_training_only_smoke_histories_are_not_ranked(self):
        smoke = {
            "run_mode": "training_only_smoke_test",
            "model_identifier": "mobilenet_v3_small",
            "history": [{"epoch": 1, "training_loss": 1.2}],
            "validation_metrics": None,
            "test_metrics": None,
        }
        summary = extract_benchmark_summary(smoke)
        self.assertFalse(summary["is_evaluative"])
        self.assertEqual(summary["evaluation_status"], "validation_metrics_not_available")

        path = self.write_history("smoke", smoke)
        comparison = compare_runs([path])
        self.assertEqual(comparison["ranked_runs"], [])
        self.assertIsNone(comparison["winning_model"])
        self.assertIn("No evaluative", comparison["selection_rationale"])
        self.assertIn("No evaluative", format_markdown_table(comparison))

    def test_synthetic_validation_histories_are_excluded_by_default(self):
        synthetic = self.history(
            model_identifier="resnet18",
            research_performance_claims=False,
            run_mode="synthetic_train_validation_demo",
        )
        default_summary = extract_benchmark_summary(synthetic)
        self.assertFalse(default_summary["is_evaluative"])
        self.assertEqual(default_summary["evaluation_status"], "synthetic_run_excluded_from_research_ranking")
        history_path = self.write_history("synthetic", synthetic)
        default_comparison = compare_runs([history_path])
        self.assertEqual(default_comparison["ranked_runs"], [])
        self.assertEqual(default_comparison["total_runs_evaluated"], 0)

        explicit_summary = extract_benchmark_summary(synthetic, include_synthetic=True)
        self.assertTrue(explicit_summary["is_evaluative"])
        invalid_synthetic = extract_benchmark_summary(
            {"model_identifier": "synthetic", "research_performance_claims": False, "history": None}
        )
        self.assertFalse(invalid_synthetic["is_evaluative"])
        self.assertEqual(invalid_synthetic["epochs_completed"], 0)

    def test_missing_best_epoch_record_and_missing_metrics_are_skipped(self):
        histories = [
            self.history(best_epoch=2),
            self.history(
                history=[
                    {
                        "epoch": 1,
                        "validation_loss": 1.0,
                        "validation_metrics": {"f1_macro": float("nan")},
                    }
                ]
            ),
            self.history(best_metric_value=float("inf")),
        ]
        summaries = [extract_benchmark_summary(history) for history in histories]
        self.assertEqual(summaries[0]["evaluation_status"], "best_epoch_missing_from_history")
        self.assertEqual(summaries[1]["evaluation_status"], "missing_or_invalid_validation_metrics")
        self.assertEqual(summaries[2]["evaluation_status"], "missing_or_invalid_selected_metric")
        self.assertTrue(all(not summary["is_evaluative"] for summary in summaries))

    def test_valid_histories_rank_by_validation_macro_f1(self):
        high = self.history(
            model_identifier="efficientnet_b0",
            model_metadata={"total_parameters": 5288548, "trainable_parameters": 5288548},
        )
        low = self.history(
            model_identifier="resnet18",
            best_metric_value=0.60,
            history=[
                {
                    "epoch": 1,
                    "validation_loss": 1.2,
                    "validation_metrics": {
                        "f1_macro": 0.60,
                        "accuracy": 0.65,
                        "precision_macro": 0.61,
                        "recall_macro": 0.60,
                    },
                }
            ],
        )
        paths = [self.write_history(name, history) for name, history in (("high", high), ("low", low))]
        comparison = compare_runs(paths)
        self.assertEqual(comparison["winning_model"], "efficientnet_b0")
        self.assertEqual(comparison["ranked_runs"][0]["total_parameters"], 5288548)
        self.assertEqual(comparison["ranked_runs"][0]["trainable_parameters"], 5288548)
        self.assertEqual([run["model_identifier"] for run in comparison["ranked_runs"]], ["efficientnet_b0", "resnet18"])

    def test_benchmark_refuses_repository_output_before_creating_it(self):
        repository = Path(__file__).resolve().parents[2]
        output = repository / f".m6-unsafe-output-{uuid4().hex}"
        with self.assertRaisesRegex(ValueError, "outside the Git repository"):
            run_benchmark(
                ("resnet18",),
                repository / "configs" / "objective1.example.toml",
                repository / "missing-manifest.csv",
                output,
            )
        self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
