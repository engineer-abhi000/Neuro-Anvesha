"""End-to-end runner tests using synthetic images and short CPU-only runs."""

from __future__ import annotations

import json
import hashlib
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from ml.config import DEFAULT_CONFIG_PATH, load_config
from ml.data.loader import create_dataloaders
from ml.training.run_experiment import run_experiment
from ml.training.trainer import TrainingResult, TrainingSmokeTestResult
from tests.synthetic_manifest import SyntheticManifest


class ExperimentRunnerTests(unittest.TestCase):
    def config_for_cpu_smoke(self):
        base = load_config(DEFAULT_CONFIG_PATH, environ={})
        return replace(
            base,
            experiment=replace(
                base.experiment,
                image_width=32,
                image_height=32,
                epochs=1,
                learning_rate=0.001,
                device="cpu",
                random_seed=422,
            ),
            data_loader=replace(base.data_loader, batch_size=4, num_workers=0),
            model=replace(base.model, architecture="mobilenet_v3_small", pretrained=False),
            training=replace(base.training, scheduler="none", early_stopping_patience=2),
        )

    @staticmethod
    def cleanup_run(output_directory: Path, run_id: str) -> None:
        for suffix in ("best.pt", "latest.pt", "history.json"):
            path = output_directory / f"{run_id}-{suffix}"
            if path.exists():
                path.unlink()
        for path in output_directory.glob(f".{run_id}-*.*.tmp"):
            path.unlink()

    def test_complete_experiment_runner_saves_cpu_checkpoint_and_history(self) -> None:
        with SyntheticManifest() as fixture:
            config = self.config_for_cpu_smoke()
            run_id = f"m5run-{uuid4().hex}"
            output_directory = Path(tempfile.gettempdir())
            try:
                result = run_experiment(
                    "mobilenet_v3_small",
                    config,
                    fixture.manifest_path,
                    run_id,
                    output_directory,
                )
                self.assertIsInstance(result, TrainingResult)
                self.assertEqual(result.model_identifier, "mobilenet_v3_small")
                self.assertEqual(result.device.selected, "cpu")
                self.assertEqual(result.epochs_completed, 1)
                self.assertEqual(result.best_checkpoint.parent, output_directory.resolve())
                self.assertTrue(result.best_checkpoint.is_file())
                self.assertTrue(result.latest_checkpoint.is_file())
                self.assertTrue(result.history_file.is_file())
                history = json.loads(result.history_file.read_text(encoding="utf-8"))
                self.assertEqual(history["seed"], 422)
                self.assertEqual(history["model_identifier"], "mobilenet_v3_small")
                self.assertEqual(history["run_identifier"], run_id)
                self.assertEqual(history["dataset_version"], "synthetic-v1")
                self.assertEqual(history["used_splits"], ["train", "validation"])
                self.assertGreater(history["elapsed_seconds"], 0)
                self.assertEqual(history["checkpoint_locations"]["best"], str(result.best_checkpoint))
                self.assertEqual(history["device_info"]["selected"], "cpu")
                self.assertIn("torchvision", history["software_versions"])
                self.assertEqual(len(history["history"]), 1)
            finally:
                self.cleanup_run(output_directory, run_id)

    def test_runner_resumes_from_checkpoint_without_overwriting_original_artifacts(self) -> None:
        with SyntheticManifest() as fixture:
            base_config = self.config_for_cpu_smoke()
            initial_config = replace(
                base_config,
                experiment=replace(base_config.experiment, epochs=2),
            )
            resumed_config = replace(
                initial_config,
                experiment=replace(initial_config.experiment, epochs=3),
            )
            first_run_id = f"m5resume-source-{uuid4().hex}"
            resumed_run_id = f"m5resume-next-{uuid4().hex}"
            output_directory = Path(tempfile.gettempdir())
            try:
                first = run_experiment(
                    "mobilenet_v3_small",
                    initial_config,
                    fixture.manifest_path,
                    first_run_id,
                    output_directory,
                )
                original_digest = hashlib.sha256(first.latest_checkpoint.read_bytes()).hexdigest()
                resumed = run_experiment(
                    "mobilenet_v3_small",
                    resumed_config,
                    fixture.manifest_path,
                    resumed_run_id,
                    output_directory,
                    resume_checkpoint=first.latest_checkpoint,
                )

                self.assertEqual(resumed.epochs_completed, 3)
                self.assertEqual([item.epoch for item in resumed.history], [1, 2, 3])
                self.assertNotEqual(resumed.latest_checkpoint, first.latest_checkpoint)
                self.assertTrue(first.latest_checkpoint.is_file())
                self.assertEqual(
                    hashlib.sha256(first.latest_checkpoint.read_bytes()).hexdigest(),
                    original_digest,
                )
                history = json.loads(resumed.history_file.read_text(encoding="utf-8"))
                self.assertEqual(history["resume_source_checkpoint"], str(first.latest_checkpoint.resolve()))
                self.assertEqual(history["history"][0]["epoch"], 1)
                self.assertEqual(history["history"][1]["epoch"], 2)
                self.assertEqual(history["history"][2]["epoch"], 3)
                self.assertEqual(history["used_splits"], ["train", "validation"])
            finally:
                self.cleanup_run(output_directory, first_run_id)
                self.cleanup_run(output_directory, resumed_run_id)

    def test_training_only_smoke_mode_requests_only_train_partition(self) -> None:
        with SyntheticManifest() as fixture:
            config = self.config_for_cpu_smoke()
            run_id = f"m5smoke-{uuid4().hex}"
            output_directory = Path(tempfile.gettempdir())
            try:
                with patch(
                    "ml.training.run_experiment.create_dataloaders",
                    wraps=create_dataloaders,
                ) as loader_factory:
                    result = run_experiment(
                        "mobilenet_v3_small",
                        config,
                        fixture.manifest_path,
                        run_id,
                        output_directory,
                        training_only_smoke_test=True,
                    )
                self.assertIsInstance(result, TrainingSmokeTestResult)
                self.assertEqual(loader_factory.call_args.args[1], ("train",))
                self.assertEqual(result.run_mode, "training_only_smoke_test")
                self.assertEqual(result.epochs_completed, 1)
                self.assertEqual(result.training_records_used, 4)
                self.assertTrue(result.checkpoint.is_file())
                self.assertTrue(result.history_file.is_file())
                history = json.loads(result.history_file.read_text(encoding="utf-8"))
                self.assertTrue(history["training_split_only"])
                self.assertEqual(history["training_records_used"], 4)
                self.assertEqual(history["dataset_version"], "synthetic-v1")
                self.assertEqual(history["used_splits"], ["train"])
                self.assertGreater(history["elapsed_seconds"], 0)
                self.assertIsNone(history["checkpoint_locations"]["best"])
                self.assertFalse(history["research_performance_claims"])
                self.assertIsNone(history["validation_metrics"])
                self.assertIsNone(history["test_metrics"])
                self.assertEqual(history["configuration"]["experiment"]["epochs"], 1)
                self.assertEqual(history["history"], [{"epoch": 1, "training_loss": result.training_loss}])
                self.assertEqual(result.checkpoint.parent, output_directory.resolve())
            finally:
                self.cleanup_run(output_directory, run_id)

    def test_runner_refuses_pretrained_weights(self) -> None:
        with SyntheticManifest() as fixture:
            config = self.config_for_cpu_smoke()
            config = replace(config, model=replace(config.model, pretrained=True))
            with self.assertRaisesRegex(ValueError, "does not download pretrained weights"):
                run_experiment(
                    "mobilenet_v3_small",
                    config,
                    fixture.manifest_path,
                    f"m5reject-{uuid4().hex}",
                    Path(tempfile.gettempdir()),
                )

    def test_runner_seeds_model_initialization_before_factory(self) -> None:
        import torch

        with SyntheticManifest() as fixture:
            config = self.config_for_cpu_smoke()
            observed_seed = []

            def capture_model(config):
                observed_seed.append(torch.initial_seed())
                return __import__("ml.models.factory", fromlist=["create_configured_model"]).create_configured_model(config)

            with (
                patch("ml.training.run_experiment.create_configured_model", side_effect=capture_model),
                patch("ml.training.run_experiment.run_training_only_smoke_test", return_value=None),
            ):
                run_experiment(
                    "mobilenet_v3_small",
                    config,
                    fixture.manifest_path,
                    f"m6seed-{uuid4().hex}",
                    Path(tempfile.gettempdir()),
                    training_only_smoke_test=True,
                )
            self.assertEqual(observed_seed, [config.experiment.random_seed])


if __name__ == "__main__":
    unittest.main()
