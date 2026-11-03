"""Synthetic-only tests for optimization, validation, checkpoints, and reproducibility."""

from __future__ import annotations

import gc
import json
from dataclasses import replace
from pathlib import Path
import tempfile
from uuid import uuid4

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import unittest

from ml.config import DEFAULT_CONFIG_PATH, load_config
from ml.evaluation.metrics import classification_metrics
from ml.training.checkpoint import CheckpointManager, restore_checkpoint
from ml.training.early_stopping import EarlyStopping
from ml.training.optim import create_optimizer, create_scheduler
from ml.training.trainer import fit, seed_everything


class TinyClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.classifier = nn.Linear(3 * 8 * 8, 4)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.classifier(inputs.flatten(1))


class ModeTrackingClassifier(TinyClassifier):
    def __init__(self) -> None:
        super().__init__()
        self.forward_modes: list[tuple[bool, bool]] = []

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        self.forward_modes.append((self.training, torch.is_grad_enabled()))
        return super().forward(inputs)


def synthetic_loader(*, shuffle: bool = False) -> DataLoader:
    generator = torch.Generator().manual_seed(913)
    images = torch.randn(16, 3, 8, 8, generator=generator)
    labels = torch.arange(16, dtype=torch.int64) % 4
    dataset = TensorDataset(images, labels)
    return DataLoader(dataset, batch_size=4, shuffle=shuffle)


class TrainingEngineTests(unittest.TestCase):
    def config_for(self, **training_changes):
        base = load_config(DEFAULT_CONFIG_PATH, environ={})
        experiment = replace(
            base.experiment,
            device="cpu",
            epochs=1,
            learning_rate=0.01,
            random_seed=913,
        )
        training = replace(base.training, **training_changes)
        return replace(base, experiment=experiment, training=training)

    def checkpoint_manager(self) -> CheckpointManager:
        return CheckpointManager(Path(tempfile.gettempdir()), f"m4test-{uuid4().hex}")

    @staticmethod
    def cleanup_manager(manager: CheckpointManager) -> None:
        for destination in (manager.best_path, manager.latest_path, manager.history_path):
            if destination.exists():
                destination.unlink()
            for temporary in destination.parent.glob(f".{destination.name}.*.tmp"):
                temporary.unlink()

    def test_one_epoch_validation_and_checkpoint_restore_on_cpu(self) -> None:
        config = self.config_for(scheduler="none", early_stopping_patience=3)
        manager = self.checkpoint_manager()
        try:
            model = TinyClassifier()
            result = fit(
                model,
                synthetic_loader(shuffle=True),
                synthetic_loader(),
                config,
                model_identifier="resnet18",
                checkpoint_manager=manager,
            )
            self.assertEqual(result.epochs_completed, 1)
            self.assertEqual(result.device.selected, "cpu")
            self.assertFalse(result.stopped_early)
            self.assertTrue(result.best_checkpoint.is_file())
            self.assertTrue(result.latest_checkpoint.is_file())
            self.assertTrue(result.history_file.is_file())
            history_document = json.loads(result.history_file.read_text(encoding="utf-8"))
            self.assertEqual(history_document["run_identifier"], manager.run_id)
            self.assertEqual(history_document["used_splits"], ["train", "validation"])
            self.assertGreater(history_document["elapsed_seconds"], 0)
            self.assertEqual(
                history_document["model_metadata"]["total_parameters"],
                sum(parameter.numel() for parameter in model.parameters()),
            )
            self.assertEqual(result.history[0].epoch, 1)
            self.assertGreater(result.history[0].training_loss, 0)
            self.assertGreater(result.history[0].validation_loss, 0)
            self.assertEqual(result.history[0].learning_rate, config.experiment.learning_rate)
            self.assertIn("confusion_matrix", result.history[0].validation_metrics)
            self.assertEqual(len(result.history[0].validation_metrics["confusion_matrix"]), 4)

            restored = TinyClassifier()
            optimizer = create_optimizer(restored, config)
            payload = restore_checkpoint(
                result.best_checkpoint,
                restored,
                optimizer=optimizer,
                map_location="cpu",
            )
            self.assertEqual(payload["model_identifier"], "resnet18")
            self.assertEqual(payload["epoch"], 1)
            self.assertEqual(payload["seed"], 913)
            self.assertEqual(payload["used_splits"], ["train", "validation"])
            self.assertGreater(payload["elapsed_seconds"], 0)
            self.assertEqual(payload["metric_name"], "f1_macro")
            self.assertGreater(len(optimizer.state), 0)
            for trained_tensor, restored_tensor in zip(model.parameters(), restored.parameters()):
                self.assertTrue(torch.equal(trained_tensor, restored_tensor))
            gc.collect()
        finally:
            self.cleanup_manager(manager)

    def test_validation_runs_in_eval_mode_without_gradients(self) -> None:
        model = ModeTrackingClassifier()
        config = self.config_for(scheduler="none", early_stopping_patience=1)
        manager = self.checkpoint_manager()
        try:
            fit(
                model,
                synthetic_loader(shuffle=False),
                synthetic_loader(shuffle=False),
                config,
                model_identifier="resnet18",
                checkpoint_manager=manager,
            )
            train_calls = [grad_enabled for training, grad_enabled in model.forward_modes if training]
            validation_calls = [grad_enabled for training, grad_enabled in model.forward_modes if not training]
            self.assertTrue(train_calls)
            self.assertTrue(all(train_calls))
            self.assertTrue(validation_calls)
            self.assertFalse(any(validation_calls))
        finally:
            self.cleanup_manager(manager)

    def test_metrics_match_known_four_class_labels(self) -> None:
        metrics = classification_metrics(
            [0, 1, 2, 3, 0, 1],
            [0, 1, 2, 2, 1, 1],
            class_names=("glioma", "meningioma", "pituitary_tumor", "no_tumor"),
        )
        self.assertEqual(metrics["confusion_matrix"], [[1, 1, 0, 0], [0, 2, 0, 0], [0, 0, 1, 0], [0, 0, 1, 0]])
        self.assertAlmostEqual(metrics["accuracy"], 4 / 6)
        self.assertAlmostEqual(metrics["precision_macro"], (1 + 2 / 3 + 1 / 2 + 0) / 4)
        self.assertAlmostEqual(metrics["recall_macro"], (1 / 2 + 1 + 1 + 0) / 4)
        self.assertAlmostEqual(metrics["f1_macro"], (2 / 3 + 4 / 5 + 2 / 3 + 0) / 4)
        self.assertEqual(metrics["per_class"]["no_tumor"]["support"], 1)

    def test_metrics_zero_division_and_class_order_are_explicit(self) -> None:
        labels = ("glioma", "meningioma", "pituitary_tumor", "no_tumor")
        metrics = classification_metrics([0, 0], [0, 0], class_names=labels)
        self.assertEqual(metrics["class_names"], list(labels))
        self.assertEqual(metrics["confusion_matrix"], [[2, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
        self.assertEqual(metrics["per_class"]["pituitary_tumor"]["precision"], 0.0)
        self.assertEqual(metrics["per_class"]["no_tumor"]["recall"], 0.0)
        self.assertEqual(metrics["averaging_policy"], "macro: unweighted mean over all configured classes; undefined class scores are zero")

    def test_optimizer_and_scheduler_selection(self) -> None:
        model = TinyClassifier()
        adam_config = self.config_for(optimizer="adam", scheduler="step_lr")
        adam = create_optimizer(model, adam_config)
        step_scheduler = create_scheduler(adam, adam_config)
        self.assertIsInstance(adam, torch.optim.Adam)
        self.assertIsInstance(step_scheduler, torch.optim.lr_scheduler.StepLR)

        sgd_config = self.config_for(optimizer="sgd", scheduler="reduce_on_plateau")
        sgd = create_optimizer(model, sgd_config)
        plateau_scheduler = create_scheduler(sgd, sgd_config)
        self.assertIsInstance(sgd, torch.optim.SGD)
        self.assertIsInstance(plateau_scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau)

        no_scheduler = create_scheduler(sgd, self.config_for(scheduler="none"))
        self.assertIsNone(no_scheduler)

    def test_checkpoint_directory_must_be_outside_repository(self) -> None:
        repository_root = Path(__file__).resolve().parents[2]
        with self.assertRaisesRegex(ValueError, "must be outside the Git repository"):
            CheckpointManager(repository_root / "checkpoints", "unsafe-test-run")

    def test_early_stopping_uses_predeclared_direction_and_patience(self) -> None:
        stopper = EarlyStopping(patience=1, mode="max", min_delta=0.01)
        self.assertFalse(stopper.update(0.70, 1))
        self.assertFalse(stopper.update(0.705, 2))
        self.assertTrue(stopper.update(0.69, 3))
        self.assertEqual(stopper.best_epoch, 1)

        loss_stopper = EarlyStopping(patience=0, mode="min")
        self.assertFalse(loss_stopper.update(1.0, 1))
        self.assertTrue(loss_stopper.update(1.1, 2))

    def test_seed_controls_cpu_model_initialization_and_random_tensor(self) -> None:
        config = self.config_for(deterministic=True)
        self.assertEqual(config.experiment.random_seed, 913)
        seed_everything(config.experiment.random_seed, deterministic=config.training.deterministic)
        first = TinyClassifier()
        first_random = torch.rand(3)
        seed_everything(config.experiment.random_seed, deterministic=config.training.deterministic)
        second = TinyClassifier()
        second_random = torch.rand(3)
        for first_parameter, second_parameter in zip(first.parameters(), second.parameters()):
            self.assertTrue(torch.equal(first_parameter, second_parameter))
        self.assertTrue(torch.equal(first_random, second_random))


if __name__ == "__main__":
    unittest.main()
