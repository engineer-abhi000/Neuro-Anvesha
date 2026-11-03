"""Configuration tests that never access the MRI dataset."""

from pathlib import Path
import unittest

from ml.config import DEFAULT_CONFIG_PATH, MANIFEST_ENV, load_config


class ConfigTests(unittest.TestCase):
    def test_loads_initial_objective_one_settings(self) -> None:
        config = load_config(DEFAULT_CONFIG_PATH, environ={})

        self.assertEqual(
            config.experiment.class_names,
            ("glioma", "meningioma", "pituitary_tumor", "no_tumor"),
        )
        self.assertEqual((config.experiment.image_width, config.experiment.image_height), (224, 224))
        self.assertEqual(config.experiment.random_seed, 42)
        self.assertEqual(config.experiment.device, "auto")
        self.assertIsNone(config.dataset.manifest_path)
        self.assertEqual(config.preprocessing.normalization_mean, (0.5, 0.5, 0.5))
        self.assertEqual(config.preprocessing.normalization_std, (0.5, 0.5, 0.5))
        self.assertEqual(config.preprocessing.training_horizontal_flip_probability, 0.0)
        self.assertEqual(config.data_loader.num_workers, 0)
        self.assertEqual(config.model.architecture, "resnet18")
        self.assertEqual(config.model.num_classes, 4)
        self.assertEqual(config.model.input_channels, 3)
        self.assertFalse(config.model.pretrained)
        self.assertEqual(config.training.optimizer, "adam")
        self.assertEqual(config.training.scheduler, "step_lr")
        self.assertEqual(config.training.early_stopping_metric, "f1_macro")
        self.assertEqual(config.training.early_stopping_mode, "max")
        self.assertTrue(config.training.deterministic)
        self.assertIn(".neuroanvesha", config.training.checkpoint_directory)

    def test_manifest_environment_variable_overrides_config(self) -> None:
        config = load_config(
            DEFAULT_CONFIG_PATH,
            environ={MANIFEST_ENV: "synthetic/path/manifest.csv"},
        )

        self.assertEqual(config.dataset.manifest_path, "synthetic/path/manifest.csv")

    def test_checkpoint_directory_environment_variable_overrides_config(self) -> None:
        config = load_config(
            DEFAULT_CONFIG_PATH,
            environ={"NEUROANVESHA_CHECKPOINT_DIR": "C:/synthetic-checkpoints"},
        )

        self.assertEqual(config.training.checkpoint_directory, "C:/synthetic-checkpoints")

    def test_config_path_is_repository_local(self) -> None:
        self.assertTrue(Path(DEFAULT_CONFIG_PATH).is_file())


if __name__ == "__main__":
    unittest.main()
