"""Manifest-driven loader and image pipeline tests using synthetic files only."""

import hashlib
import shutil
import unittest
from pathlib import Path

from PIL import Image, ImageDraw
import torch

from ml.config import DEFAULT_CONFIG_PATH, MANIFEST_ENV, load_config
from ml.data.dataset import BrainTumorDataset
from ml.data.loader import create_dataloader, create_dataset
from ml.data.manifest import (
    CANONICAL_LABELS,
    ManifestValidationError,
    load_manifest,
)
from ml.preprocessing.transforms import ImageTransformConfig, build_transforms
from tests.synthetic_manifest import SyntheticManifest


class DatasetPipelineTests(unittest.TestCase):
    def config_for(self, manifest_path: str):
        return load_config(DEFAULT_CONFIG_PATH, environ={MANIFEST_ENV: manifest_path})

    def test_valid_four_class_manifest_and_dataloader_output(self) -> None:
        with SyntheticManifest() as fixture:
            records = load_manifest(fixture.manifest_path)
            self.assertEqual(len(records), 12)
            self.assertEqual({record.canonical_label for record in records}, set(CANONICAL_LABELS))
            self.assertEqual({record.split for record in records}, {"train", "validation", "test"})

            config = self.config_for(str(fixture.manifest_path))
            loader = create_dataloader(config, "train")
            images, labels = next(iter(loader))

            self.assertEqual(tuple(images.shape), (4, 3, 224, 224))
            self.assertEqual(images.dtype, torch.float32)
            self.assertEqual(labels.dtype, torch.int64)
            self.assertEqual(images.device.type, "cpu")
            self.assertEqual(set(labels.tolist()), {0, 1, 2, 3})

    def test_relative_image_path_resolves_from_manifest_directory(self) -> None:
        with SyntheticManifest() as fixture:
            rows = [dict(row) for row in fixture.rows]
            rows[0]["image_path"] = Path(rows[0]["image_path"]).name
            fixture.write_rows(rows)

            records = load_manifest(fixture.manifest_path)

            self.assertEqual(records[0].image_path, fixture.root / rows[0]["image_path"])

    def test_each_split_identifier_is_supported(self) -> None:
        with SyntheticManifest() as fixture:
            config = self.config_for(str(fixture.manifest_path))
            for split in ("train", "validation", "test"):
                with self.subTest(split=split):
                    dataset = create_dataset(config, split)
                    self.assertEqual(len(dataset), 4)

    def test_missing_image_has_actionable_error(self) -> None:
        with SyntheticManifest() as fixture:
            rows = [dict(row) for row in fixture.rows]
            rows[0]["image_path"] = str(fixture.root / f".missing-{fixture.token}.png")
            fixture.write_rows(rows)

            with self.assertRaisesRegex(ManifestValidationError, "image is missing.*restore the external file"):
                load_manifest(fixture.manifest_path)

    def test_incorrect_checksum_is_rejected(self) -> None:
        with SyntheticManifest() as fixture:
            rows = [dict(row) for row in fixture.rows]
            rows[0]["file_sha256"] = "0" * 64
            fixture.write_rows(rows)

            with self.assertRaisesRegex(ManifestValidationError, "SHA-256 mismatch"):
                load_manifest(fixture.manifest_path)

    def test_corrupt_image_is_not_skipped(self) -> None:
        with SyntheticManifest() as fixture:
            rows = [dict(row) for row in fixture.rows]
            image_path = Path(rows[0]["image_path"])
            image_path.write_bytes(b"not a decodable image")
            rows[0]["file_sha256"] = hashlib.sha256(image_path.read_bytes()).hexdigest()
            fixture.write_rows(rows)

            with self.assertRaisesRegex(ManifestValidationError, "image cannot be decoded"):
                load_manifest(fixture.manifest_path)

    def test_invalid_label_is_rejected(self) -> None:
        with SyntheticManifest() as fixture:
            rows = [dict(row) for row in fixture.rows]
            rows[0]["canonical_label"] = "unknown_tumor"
            fixture.write_rows(rows)

            with self.assertRaisesRegex(ManifestValidationError, "invalid canonical_label"):
                load_manifest(fixture.manifest_path)

    def test_duplicate_sample_id_is_rejected(self) -> None:
        with SyntheticManifest() as fixture:
            rows = [dict(row) for row in fixture.rows]
            rows[1]["sample_id"] = rows[0]["sample_id"]
            fixture.write_rows(rows)

            with self.assertRaisesRegex(ManifestValidationError, "duplicate sample_id"):
                load_manifest(fixture.manifest_path)

    def test_cross_split_duplicate_path_and_hash_are_rejected(self) -> None:
        with SyntheticManifest() as fixture:
            rows = [dict(row) for row in fixture.rows]
            train_row = rows[0]
            validation_row = rows[4]
            validation_row["image_path"] = train_row["image_path"]
            validation_row["file_sha256"] = train_row["file_sha256"]
            fixture.write_rows(rows)

            with self.assertRaisesRegex(ManifestValidationError, "Split leakage: the same image_path"):
                load_manifest(fixture.manifest_path)

    def test_cross_split_exact_content_is_rejected_even_at_different_paths(self) -> None:
        with SyntheticManifest() as fixture:
            rows = [dict(row) for row in fixture.rows]
            train_row = rows[0]
            test_row = rows[8]
            train_path = Path(train_row["image_path"])
            test_path = Path(test_row["image_path"])
            shutil.copyfile(train_path, test_path)
            test_row["file_sha256"] = hashlib.sha256(test_path.read_bytes()).hexdigest()
            fixture.write_rows(rows)

            with self.assertRaisesRegex(ManifestValidationError, "identical SHA-256 content"):
                load_manifest(fixture.manifest_path)

    def test_validation_and_test_preprocessing_is_deterministic(self) -> None:
        with SyntheticManifest() as fixture:
            config = self.config_for(str(fixture.manifest_path))
            for split in ("validation", "test"):
                dataset = create_dataset(config, split)
                first, label_first = dataset[0]
                second, label_second = dataset[0]
                self.assertTrue(torch.equal(first, second))
                self.assertEqual(label_first, label_second)

    def test_training_transform_is_separate_and_flip_is_configurable(self) -> None:
        image = Image.new("RGB", (13, 9), (0, 0, 0))
        ImageDraw.Draw(image).rectangle((9, 1, 11, 3), fill=(255, 255, 255))
        transform_config = ImageTransformConfig(
            width=13,
            height=9,
            mean=(0.5, 0.5, 0.5),
            std=(0.5, 0.5, 0.5),
        )
        training, evaluation = build_transforms(
            transform_config,
            horizontal_flip_probability=1.0,
        )

        training_tensor = training(image)
        evaluation_tensor = evaluation(image)

        self.assertIsNot(training, evaluation)
        self.assertTrue(torch.equal(training_tensor, evaluation_tensor.flip(-1)))
        self.assertFalse(torch.equal(training_tensor, evaluation_tensor))


if __name__ == "__main__":
    unittest.main()
