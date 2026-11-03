import csv
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from tools.dataset_audit.audit_images import AuditError, run_audit


class DatasetAuditTests(unittest.TestCase):
    def make_image(self, path: Path, color: tuple[int, int, int]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (24, 20), color).save(path, format="JPEG")

    def run_fixture(self, root: Path, output: Path):
        return run_audit(root, output, near_hamming_threshold=0)

    def test_inventory_exact_duplicates_and_cross_split(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            root, output = base / "source", base / "reports"
            image = root / "Training" / "glioma" / "same.jpg"
            self.make_image(image, (80, 90, 100))
            duplicate = root / "Testing" / "glioma" / "copy.jpg"
            duplicate.parent.mkdir(parents=True)
            duplicate.write_bytes(image.read_bytes())
            summary = self.run_fixture(root, output)
            self.assertEqual(summary["counts"]["observed_total"], 2)
            self.assertEqual(summary["exact_raw_duplicate_groups"], 1)
            self.assertEqual(summary["exact_raw_sha256_groups_cross_split"], 1)
            self.assertEqual(summary["proposed_split"]["status"], "PROVISIONAL_REVIEW_REQUIRED_NOT_FROZEN")
            with (output / "manifest.csv").open(newline="", encoding="utf-8") as handle:
                manifest = list(csv.DictReader(handle))
            self.assertEqual(len({row["proposed_split"] for row in manifest}), 1)

    def test_extension_mismatch_and_corrupt_image_are_reported(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            root, output = base / "source", base / "reports"
            mislabeled = root / "Training" / "notumor" / "png-as-jpg.jpg"
            mislabeled.parent.mkdir(parents=True)
            Image.new("RGB", (8, 8), "white").save(mislabeled, format="PNG")
            corrupt = root / "Testing" / "glioma" / "broken.jpg"
            corrupt.parent.mkdir(parents=True)
            corrupt.write_bytes(b"not an image")
            summary = self.run_fixture(root, output)
            self.assertEqual(summary["extension_format_mismatch_count"], 1)
            self.assertEqual(summary["decode_error_count"], 1)
            self.assertTrue((output / "decode-errors.csv").exists())
            self.assertTrue((output / "format-mismatches.csv").exists())

    def test_label_conflict_and_existing_output_refusal(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            root, output = base / "source", base / "reports"
            image = root / "Training" / "glioma" / "one.jpg"
            self.make_image(image, (120, 70, 20))
            conflict = root / "Testing" / "meningioma" / "two.jpg"
            conflict.parent.mkdir(parents=True)
            conflict.write_bytes(image.read_bytes())
            self.run_fixture(root, output)
            with (output / "label-conflicts.csv").open(encoding="utf-8", newline="") as handle:
                conflicts = list(csv.DictReader(handle))
            self.assertTrue(conflicts)
            with self.assertRaises(AuditError):
                self.run_fixture(root, output)


if __name__ == "__main__":
    unittest.main()
