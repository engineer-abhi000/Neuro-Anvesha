import csv
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageDraw

from tools.dataset_audit.audit_mirror_duplicates import ImageCache, compare_pair, load_candidates, run_audit


class MirrorAuditTests(unittest.TestCase):
    def asymmetric(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        image = Image.new("RGB", (31, 23), "black")
        draw = ImageDraw.Draw(image)
        draw.rectangle((1, 2, 8, 7), fill="white")
        draw.ellipse((16, 5, 25, 14), fill="red")
        draw.line((4, 19, 29, 16), fill="blue", width=2)
        image.save(path)

    def pair_fixture(self, base, transform=None, same=False):
        root = base / "data"
        left_path = root / "Training" / "glioma" / "a.png"
        right_path = root / "Testing" / "meningioma" / "b.png"
        self.asymmetric(left_path)
        right_path.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(left_path) as original:
            image = original.copy()
        if same:
            image.save(right_path)
        elif transform is not None:
            image.transpose(transform).save(right_path)
        else:
            Image.new("RGB", image.size, "gray").save(right_path)
        left, right = Image.open(left_path), Image.open(right_path)
        import hashlib
        pair = {"sample_id_a": "a", "sample_id_b": "b", "path_a": "Training/glioma/a.png", "path_b": "Testing/meningioma/b.png",
                "label_a": "glioma", "label_b": "meningioma", "canonical_label_a": "glioma", "canonical_label_b": "meningioma",
                "split_a": "Training", "split_b": "Testing", "sha256_a": hashlib.sha256(left_path.read_bytes()).hexdigest(),
                "sha256_b": hashlib.sha256(right_path.read_bytes()).hexdigest(), "component_a": "cmp-1", "component_b": "cmp-1",
                "component_id": "cmp-1", "source_reports": "test", "source_distance": None, "cross_split": True,
                "label_conflict": True, "priority": 0}
        left.close(); right.close()
        return root, pair

    def test_exact_horizontal_vertical_and_both_axis_matches(self):
        transforms = [
            Image.Transpose.FLIP_LEFT_RIGHT, Image.Transpose.FLIP_TOP_BOTTOM, Image.Transpose.ROTATE_180,
            Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_270,
            (Image.Transpose.FLIP_LEFT_RIGHT, Image.Transpose.ROTATE_90),
            (Image.Transpose.FLIP_LEFT_RIGHT, Image.Transpose.ROTATE_270),
        ]
        for operation in transforms:
            with self.subTest(operation=operation), tempfile.TemporaryDirectory() as temp:
                root, pair = self.pair_fixture(Path(temp))
                right_path = root / pair["path_b"]
                with Image.open(root / pair["path_a"]) as image:
                    transformed = image.copy()
                for step in operation if isinstance(operation, tuple) else (operation,):
                    transformed = transformed.transpose(step)
                transformed.save(right_path)
                cache = ImageCache(root)
                try:
                    results = compare_pair(cache, pair)
                finally:
                    cache.close()
                matches = [row for row in results if row["decoded_pixel_exact"]]
                self.assertEqual(len(matches), 1)
                self.assertEqual(matches[0]["classification"], "exact_transformed_pixel_match")

    def test_identical_and_unrelated_images_are_not_mirror_duplicates(self):
        with tempfile.TemporaryDirectory() as temp:
            root, same_pair = self.pair_fixture(Path(temp), same=True)
            cache = ImageCache(root)
            try:
                self.assertFalse(any(row["decoded_pixel_exact"] for row in compare_pair(cache, same_pair)))
            finally:
                cache.close()
        with tempfile.TemporaryDirectory() as temp:
            root, unrelated = self.pair_fixture(Path(temp))
            cache = ImageCache(root)
            try:
                rows = compare_pair(cache, unrelated)
                self.assertFalse(any(row["decoded_pixel_exact"] for row in rows))
                self.assertFalse(any(row["approximate_candidate"] for row in rows))
            finally:
                cache.close()

    def test_prioritization_and_external_report_summary(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp); root, pair = self.pair_fixture(base, Image.Transpose.FLIP_LEFT_RIGHT)
            report = base / "source-report"; report.mkdir()
            manifest_rows = [
                {"sample_id": "a", "relative_path": pair["path_a"], "original_label": "glioma", "canonical_label": "glioma", "split": "Training", "file_sha256": pair["sha256_a"], "duplicate_component_id": "cmp-1"},
                {"sample_id": "b", "relative_path": pair["path_b"], "original_label": "meningioma", "canonical_label": "meningioma", "split": "Testing", "file_sha256": pair["sha256_b"], "duplicate_component_id": "cmp-1"},
            ]
            with (report / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=manifest_rows[0].keys()); writer.writeheader(); writer.writerows(manifest_rows)
            with (report / "near-duplicate-pairs.csv").open("w", newline="", encoding="utf-8") as f:
                fields = ["sample_id_a", "sample_id_b", "hamming_distance"]
                writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader(); writer.writerow({"sample_id_a": "a", "sample_id_b": "b", "hamming_distance": 1})
            with (report / "label-conflicts.csv").open("w", newline="", encoding="utf-8") as f:
                fields = ["match_type", "sample_ids"]
                writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader(); writer.writerow({"match_type": "perceptual_dhash_candidate", "sample_ids": "a,b"})
            with (report / "exact-duplicate-groups.csv").open("w", newline="", encoding="utf-8") as f:
                fields = ["match_type", "sample_ids"]; writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader()
            with (report / "audit-summary.json").open("w", encoding="utf-8") as f:
                json.dump({"duplicate_component_max_size": 2}, f)
            items, _ = load_candidates(report)
            self.assertEqual((items[0]["priority"], items[0]["cross_split"], items[0]["label_conflict"]), (0, True, True))
            output = base / "external-output"
            summary = run_audit(report, root, output)
            self.assertEqual(summary["largest_component_size_from_original_audit"], 2)
            self.assertEqual(summary["exact_transformation_counts"].get("horizontal_flip", 0), 1)
            self.assertTrue((output / "mirror-candidates.csv").is_file())


if __name__ == "__main__":
    unittest.main()
