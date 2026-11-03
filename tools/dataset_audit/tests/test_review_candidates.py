import csv
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from tools.dataset_audit.review_candidates import (
    ReviewError, append_decision, create_contact_sheet, load_candidates, run_review,
)


class CandidateReviewTests(unittest.TestCase):
    def make_dataset(self, root):
        rows = []
        for sample, label, split, color, component in [
            ("a" * 20, "glioma", "Training", "red", "cmp-big"),
            ("b" * 20, "meningioma", "Testing", "blue", "cmp-big"),
            ("c" * 20, "glioma", "Training", "green", "cmp-small"),
        ]:
            relative = f"{split}/{label}/{sample}.jpg"
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (32, 24), color).save(path)
            rows.append({"sample_id": sample, "relative_path": relative, "split": split, "original_label": label,
                         "canonical_label": label, "file_sha256": sample, "duplicate_component_id": component})
        return rows

    def make_report(self, report, rows):
        report.mkdir()
        with (report / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
        with (report / "near-duplicate-pairs.csv").open("w", newline="", encoding="utf-8") as f:
            fields = ["sample_id_a", "sample_id_b", "hamming_distance", "hash_bits"]
            writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader()
            writer.writerow({"sample_id_a": rows[0]["sample_id"], "sample_id_b": rows[1]["sample_id"], "hamming_distance": 2, "hash_bits": 64})
        with (report / "label-conflicts.csv").open("w", newline="", encoding="utf-8") as f:
            fields = ["match_type", "sample_ids"]
            writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader()
            writer.writerow({"match_type": "perceptual_dhash_candidate", "sample_ids": f"{rows[0]['sample_id']},{rows[1]['sample_id']}"})
        with (report / "exact-duplicate-groups.csv").open("w", newline="", encoding="utf-8") as f:
            fields = ["match_type", "sample_ids"]
            writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader()
            writer.writerow({"match_type": "decoded_pixel_sha256", "sample_ids": json.dumps([rows[0]["sample_id"], rows[1]["sample_id"]])})

    def test_priority_component_diagnostics_and_image_contact_sheet(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp); root = base / "data"; report = base / "report"
            rows = self.make_dataset(root); self.make_report(report, rows)
            items, diagnostics = load_candidates(report)
            self.assertEqual(len(items), 1)
            self.assertTrue(items[0]["label_conflict"])
            self.assertTrue(items[0]["cross_split"])
            self.assertTrue(items[0]["exact_pixel_match"])
            self.assertEqual(diagnostics["largest_component_size"], 2)
            self.assertEqual(diagnostics["selected_component_candidate_edges"], 1)
            output = base / "pair.png"
            create_contact_sheet(items[0], root, output)
            self.assertTrue(output.is_file())
            with Image.open(output) as image:
                self.assertGreater(image.width, 800)

    def test_decisions_append_with_reason_and_never_truncate(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "review"
            item = {"sample_id_a": "a", "sample_id_b": "b", "relative_path_a": "a.jpg", "relative_path_b": "b.jpg",
                    "original_label_a": "glioma", "original_label_b": "glioma", "split_a": "Training", "split_b": "Testing",
                    "sha256_a": "1", "sha256_b": "2", "hamming_distance": 0}
            append_decision(output, item, "confirmed_identical", "Same pixel content", "reviewer-1")
            append_decision(output, item, "uncertain_manual_review", "Need second reviewer", "reviewer-2")
            records = [json.loads(line) for line in (output / "decisions.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(records), 2)
            self.assertEqual(records[0]["decision"], "confirmed_identical")
            self.assertEqual(records[1]["reviewer"], "reviewer-2")
            with self.assertRaises(ReviewError):
                append_decision(output, item, "confirmed_identical", " ", "reviewer")

    def test_demo_session_writes_outside_report_and_dataset(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp); root = base / "data"; report = base / "report"; output = base / "review"
            rows = self.make_dataset(root); self.make_report(report, rows)
            result = run_review(report, root, output, limit=1)
            self.assertEqual(result["candidate_count"], 1)
            self.assertTrue(Path(result["review_page"]).is_file())
            self.assertTrue((Path(result["session_dir"]) / "contact-sheets" / "pair-0001.png").is_file())
            self.assertFalse((output / "decisions.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
