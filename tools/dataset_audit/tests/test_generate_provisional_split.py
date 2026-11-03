import csv
import json
import tempfile
import unittest
from pathlib import Path

from tools.dataset_audit.generate_provisional_split import build_groups, generate


class ProvisionalSplitTests(unittest.TestCase):
    def fixture(self, base):
        audit, mirror = base / "audit", base / "mirror"
        audit.mkdir(); mirror.mkdir()
        rows = []
        for i, (label, split, pixel) in enumerate([
            ("glioma", "Training", "x"), ("glioma", "Testing", "x"),
            ("meningioma", "Training", "y"), ("meningioma", "Testing", "z"),
            ("pituitary_tumor", "Training", "p"), ("pituitary_tumor", "Testing", "q"),
            ("no_tumor", "Training", "n"), ("no_tumor", "Testing", "m"),
        ]):
            rows.append({"sample_id": f"id{i}", "relative_path": f"{split}/{label}/{i}.jpg", "original_label": label,
                         "canonical_label": label, "split": split, "file_sha256": f"hash{i}", "decoded_pixel_sha256": pixel,
                         "duplicate_component_id": f"old{i}"})
        with (audit / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
        with (audit / "exact-duplicate-groups.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["match_type", "sample_ids"]); w.writeheader(); w.writerow({"match_type": "decoded_pixel_sha256", "sample_ids": json.dumps(["id0", "id1"])})
        with (audit / "near-duplicate-pairs.csv").open("w", newline="", encoding="utf-8") as f:
            fields = ["sample_id_a", "sample_id_b", "path_a", "path_b", "label_a", "label_b", "split_a", "split_b", "hamming_distance"]
            w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerow({"sample_id_a": "id2", "sample_id_b": "id3", "path_a": rows[2]["relative_path"], "path_b": rows[3]["relative_path"], "label_a": "meningioma", "label_b": "meningioma", "split_a": "Training", "split_b": "Testing", "hamming_distance": 2})
        with (audit / "label-conflicts.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["match_type", "sample_ids"]); w.writeheader()
        with (mirror / "mirror-candidates.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["sample_id_a", "sample_id_b", "decoded_pixel_exact"]); w.writeheader(); w.writerow({"sample_id_a": "id2", "sample_id_b": "id3", "decoded_pixel_exact": "True"})
        return audit, mirror

    def test_confirmed_groups_conflicts_determinism_and_leakage(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp); audit, mirror = self.fixture(base)
            rows, manifest, group_for, components, conflicts, edges, validated = build_groups(audit, mirror)
            self.assertEqual(group_for["id0"], group_for["id1"])
            self.assertEqual(group_for["id2"], group_for["id3"])
            self.assertFalse(conflicts)
            self.assertEqual(validated, 0)
            out1, out2 = base / "out1", base / "out2"
            first = generate(audit, mirror, out1, seed=77)
            second = generate(audit, mirror, out2, seed=77)
            with (out1 / "proposed-manifest.csv").open(encoding="utf-8", newline="") as f: a = list(csv.DictReader(f))
            with (out2 / "proposed-manifest.csv").open(encoding="utf-8", newline="") as f: b = list(csv.DictReader(f))
            self.assertEqual([r["proposed_split"] for r in a], [r["proposed_split"] for r in b])
            self.assertEqual(first["group_checks"]["confirmed_groups_crossing_splits"], 0)

    def test_conflicting_confirmed_group_quarantined(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp); audit, mirror = self.fixture(base)
            manifest_path = audit / "manifest.csv"
            rows = list(csv.DictReader(manifest_path.open(encoding="utf-8", newline="")))
            rows[1]["canonical_label"] = "meningioma"
            with manifest_path.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
            out = base / "out"
            summary = generate(audit, mirror, out)
            self.assertEqual(summary["quarantined_conflicting_sample_count"], 2)
            result = list(csv.DictReader((out / "proposed-manifest.csv").open(encoding="utf-8", newline="")))
            self.assertEqual(result[0]["proposed_split"], "QUARANTINE_PENDING_REVIEW")


if __name__ == "__main__":
    unittest.main()
