import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

from tools.dataset_audit.automated_duplicate_triage import _global_ssim, triage


class AutomatedTriageTests(unittest.TestCase):
    def test_global_similarity_scores_are_bounded_and_identical_is_one(self):
        same = Image.new("L", (32, 24), 80)
        same.putpixel((3, 7), 220)
        other = Image.new("L", (32, 24), 80)
        other.putpixel((28, 18), 220)
        ssim, ncc = _global_ssim(same, same.copy())
        self.assertAlmostEqual(ssim, 1.0)
        self.assertAlmostEqual(ncc, 1.0)
        ssim_other, ncc_other = _global_ssim(same, other)
        self.assertGreaterEqual(ssim_other, -1.0)
        self.assertLessEqual(ssim_other, 1.0)
        self.assertGreaterEqual(ncc_other, -1.0)
        self.assertLessEqual(ncc_other, 1.0)

    def fixture(self, base):
        root, audit, proposal, review, mirror = (base / name for name in ("source", "audit", "proposal", "review", "mirror"))
        root.mkdir(); audit.mkdir(); proposal.mkdir(); review.mkdir(); mirror.mkdir()
        paths = {}
        labels = {}

        def save(sample, label, image=None, raw_from=None, corrupt=False, mirrored=False):
            relative = f"Training/{label}/{sample}.png"
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            if corrupt:
                path.write_bytes(b"not a decodable image")
            elif raw_from is not None:
                path.write_bytes(paths[raw_from].read_bytes())
            elif mirrored:
                ImageOps.mirror(image).save(path, format="PNG")
            else:
                image.save(path, format="PNG")
            paths[sample] = path
            labels[sample] = label

        exact = Image.new("RGB", (40, 32), "white")
        draw = ImageDraw.Draw(exact)
        draw.ellipse((6, 8, 26, 27), fill="black")
        draw.line((1, 30, 36, 3), fill="gray", width=2)
        save("s0", "glioma", exact)
        save("s1", "glioma", raw_from="s0")
        save("s10", "meningioma", raw_from="s0")  # deliberate class conflict

        transformed = Image.new("RGB", (37, 29), "black")
        draw = ImageDraw.Draw(transformed)
        draw.rectangle((4, 3, 16, 12), fill="white")
        draw.ellipse((21, 17, 35, 27), fill="gray")
        save("s2", "meningioma", transformed)
        save("s3", "meningioma", transformed, mirrored=True)

        distinct_a = Image.new("RGB", (40, 32), "black")
        ImageDraw.Draw(distinct_a).rectangle((2, 2, 9, 29), fill="white")
        distinct_b = Image.new("RGB", (40, 32), "black")
        ImageDraw.Draw(distinct_b).ellipse((20, 10, 37, 28), fill="white")
        save("s4", "pituitary", distinct_a)
        save("s5", "pituitary", distinct_b)

        ambiguous_a = Image.new("RGB", (40, 32), (70, 75, 80))
        ImageDraw.Draw(ambiguous_a).ellipse((13, 8, 28, 25), fill=(100, 100, 100))
        ambiguous_b = Image.new("RGB", (40, 32), (72, 77, 82))
        ImageDraw.Draw(ambiguous_b).ellipse((14, 8, 29, 25), fill=(101, 101, 101))
        save("s6", "no_tumor", ambiguous_a)
        save("s7", "no_tumor", ambiguous_b)
        save("s8", "glioma", corrupt=True)
        save("s9", "glioma", Image.new("RGB", (40, 32), "blue"))

        manifest = []
        for sample, path in paths.items():
            raw_sha = hashlib.sha256(path.read_bytes()).hexdigest()
            decoded = ""
            width = height = ""
            try:
                with Image.open(path) as image:
                    image.load()
                    rgb = ImageOps.exif_transpose(image).convert("RGB")
                    width, height = rgb.size
                    digest = hashlib.sha256(f"RGB|{width}|{height}|uint8|".encode("ascii"))
                    digest.update(rgb.tobytes())
                    decoded = digest.hexdigest()
            except Exception:
                pass
            manifest.append({"sample_id": sample, "relative_path": path.relative_to(root).as_posix(),
                             "file_sha256": raw_sha, "decoded_pixel_sha256": decoded,
                             "canonical_label": labels[sample], "original_label": labels[sample],
                             "split": "Training"})
        self.write(audit / "manifest.csv", manifest)
        self.write(audit / "exact-duplicate-groups.csv", [
            {"match_type": "raw_file_sha256", "sample_ids": json.dumps(["s0", "s1"])},
            {"match_type": "decoded_pixel_sha256", "sample_ids": json.dumps(["s0", "s1"])},
        ])
        (audit / "audit-config.json").write_text(json.dumps({"dataset_id": "fixture", "dataset_version": "test-v1"}), encoding="utf-8")

        pair_specs = [("s0", "s1"), ("s2", "s3"), ("s4", "s5"), ("s6", "s7"), ("s8", "s9"), ("s0", "s10")]
        residual = []
        for index, (a, b) in enumerate(pair_specs):
            residual.append({"sample_id_a": a, "sample_id_b": b,
                             "path_a": paths[a].relative_to(root).as_posix(), "path_b": paths[b].relative_to(root).as_posix(),
                             "label_a": labels[a], "label_b": labels[b], "original_split_a": "Training", "original_split_b": "Training",
                             "proposed_split_a": "train", "proposed_split_b": "test", "hamming_distance": str(index)})
        self.write(proposal / "residual-approximate-crossings.csv", residual)
        self.write(mirror / "mirror-candidates.csv", [{"sample_id_a": "s2", "sample_id_b": "s3",
            "path_a": paths["s2"].relative_to(root).as_posix(), "path_b": paths["s3"].relative_to(root).as_posix(), "decoded_pixel_exact": "True"}])

        queue_pair = ("s4", "s5")
        queue = [{"sample_id_a": "s4", "sample_id_b": "s5",
                  "path_a": paths["s4"].relative_to(root).as_posix(), "path_b": paths["s5"].relative_to(root).as_posix(),
                  "sha256_a": hashlib.sha256(paths["s4"].read_bytes()).hexdigest(),
                  "sha256_b": hashlib.sha256(paths["s5"].read_bytes()).hexdigest()}]
        self.write(review / "review-priority.csv", queue)
        event = {"event_id": "fixture-event", "reviewed_at_utc": "2026-11-02T10:00:00+00:00", "reviewer": "Reviewer",
                 "sample_id_a": queue_pair[0], "sample_id_b": queue_pair[1],
                 "decision_category": "visually_similar_distinct", "reason": "Different lesion and anatomy on full-resolution inspection."}
        (review / "decisions.jsonl").write_text(json.dumps(event) + "\n", encoding="utf-8")
        return root, audit, proposal, review, mirror

    @staticmethod
    def write(path, rows):
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)

    def test_known_duplicate_transform_distinct_ambiguous_conflict_and_corrupt(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            root, audit, proposal, review, mirror = self.fixture(base)
            summary = triage(root, audit, proposal, review, base / "triage", mirror)
            with (base / "triage" / "automated-triage.csv").open(encoding="utf-8", newline="") as stream:
                rows = {(row["sample_id_a"], row["sample_id_b"]): row for row in csv.DictReader(stream)}
            self.assertEqual(summary["candidate_pair_count"], 6)
            self.assertEqual(rows[("s0", "s1")]["outcome"], "HIGH_CONFIDENCE_DUPLICATE")
            self.assertTrue(rows[("s0", "s1")]["raw_sha256_equal"])
            self.assertEqual(rows[("s2", "s3")]["outcome"], "HIGH_CONFIDENCE_DUPLICATE")
            self.assertTrue(rows[("s2", "s3")]["exact_dihedral_pixel_match"])
            self.assertEqual(rows[("s4", "s5")]["outcome"], "LIKELY_DISTINCT")
            self.assertEqual(rows[("s4", "s5")]["human_reason"], "Different lesion and anatomy on full-resolution inspection.")
            self.assertEqual(rows[("s6", "s7")]["outcome"], "NEEDS_REVIEW")
            self.assertEqual(rows[("s8", "s9")]["outcome"], "NEEDS_REVIEW")
            self.assertTrue(rows[("s8", "s9")]["image_error_a"])
            self.assertEqual(rows[("s0", "s10")]["outcome"], "HIGH_CONFIDENCE_DUPLICATE")
            self.assertTrue(rows[("s0", "s10")]["label_conflict"])
            self.assertEqual(summary["cross_label_candidate_count"], 1)
            self.assertEqual(summary["confirmed_duplicate_label_conflict_count"], 1)
            self.assertFalse(summary["validation"]["precision_recall_reported"])
            with (base / "triage" / "validation-examples.csv").open(encoding="utf-8", newline="") as stream:
                validation = list(csv.DictReader(stream))
            self.assertEqual({row["example_type"] for row in validation}, {
                "known_raw_exact_copy", "known_decoded_pixel_exact_copy", "known_transformed_exact_copy",
                "human_reviewed_distinct_pair", "ambiguous_pair_retained_for_review"})
            self.assertTrue(all(row["validation_passed"] == "True" for row in validation))

    def test_output_pair_order_and_report_rows_are_deterministic(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            root, audit, proposal, review, mirror = self.fixture(base)
            triage(root, audit, proposal, review, base / "first", mirror)
            triage(root, audit, proposal, review, base / "second", mirror)
            first = (base / "first" / "automated-triage.csv").read_bytes()
            second = (base / "second" / "automated-triage.csv").read_bytes()
            self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
