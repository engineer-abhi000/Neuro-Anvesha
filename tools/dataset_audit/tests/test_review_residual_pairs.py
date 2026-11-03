import csv
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from tools.dataset_audit.review_residual_pairs import (
    ReviewPackageError,
    _cross_name,
    append_decision,
    create_contact_sheets,
    get_disjoint_tier,
    get_package_progress,
    list_pending_pairs,
    lookup_pair_by_index,
    resolve_decisions,
    select_candidates,
)


class ResidualReviewTests(unittest.TestCase):
    def test_partition_pair_names_follow_sampling_categories(self):
        self.assertEqual(_cross_name("test", "train"), "train_test")
        self.assertEqual(_cross_name("test", "validation"), "validation_test")
        self.assertEqual(_cross_name("validation", "train"), "train_validation")

    def fixtures(self, base):
        proposal, audit, data = base / "proposal", base / "audit", base / "data"
        proposal.mkdir(); audit.mkdir()
        rows, residual = [], []
        for i in range(8):
            split = ("train", "validation", "test", "train", "validation", "test", "train", "test")[i]
            label = ("glioma", "glioma", "meningioma", "glioma", "no_tumor", "no_tumor", "pituitary_tumor", "no_tumor")[i]
            sid = f"id{i}"
            rows.append({"sample_id": sid, "relative_path": f"{split}/{label}/{i}.png", "original_label": label,
                         "canonical_label": label, "original_split": "Training", "file_sha256": f"hash{i}",
                         "confirmed_group_id": "confirmed-group" if i in (0, 3) else f"group-{i}", "group_label_conflict": "False",
                         "proposal_status": "provisional_assignment", "proposed_split": split})
            image = data / rows[-1]["relative_path"]
            image.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (20, 18), (i * 20, 40, 70)).save(image)
        pairs = [("id0", "id2", 0), ("id1", "id2", 1), ("id0", "id2", 0), ("id4", "id7", 4)]
        for a, b, d in pairs:
            ra, rb = rows[int(a[2:])], rows[int(b[2:])]
            residual.append({"sample_id_a": a, "sample_id_b": b, "path_a": ra["relative_path"], "path_b": rb["relative_path"],
                "label_a": ra["canonical_label"], "label_b": rb["canonical_label"], "original_split_a": ra["original_split"], "original_split_b": rb["original_split"],
                "proposed_split_a": ra["proposed_split"], "proposed_split_b": rb["proposed_split"], "hamming_distance": str(d)})
        def write(path, data_rows):
            with path.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=data_rows[0].keys()); w.writeheader(); w.writerows(data_rows)
        write(proposal / "proposed-manifest.csv", rows); write(proposal / "residual-approximate-crossings.csv", residual)
        write(audit / "manifest.csv", [{**r, "split": "Training", "file_bytes": "1"} for r in rows])
        return proposal, audit, data

    def test_priorities_dedup_and_confirmed_group_flags(self):
        with tempfile.TemporaryDirectory() as temp:
            proposal, audit, _ = self.fixtures(Path(temp))
            rows, counts = select_candidates(proposal, audit, same_label_per_split_pair=1)
            keys = [(r["sample_id_a"], r["sample_id_b"]) for r in rows]
            self.assertEqual(len(keys), len(set(keys)))
            self.assertEqual(counts["test_distance_0"], 1)
            self.assertEqual(counts["test_distance_1_2"], 1)
            self.assertEqual(counts["touches_confirmed_group"], 1)
            self.assertEqual(counts["raw_input_row_count"], 4)
            self.assertEqual(counts["unique_canonical_pair_count"], 3)
            selected = next(r for r in rows if r["sample_id_a"] == "id0")
            self.assertTrue(selected["touches_confirmed_group"])
            rows_again, counts_again = select_candidates(proposal, audit, same_label_per_split_pair=1)
            self.assertEqual([(r["sample_id_a"], r["sample_id_b"], r["priority_categories"]) for r in rows],
                             [(r["sample_id_a"], r["sample_id_b"], r["priority_categories"]) for r in rows_again])
            self.assertEqual(counts, counts_again)

    def test_reversed_duplicate_preserves_multi_category_membership_once(self):
        with tempfile.TemporaryDirectory() as temp:
            proposal, audit, _ = self.fixtures(Path(temp))
            path = proposal / "residual-approximate-crossings.csv"
            with path.open(encoding="utf-8", newline="") as f:
                content = list(csv.DictReader(f))
            original = content[0]
            reversed_row = dict(original)
            for stem in ("sample_id", "path", "label", "original_split", "proposed_split"):
                reversed_row[f"{stem}_a"], reversed_row[f"{stem}_b"] = original[f"{stem}_b"], original[f"{stem}_a"]
            content.append(reversed_row)
            with path.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=content[0].keys()); writer.writeheader(); writer.writerows(content)
            rows, counts = select_candidates(proposal, audit, same_label_per_split_pair=0)
            self.assertEqual(counts["raw_input_row_count"], 5)
            self.assertEqual(counts["unique_canonical_pair_count"], 3)
            self.assertEqual(counts["test_distance_0"], 1)
            self.assertEqual(counts["test_different_label"], 2)
            self.assertEqual(counts["touches_confirmed_group"], 1)
            self.assertEqual(len({(r["sample_id_a"], r["sample_id_b"]) for r in rows}), len(rows))

    def test_duplicate_pair_conflicting_distance_fails_actionably(self):
        with tempfile.TemporaryDirectory() as temp:
            proposal, audit, _ = self.fixtures(Path(temp))
            path = proposal / "residual-approximate-crossings.csv"
            with path.open(encoding="utf-8", newline="") as f:
                content = list(csv.DictReader(f))
            content[2]["hamming_distance"] = "3"
            with path.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=content[0].keys()); writer.writeheader(); writer.writerows(content)
            with self.assertRaisesRegex(ReviewPackageError, "Conflicting metadata for duplicate canonical pair"):
                select_candidates(proposal, audit, same_label_per_split_pair=0)

    def test_contact_sheet_creation_and_required_decision_reason(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp); proposal, audit, data = self.fixtures(base)
            rows, _ = select_candidates(proposal, audit, same_label_per_split_pair=0)
            out = base / "out"
            count = create_contact_sheets(rows[:1], data, out)
            self.assertEqual(count, 1)
            self.assertTrue((out / "contact-sheets" / "sheet-0001.png").is_file())
            with (out / "review-priority.csv").open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)
            append_decision(out, rows[0]["sample_id_a"], rows[0]["sample_id_b"], "uncertain_manual_review", "Need second review", "reviewer")
            self.assertEqual(len((out / "decisions.jsonl").read_text().splitlines()), 1)
            with self.assertRaises(ReviewPackageError):
                append_decision(out, "id0", "id1", "bad_category", "reason", "reviewer")
            with self.assertRaises(ReviewPackageError):
                append_decision(out, "id0", "id1", "confirmed_identical", " ", "reviewer")

    def _setup_package(self, base: Path):
        proposal, audit, data = self.fixtures(base)
        rows, _ = select_candidates(proposal, audit, same_label_per_split_pair=1)
        out = base / "package"
        out.mkdir(parents=True, exist_ok=True)
        with (out / "review-priority.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        (out / "decisions.jsonl").touch(exist_ok=True)
        return out, rows

    def test_candidate_pair_validation_and_reversed_order(self):
        with tempfile.TemporaryDirectory() as temp:
            out, rows = self._setup_package(Path(temp))
            pair = rows[0]
            id_a, id_b = pair["sample_id_a"], pair["sample_id_b"]

            # Reversed pair order should succeed and normalize
            rec = append_decision(out, id_b, id_a, "confirmed_identical", "Matching slices", "Reviewer 1")
            self.assertEqual(rec["sample_id_a"], min(id_a, id_b))
            self.assertEqual(rec["sample_id_b"], max(id_a, id_b))
            self.assertEqual(rec["decision_category"], "confirmed_identical")

    def test_self_pair_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            out, rows = self._setup_package(Path(temp))
            with self.assertRaisesRegex(ReviewPackageError, "Self-pair rejected"):
                append_decision(out, "id0", "id0", "confirmed_identical", "Same", "Reviewer 1")

    def test_unknown_sample_id_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            out, rows = self._setup_package(Path(temp))
            with self.assertRaisesRegex(ReviewPackageError, "Unknown sample ID"):
                append_decision(out, "id0", "nonexistent_id", "confirmed_identical", "Same", "Reviewer 1")

    def test_pair_not_in_candidate_queue_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            out, rows = self._setup_package(Path(temp))
            # id0 and id4 are known IDs in fixtures, but not a candidate pair in queue
            with self.assertRaisesRegex(ReviewPackageError, "not present in the review queue"):
                append_decision(out, "id0", "id4", "confirmed_identical", "Same", "Reviewer 1")

    def test_pair_index_lookup_and_out_of_range(self):
        with tempfile.TemporaryDirectory() as temp:
            out, rows = self._setup_package(Path(temp))
            pair1 = lookup_pair_by_index(out, 1)
            self.assertEqual(pair1["sample_id_a"], rows[0]["sample_id_a"])
            self.assertEqual(pair1["sample_id_b"], rows[0]["sample_id_b"])

            with self.assertRaisesRegex(ReviewPackageError, "out of range"):
                lookup_pair_by_index(out, 0)
            with self.assertRaisesRegex(ReviewPackageError, "out of range"):
                lookup_pair_by_index(out, len(rows) + 1)

    def test_deterministic_resolution_and_repeated_reviews(self):
        with tempfile.TemporaryDirectory() as temp:
            out, rows = self._setup_package(Path(temp))
            pair = rows[0]
            id_a, id_b = pair["sample_id_a"], pair["sample_id_b"]

            # Initial review: uncertain
            append_decision(out, id_a, id_b, "uncertain_manual_review", "Uncertain slice", "Reviewer A")
            resolved, stats = resolve_decisions(out)
            canon_pair = tuple(sorted((id_a, id_b)))
            self.assertEqual(resolved[canon_pair]["status"], "uncertain_manual_review")
            self.assertEqual(stats["uncertain_cases"], 1)
            self.assertEqual(stats["secondary_adjudications"], 0)

            # Secondary adjudication resolves uncertain case
            append_decision(out, id_a, id_b, "visually_similar_distinct", "Adjudicated distinct anatomy", "Senior Reviewer")
            resolved2, stats2 = resolve_decisions(out)
            self.assertEqual(resolved2[canon_pair]["status"], "adjudicated_secondary")
            self.assertEqual(resolved2[canon_pair]["decision_category"], "visually_similar_distinct")
            self.assertEqual(resolved2[canon_pair]["final_reviewer"], "Senior Reviewer")
            self.assertEqual(stats2["uncertain_cases"], 0)
            self.assertEqual(stats2["secondary_adjudications"], 1)
            self.assertEqual(stats2["repeated_events"], 1)

            # Third conflicting review triggers disagreement flag
            append_decision(out, id_a, id_b, "confirmed_identical", "Actually identical", "Reviewer C")
            resolved3, stats3 = resolve_decisions(out)
            self.assertEqual(resolved3[canon_pair]["status"], "conflict_disagreement")
            self.assertTrue(resolved3[canon_pair]["has_conflict"])
            self.assertEqual(stats3["unresolved_disagreements"], 1)

    def test_progress_counting_and_status(self):
        with tempfile.TemporaryDirectory() as temp:
            out, rows = self._setup_package(Path(temp))
            prog0 = get_package_progress(out)
            self.assertEqual(prog0["reviewed_pairs"], 0)
            self.assertEqual(prog0["pending_pairs"], len(rows))
            self.assertEqual(prog0["progress_percentage"], 0.0)

            pair0 = rows[0]
            append_decision(out, pair0["sample_id_a"], pair0["sample_id_b"], "confirmed_identical", "Match", "Rev1")
            prog1 = get_package_progress(out)
            self.assertEqual(prog1["reviewed_pairs"], 1)
            self.assertEqual(prog1["pending_pairs"], len(rows) - 1)
            self.assertEqual(prog1["decisions_by_category"]["confirmed_identical"], 1)

    def test_resume_support_pending_and_uncertain(self):
        with tempfile.TemporaryDirectory() as temp:
            out, rows = self._setup_package(Path(temp))
            p0 = rows[0]
            p1 = rows[1]

            # p0 is confirmed, p1 is uncertain
            append_decision(out, p0["sample_id_a"], p0["sample_id_b"], "confirmed_identical", "Match", "Rev1")
            append_decision(out, p1["sample_id_a"], p1["sample_id_b"], "uncertain_manual_review", "Need review", "Rev1")

            # Without --include-uncertain, only unreviewed pairs (excluding p0 and p1) are returned
            pending_std, total_std = list_pending_pairs(out, tier_filter="all", include_uncertain=False)
            keys_std = {(r["sample_id_a"], r["sample_id_b"]) for r in pending_std}
            self.assertNotIn((min(p0["sample_id_a"], p0["sample_id_b"]), max(p0["sample_id_a"], p0["sample_id_b"])), keys_std)
            self.assertNotIn((min(p1["sample_id_a"], p1["sample_id_b"]), max(p1["sample_id_a"], p1["sample_id_b"])), keys_std)

            # With --include-uncertain, p1 is included as pending revisit
            pending_unc, total_unc = list_pending_pairs(out, tier_filter="all", include_uncertain=True)
            keys_unc = {(min(r["sample_id_a"], r["sample_id_b"]), max(r["sample_id_a"], r["sample_id_b"])) for r in pending_unc}
            self.assertIn((min(p1["sample_id_a"], p1["sample_id_b"]), max(p1["sample_id_a"], p1["sample_id_b"])), keys_unc)

    def test_corrupt_and_orphaned_records_handling(self):
        with tempfile.TemporaryDirectory() as temp:
            out, rows = self._setup_package(Path(temp))
            decisions_file = out / "decisions.jsonl"
            # Write a valid record, a malformed JSON line, a missing field record, and an orphaned record
            lines = [
                json.dumps({"event_id": "e1", "reviewed_at_utc": "2026-11-02T10:00:00Z", "reviewer": "Rev1",
                            "sample_id_a": rows[0]["sample_id_a"], "sample_id_b": rows[0]["sample_id_b"],
                            "decision_category": "confirmed_identical", "reason": "Valid record"}),
                "NOT_VALID_JSON{{{",
                json.dumps({"event_id": "e2", "reviewed_at_utc": "2026-11-02T10:05:00Z", "reviewer": "Rev1"}),  # missing fields
                json.dumps({"event_id": "e3", "reviewed_at_utc": "2026-11-02T10:10:00Z", "reviewer": "Rev1",
                            "sample_id_a": "orphan_a", "sample_id_b": "orphan_b",
                            "decision_category": "confirmed_identical", "reason": "Orphan"}),
            ]
            decisions_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

            resolved, stats = resolve_decisions(out)
            self.assertEqual(len(resolved), 1)
            self.assertEqual(stats["raw_event_count"], 4)
            self.assertEqual(len(stats["corrupt_records"]), 2)  # bad json and missing fields
            self.assertEqual(len(stats["orphaned_events"]), 1)  # orphan_a/orphan_b


if __name__ == "__main__":
    unittest.main()
