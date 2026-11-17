import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools.dataset_audit.generate_provisional_split import SplitError, build_groups, generate


class ProvisionalSplitTests(unittest.TestCase):
    def fixture(self, base):
        audit, mirror, review = base / "audit", base / "mirror", base / "review"
        audit.mkdir(); mirror.mkdir(); review.mkdir()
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
        self.write(audit / "manifest.csv", rows)
        self.write(audit / "exact-duplicate-groups.csv", [{"match_type": "decoded_pixel_sha256", "sample_ids": json.dumps(["id0", "id1"])}])
        with (audit / "manifest.csv").open(encoding="utf-8", newline="") as f:
            manifest_rows = list(csv.DictReader(f))
        manifest_rows[7]["file_sha256"] = manifest_rows[6]["file_sha256"]
        self.write(audit / "manifest.csv", manifest_rows)
        self.write(audit / "exact-duplicate-groups.csv", [
            {"match_type": "decoded_pixel_sha256", "sample_ids": json.dumps(["id0", "id1"])},
            {"match_type": "raw_file_sha256", "sample_ids": json.dumps(["id6", "id7"])},
        ])
        near = []
        for a, b in (("id2", "id4"), ("id2", "id5"), ("id4", "id5"), ("id6", "id7")):
            ra, rb = rows[int(a[2:])], rows[int(b[2:])]
            near.append({"sample_id_a": a, "sample_id_b": b, "path_a": ra["relative_path"], "path_b": rb["relative_path"],
                         "label_a": ra["canonical_label"], "label_b": rb["canonical_label"], "split_a": ra["split"], "split_b": rb["split"], "hamming_distance": "1"})
        self.write(audit / "near-duplicate-pairs.csv", near)
        self.write(audit / "label-conflicts.csv", [{"match_type": "decoded_pixel_sha256", "sample_ids": "[]"}])
        self.write(mirror / "mirror-candidates.csv", [{"sample_id_a": "id2", "sample_id_b": "id3", "decoded_pixel_exact": "True"}])
        queue = []
        for pair in (("id2", "id4"), ("id2", "id5"), ("id4", "id5"), ("id6", "id7"), ("id4", "id6")):
            a, b = sorted(pair); ra, rb = rows[int(a[2:])], rows[int(b[2:])]
            queue.append({"sample_id_a": a, "sample_id_b": b, "path_a": ra["relative_path"], "path_b": rb["relative_path"],
                          "sha256_a": ra["file_sha256"], "sha256_b": rb["file_sha256"]})
        self.write(review / "review-priority.csv", queue)
        (review / "decisions.jsonl").write_text("", encoding="utf-8")
        return audit, mirror, review, rows

    @staticmethod
    def write(path, rows):
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)

    @staticmethod
    def record(review, a="id2", b="id4", category="confirmed_identical", **changes):
        record = {"event_id": "event-1", "reviewed_at_utc": "2026-11-02T10:00:00Z", "reviewer": "Reviewer",
                  "sample_id_a": a, "sample_id_b": b, "decision_category": category, "reason": "Visual comparison supports this decision."}
        record.update(changes)
        (review / "decisions.jsonl").write_text(json.dumps(record) + "\n", encoding="utf-8")
        return record

    @staticmethod
    def queue_digest(review):
        return hashlib.sha256((review / "review-priority.csv").read_bytes()).hexdigest()

    def test_existing_exact_groups_conflicts_determinism_and_leakage(self):
        with tempfile.TemporaryDirectory() as temp:
            audit, mirror, review, _ = self.fixture(Path(temp))
            rows, manifest, group_for, components, conflicts, edges, decision_info = build_groups(audit, mirror)
            self.assertEqual(group_for["id0"], group_for["id1"])
            self.assertEqual(group_for["id2"], group_for["id3"])
            self.assertNotEqual(group_for["id2"], group_for["id4"], "an approximate candidate must not become a confirmed group")
            self.assertEqual(group_for["id6"], group_for["id7"])
            self.assertFalse(conflicts)
            self.assertEqual(decision_info["validated_count"], 0)
            out1, out2 = Path(temp) / "out1", Path(temp) / "out2"
            first = generate(audit, mirror, out1, seed=77)
            second = generate(audit, mirror, out2, seed=77)
            with (out1 / "proposed-manifest.csv").open(encoding="utf-8", newline="") as f: a = list(csv.DictReader(f))
            with (out2 / "proposed-manifest.csv").open(encoding="utf-8", newline="") as f: b = list(csv.DictReader(f))
            self.assertEqual([r["proposed_split"] for r in a], [r["proposed_split"] for r in b])
            self.assertEqual(first["group_checks"]["confirmed_groups_crossing_splits"], 0)
            self.assertEqual(first["split_assignment_sha256"], second["split_assignment_sha256"])
            split_by_id = {r["sample_id"]: r["proposed_split"] for r in a}
            self.assertEqual(split_by_id["id6"], split_by_id["id7"], "raw-identical samples must stay in one split")

    def test_valid_decision_categories_and_review_tool_schema(self):
        for category in ("confirmed_identical", "confirmed_transformed_copy", "visually_similar_distinct", "uncertain_manual_review"):
            with self.subTest(category=category), tempfile.TemporaryDirectory() as temp:
                audit, mirror, review, _ = self.fixture(Path(temp))
                self.record(review, category=category)
                result = build_groups(audit, mirror, review / "decisions.jsonl")[-1]
                self.assertEqual(result["validated_count"], 1)
                self.assertEqual(result["counts"][category], 1)
                pair = ("id2", "id4")
                if category in {"confirmed_identical", "confirmed_transformed_copy"}:
                    self.assertIn(("id2", "id4", "human_confirmed"), result["confirmed_edges"])
                elif category == "visually_similar_distinct":
                    self.assertIn(pair, result["reviewed_distinct_pairs"])
                    self.assertNotIn(pair, result["uncertain_pairs"])
                else:
                    self.assertIn(pair, result["uncertain_pairs"])

    def test_optional_paths_hashes_are_checked_against_manifest(self):
        for field, value in (("relative_path_a", "wrong/path.jpg"), ("sha256_a", "wrong-hash")):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as temp:
                audit, mirror, review, _ = self.fixture(Path(temp))
                self.record(review, **{field: value})
                with self.assertRaisesRegex(SplitError, "mismatch"):
                    build_groups(audit, mirror, review / "decisions.jsonl")

    def test_missing_unknown_unqueued_and_invalid_decisions_fail(self):
        cases = [
            ({"sample_id_a": None}, "missing required field.*sample_id_a"),
            ({"sample_id_a": "absent"}, "absent from audit manifest"),
            ({"sample_id_a": "id2", "sample_id_b": "id7"}, "not present in the review-priority queue"),
            ({"reason": "   "}, "reason.*non-empty"),
            ({"decision_category": "confirmed_distinct"}, "unsupported decision_category"),
            ({"decision_category": ["confirmed_identical"]}, "decision_category.*non-empty string"),
        ]
        for changes, error in cases:
            with self.subTest(changes=changes), tempfile.TemporaryDirectory() as temp:
                audit, mirror, review, _ = self.fixture(Path(temp))
                record = self.record(review)
                if "sample_id_a" in changes and changes["sample_id_a"] is None:
                    record.pop("sample_id_a")
                else:
                    record.update(changes)
                (review / "decisions.jsonl").write_text(json.dumps(record) + "\n", encoding="utf-8")
                with self.assertRaisesRegex(SplitError, error):
                    build_groups(audit, mirror, review / "decisions.jsonl")

    def test_pair_ordering_is_normalized(self):
        with tempfile.TemporaryDirectory() as temp:
            audit, mirror, review, _ = self.fixture(Path(temp))
            self.record(review, a="id4", b="id2", category="confirmed_transformed_copy")
            info = build_groups(audit, mirror, review / "decisions.jsonl")[-1]
            self.assertIn(("id2", "id4", "human_confirmed"), info["confirmed_edges"])

    def test_transitive_grouping_across_raw_decoded_transformed_and_human_edges(self):
        with tempfile.TemporaryDirectory() as temp:
            audit, mirror, review, rows = self.fixture(Path(temp))
            # id0-id1 are decoded-identical; id1-id2 raw-identical; id2-id3 are exact transformed.
            rows[2]["file_sha256"] = rows[1]["file_sha256"]
            self.write(audit / "manifest.csv", rows)
            self.write(audit / "exact-duplicate-groups.csv", [
                {"match_type": "decoded_pixel_sha256", "sample_ids": json.dumps(["id0", "id1"])},
                {"match_type": "raw_file_sha256", "sample_ids": json.dumps(["id1", "id2"])},
            ])
            self.record(review, a="id3", b="id4", category="confirmed_transformed_copy")
            queue_rows = []
            with (review / "review-priority.csv").open(encoding="utf-8", newline="") as stream:
                queue_rows = list(csv.DictReader(stream))
            queue_rows.append({"sample_id_a": "id3", "sample_id_b": "id4", "path_a": rows[3]["relative_path"],
                               "path_b": rows[4]["relative_path"], "sha256_a": rows[3]["file_sha256"],
                               "sha256_b": rows[4]["file_sha256"]})
            self.write(review / "review-priority.csv", queue_rows)
            # Add an exact transformed edge and human edge to complete a mixed-type chain.
            self.write(mirror / "mirror-candidates.csv", [
                {"sample_id_a": "id2", "sample_id_b": "id3", "decoded_pixel_exact": "True"},
            ])
            _, _, groups, _, _, edges, _ = build_groups(audit, mirror, review / "decisions.jsonl")
            self.assertEqual(len({groups[f"id{i}"] for i in range(5)}), 1)
            self.assertIn(("id1", "id2", "raw_sha256"), edges)

    def test_unresolved_candidates_are_test_ineligible_and_propagate_to_exact_group(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp); audit, mirror, review, _ = self.fixture(base)
            summary = generate(audit, mirror, base / "out", seed=20261111)
            with (base / "out" / "proposed-manifest.csv").open(encoding="utf-8", newline="") as f:
                rows = {r["sample_id"]: r for r in csv.DictReader(f)}
            self.assertEqual(rows["id2"]["proposed_split"], rows["id3"]["proposed_split"])
            self.assertNotEqual(rows["id2"]["proposed_split"], "test")
            self.assertNotEqual(rows["id3"]["proposed_split"], "test")
            self.assertEqual(rows["id2"]["source_partition"], "Training")
            self.assertEqual(set(summary["test_class_representation_infeasible"]),
                             {"glioma", "meningioma", "pituitary_tumor", "no_tumor"})
            self.assertTrue((base / "out" / "residual-approximate-risk.csv").is_file())

    def test_expected_review_queue_digest_is_enforced_and_recorded(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp); audit, mirror, review, _ = self.fixture(base)
            queue_hash = hashlib.sha256((review / "review-priority.csv").read_bytes()).hexdigest()
            self.record(review, category="visually_similar_distinct")
            with self.assertRaisesRegex(SplitError, "expected-review-queue-sha256"):
                generate(audit, mirror, base / "missing-digest", review / "decisions.jsonl",
                         review_queue=review / "review-priority.csv")
            with self.assertRaisesRegex(SplitError, "does not match approved provenance"):
                generate(audit, mirror, base / "bad", review / "decisions.jsonl", review_queue=review / "review-priority.csv",
                         expected_review_queue_sha256="0" * 64)
            result = generate(audit, mirror, base / "good", review / "decisions.jsonl", review_queue=review / "review-priority.csv",
                              expected_review_queue_sha256=queue_hash)
            self.assertEqual(result["review_queue_sha256"], queue_hash)

    def test_focused_quarantine_endpoint_mismatch_fails(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp); audit, mirror, review, _ = self.fixture(base)
            package = base / "focused"; package.mkdir()
            self.write(package / "cross-label-review.csv", [{"sample_id_a": "id0", "sample_id_b": "id1"}])
            (package / "review-summary.json").write_text(json.dumps({"pair_count": 1}), encoding="utf-8")
            (package / "checksums.sha256").write_text("", encoding="utf-8")
            quarantine = base / "quarantine.csv"
            self.write(quarantine, [{"sample_id": "id2", "quarantine_reason": "pending", "source_pair_ids": "PAIR-1"}])
            with self.assertRaisesRegex(SplitError, "do not exactly match"):
                generate(audit, mirror, base / "out", quarantine_file=quarantine, review_evidence_dir=package)

    def test_existing_output_directory_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp); audit, mirror, _, _ = self.fixture(base)
            output = base / "existing"; output.mkdir()
            marker = output / "keep.txt"; marker.write_text("preserve", encoding="utf-8")
            with self.assertRaisesRegex(SplitError, "new, non-existing directory"):
                generate(audit, mirror, output)
            self.assertEqual(marker.read_text(encoding="utf-8"), "preserve")

    def test_duplicate_jsonl_record_and_conflicting_definitive_decisions_fail(self):
        with tempfile.TemporaryDirectory() as temp:
            audit, mirror, review, _ = self.fixture(Path(temp))
            record = self.record(review)
            path = review / "decisions.jsonl"
            path.write_text(json.dumps(record) + "\n" + json.dumps(record) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(SplitError, "duplicates event_id"):
                build_groups(audit, mirror, path)
        with tempfile.TemporaryDirectory() as temp:
            audit, mirror, review, _ = self.fixture(Path(temp))
            first = self.record(review, category="confirmed_identical")
            second = dict(first, event_id="event-2", decision_category="visually_similar_distinct")
            (review / "decisions.jsonl").write_text(json.dumps(first) + "\n" + json.dumps(second) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(SplitError, "Conflicting definitive decisions"):
                build_groups(audit, mirror, review / "decisions.jsonl")

    def test_distinct_removes_only_exact_pair_and_uncertain_stays_unresolved(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp); audit, mirror, review, _ = self.fixture(base)
            self.record(review, a="id2", b="id4", category="visually_similar_distinct")
            second = {"event_id": "event-2", "reviewed_at_utc": "2026-11-02T10:01:00Z", "reviewer": "Reviewer",
                      "sample_id_a": "id4", "sample_id_b": "id5", "decision_category": "uncertain_manual_review", "reason": "Needs another reviewer."}
            with (review / "decisions.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(second) + "\n")
            fixed = {f"id{i}": ("train" if i in (0, 2, 6) else "validation" if i in (1, 3, 4, 7) else "test") for i in range(8)}
            def fixed_assign(manifest, components, conflicting, seed, ratios=(.7, .15, .15), excluded=None, test_ineligible=None):
                excluded = excluded or set()
                test_ineligible = test_ineligible or set()
                counts = {name: __import__("collections").Counter() for name in ("train", "validation", "test")}
                assignment = {}
                for group in components.values():
                    if any(sample in excluded for sample in group):
                        continue
                    split_values = {fixed[s] for s in group}
                    if len(split_values) > 1:
                        # The fixture's exact pair is deliberately kept together.
                        split = fixed[group[0]]
                    else:
                        split = next(iter(split_values))
                    if split == "test" and any(sample in test_ineligible for sample in group):
                        split = "train"
                    for sample in group:
                        assignment[sample] = split
                        counts[split][manifest[sample]["canonical_label"]] += 1
                totals = __import__("collections").Counter(r["canonical_label"] for r in manifest.values())
                return assignment, counts, totals
            with patch("tools.dataset_audit.generate_provisional_split.assign_groups", side_effect=fixed_assign):
                summary = generate(audit, mirror, base / "out", review / "decisions.jsonl", seed=3,
                                   expected_review_queue_sha256=self.queue_digest(review))
            self.assertEqual((base / "out" / "human-review-decisions.jsonl").read_bytes(), (review / "decisions.jsonl").read_bytes())
            self.assertEqual(summary["decision_file_sha256"], hashlib.sha256((base / "out" / "human-review-decisions.jsonl").read_bytes()).hexdigest())
            with (base / "out" / "residual-approximate-risk.csv").open(encoding="utf-8", newline="") as f:
                pairs = {(r["sample_id_a"], r["sample_id_b"]) for r in csv.DictReader(f)}
            self.assertNotIn(("id2", "id4"), pairs)
            self.assertIn(("id2", "id5"), pairs)
            self.assertIn(("id4", "id5"), pairs)
            self.assertEqual(summary["reviewed_distinct_pair_count"], 1)
            self.assertEqual(summary["uncertain_pair_count"], 1)
            self.assertGreater(summary["unresolved_approximate_pair_count"], 0)
            self.assertIn(("id4", "id5"), pairs)

    def test_confirmed_group_never_crosses_partitions(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp); audit, mirror, review, _ = self.fixture(base)
            self.record(review, category="confirmed_transformed_copy")
            summary = generate(audit, mirror, base / "out", review / "decisions.jsonl", seed=77,
                               expected_review_queue_sha256=self.queue_digest(review))
            with (base / "out" / "proposed-manifest.csv").open(encoding="utf-8", newline="") as f:
                rows = {r["sample_id"]: r for r in csv.DictReader(f)}
            self.assertEqual(rows["id2"]["proposed_split"], rows["id4"]["proposed_split"])
            self.assertEqual(summary["group_checks"]["confirmed_groups_crossing_splits"], 0)

    def test_label_conflicting_confirmed_group_quarantined(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp); audit, mirror, review, _ = self.fixture(base)
            manifest_path = audit / "manifest.csv"
            with manifest_path.open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            rows[1]["canonical_label"] = "meningioma"
            self.write(manifest_path, rows)
            out = base / "out"
            summary = generate(audit, mirror, out)
            self.assertEqual(summary["quarantined_conflicting_sample_count"], 2)
            with (out / "proposed-manifest.csv").open(encoding="utf-8", newline="") as stream:
                result = list(csv.DictReader(stream))
            self.assertEqual(result[0]["proposed_split"], "QUARANTINE_PENDING_REVIEW")

    def test_explicit_quarantine_expands_to_confirmed_group_and_is_audited(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp); audit, mirror, review, _ = self.fixture(base)
            quarantine = base / "quarantine.csv"
            self.write(quarantine, [{"sample_id": "id2", "quarantine_reason": "pending_review", "source_pair_ids": "PAIR-1"}])
            out = base / "out"
            summary = generate(audit, mirror, out, review / "decisions.jsonl", seed=77,
                               review_queue=review / "review-priority.csv", quarantine_file=quarantine,
                               expected_review_queue_sha256=self.queue_digest(review))
            repeat = generate(audit, mirror, base / "repeat", review / "decisions.jsonl", seed=77,
                              review_queue=review / "review-priority.csv", quarantine_file=quarantine,
                              expected_review_queue_sha256=self.queue_digest(review))
            with (out / "proposed-manifest.csv").open(encoding="utf-8", newline="") as stream:
                result = {row["sample_id"]: row for row in csv.DictReader(stream)}
            self.assertEqual(result["id2"]["proposed_split"], "QUARANTINE_PENDING_REVIEW")
            self.assertEqual(result["id3"]["proposed_split"], "QUARANTINE_PENDING_REVIEW")
            self.assertEqual(result["id3"]["quarantine_source"], "confirmed_group_expansion")
            self.assertEqual(summary["explicit_quarantine_sample_count"], 1)
            self.assertEqual(summary["excluded_image_count"], 2)
            self.assertEqual(summary["assigned_image_count"], 6)
            self.assertEqual(summary["split_assignment_sha256"], repeat["split_assignment_sha256"])
            self.assertTrue(summary["group_checks"]["all_confirmed_groups_within_one_split"])
            self.assertEqual((out / "quarantine.csv").read_bytes(), quarantine.read_bytes())
            self.assertEqual(summary["quarantine_file_sha256"], hashlib.sha256(quarantine.read_bytes()).hexdigest())

    def test_quarantine_rejects_unknown_samples_empty_reasons_and_duplicate_ids(self):
        cases = [
            ([{"sample_id": "missing", "quarantine_reason": "pending"}], "absent from audit manifest"),
            ([{"sample_id": "id2", "quarantine_reason": "  "}], "empty quarantine_reason"),
            ([{"sample_id": "id2", "quarantine_reason": "pending"}, {"sample_id": "id2", "quarantine_reason": "pending"}], "duplicate sample_id"),
        ]
        for rows, error in cases:
            with self.subTest(error=error), tempfile.TemporaryDirectory() as temp:
                base = Path(temp); audit, mirror, _, _ = self.fixture(base)
                quarantine = base / "quarantine.csv"
                self.write(quarantine, rows)
                with self.assertRaisesRegex(SplitError, error):
                    generate(audit, mirror, base / "out", quarantine_file=quarantine)


if __name__ == "__main__":
    unittest.main()
