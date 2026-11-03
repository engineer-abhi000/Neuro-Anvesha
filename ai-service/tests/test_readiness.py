"""Read-only readiness report tests using the synthetic image manifest fixture."""

from __future__ import annotations

import unittest

from ml.data.readiness import inspect_manifest_readiness
from tests.synthetic_manifest import SyntheticManifest


class ReadinessTests(unittest.TestCase):
    def test_valid_manifest_reports_counts_and_unresolved_review_caveats(self) -> None:
        with SyntheticManifest() as fixture:
            report = inspect_manifest_readiness(fixture.manifest_path)

        self.assertEqual(report["manifest_schema_version"], "1")
        self.assertEqual(report["dataset_version"], "synthetic-v1")
        self.assertEqual(report["total_records"], 12)
        self.assertEqual(report["class_distribution"], {
            "glioma": 3,
            "meningioma": 3,
            "pituitary_tumor": 3,
            "no_tumor": 3,
        })
        self.assertEqual(report["split_distribution"], {"train": 4, "validation": 4, "test": 4})
        self.assertEqual(report["manifest_status"], "ready_for_technical_use")
        self.assertEqual(report["patient_level_independence"], "not_assessed")
        self.assertEqual(report["human_duplicate_adjudication"], "not_performed")

    def test_invalid_manifest_aggregates_missing_checksum_duplicate_and_leakage_counts(self) -> None:
        with SyntheticManifest() as fixture:
            rows = [dict(row) for row in fixture.rows]
            rows[0]["image_path"] = str(fixture.root / f"missing-{fixture.token}.png")
            rows[1]["file_sha256"] = "0" * 64
            rows[2]["sample_id"] = rows[1]["sample_id"]
            rows[4]["image_path"] = rows[3]["image_path"]
            rows[4]["file_sha256"] = rows[3]["file_sha256"]
            fixture.write_rows(rows)

            report = inspect_manifest_readiness(fixture.manifest_path)

        self.assertEqual(report["technical_validation"], "failed")
        self.assertEqual(report["manifest_status"], "not_ready")
        self.assertEqual(report["missing_images"], 1)
        self.assertEqual(report["checksum_failures"], 1)
        self.assertEqual(report["duplicate_sample_ids"], 1)
        self.assertGreaterEqual(report["cross_split_leakage_records"], 2)


if __name__ == "__main__":
    unittest.main()
