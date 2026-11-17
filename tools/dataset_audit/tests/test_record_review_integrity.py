import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from tools.dataset_audit.record_review_integrity import create_report


class ReviewIntegrityReportTests(unittest.TestCase):
    def test_report_hashes_inputs_and_refuses_existing_output(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            package = base / "review"
            package.mkdir()
            decisions = package / "decisions.jsonl"
            queue = package / "review-priority.csv"
            decisions.write_text('{"decision_category":"uncertain_manual_review"}\n', encoding="utf-8")
            queue.write_text("sample_id_a,sample_id_b\nid-a,id-b\n", encoding="utf-8")
            output = base / "report-v1"
            report = create_report(package, output)
            self.assertEqual(report["inputs"]["decisions.jsonl"]["sha256"], hashlib.sha256(decisions.read_bytes()).hexdigest())
            self.assertEqual(report["inputs"]["review-priority.csv"]["sha256"], hashlib.sha256(queue.read_bytes()).hexdigest())
            saved = json.loads((output / "integrity-report.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["report_schema_version"], 1)
            check_hash, check_name = (output / "checksums.sha256").read_text(encoding="utf-8").strip().split("  ", 1)
            self.assertEqual(check_name, "integrity-report.json")
            self.assertEqual(check_hash, hashlib.sha256((output / check_name).read_bytes()).hexdigest())
            with self.assertRaisesRegex(FileExistsError, "already exists"):
                create_report(package, output)


if __name__ == "__main__":
    unittest.main()
