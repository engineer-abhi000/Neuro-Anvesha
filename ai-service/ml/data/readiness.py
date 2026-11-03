"""Read-only dataset manifest readiness summary and command-line entry point."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError

from ml.config import MANIFEST_ENV
from ml.data.manifest import (
    CANONICAL_LABELS,
    MANIFEST_SCHEMA_VERSION,
    REQUIRED_COLUMNS,
    SPLITS,
    ManifestRecord,
    ManifestValidationError,
    load_manifest,
)


def _summary_from_records(records: list[ManifestRecord], manifest_path: Path) -> dict[str, Any]:
    class_distribution = Counter(record.canonical_label for record in records)
    split_distribution = Counter(record.split for record in records)
    split_class = {
        split: Counter(
            record.canonical_label for record in records if record.split == split
        )
        for split in SPLITS
    }
    absent_classes = [label for label in CANONICAL_LABELS if class_distribution[label] == 0]
    absent_splits = [split for split in SPLITS if split_distribution[split] == 0]
    complete = not absent_classes and not absent_splits
    return {
        "manifest_path": str(manifest_path),
        "manifest_schema_version": records[0].manifest_schema_version,
        "dataset_version": records[0].dataset_version,
        "total_records": len(records),
        "class_distribution": {label: class_distribution[label] for label in CANONICAL_LABELS},
        "split_distribution": {split: split_distribution[split] for split in SPLITS},
        "split_class_distribution": {
            split: {label: split_class[split][label] for label in CANONICAL_LABELS}
            for split in SPLITS
        },
        "missing_images": 0,
        "checksum_failures": 0,
        "duplicate_sample_ids": 0,
        "cross_split_leakage_records": 0,
        "undecodable_images": 0,
        "technical_validation": "passed",
        "manifest_status": "ready_for_technical_use" if complete else "technically_valid_incomplete",
        "patient_level_independence": "not_assessed",
        "human_duplicate_adjudication": "not_performed",
        "caveats": [
            "Technical manifest validation does not establish patient-level independence.",
            "Approximate duplicate candidates still require human adjudication.",
        ],
        "issues": {
            **({"missing_canonical_classes": absent_classes} if absent_classes else {}),
            **({"empty_splits": absent_splits} if absent_splits else {}),
        },
    }


def _invalid_manifest_summary(path: Path, initial_error: Exception) -> dict[str, Any]:
    """Aggregate common row-level faults after strict validation fails fast."""
    labels = Counter()
    splits = Counter()
    split_class = {split: Counter() for split in SPLITS}
    sample_ids: Counter[str] = Counter()
    path_splits: defaultdict[Path, list[tuple[str, int]]] = defaultdict(list)
    hash_splits: defaultdict[str, list[tuple[str, int]]] = defaultdict(list)
    missing_images = checksum_failures = undecodable_images = 0
    schema_versions: set[str] = set()
    dataset_versions: set[str] = set()
    total_records = 0
    issue_categories: Counter[str] = Counter()

    try:
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames is None:
                issue_categories["missing_header"] += 1
            else:
                missing_columns = [name for name in REQUIRED_COLUMNS if name not in reader.fieldnames]
                if missing_columns:
                    issue_categories["missing_required_columns"] += len(missing_columns)
                else:
                    for row_number, raw_row in enumerate(reader, start=2):
                        total_records += 1
                        row = {key: (value or "").strip() for key, value in raw_row.items() if key}
                        schema_versions.add(row.get("manifest_schema_version", ""))
                        dataset_versions.add(row.get("dataset_version", ""))
                        sample_id = row.get("sample_id", "")
                        sample_ids[sample_id] += 1
                        label = row.get("canonical_label", "")
                        split = row.get("split", "")
                        if label in CANONICAL_LABELS:
                            labels[label] += 1
                        else:
                            issue_categories["invalid_labels"] += 1
                        if split in SPLITS:
                            splits[split] += 1
                            if label in CANONICAL_LABELS:
                                split_class[split][label] += 1
                        else:
                            issue_categories["invalid_splits"] += 1
                        if row.get("manifest_schema_version") != MANIFEST_SCHEMA_VERSION:
                            issue_categories["unsupported_schema_versions"] += 1
                        if not sample_id:
                            issue_categories["empty_sample_ids"] += 1

                        image_value = row.get("image_path", "")
                        if not image_value:
                            missing_images += 1
                            continue
                        candidate = Path(image_value).expanduser()
                        image_path = (candidate if candidate.is_absolute() else path.parent / candidate).resolve()
                        if split in SPLITS:
                            path_splits[image_path].append((split, row_number))
                        if not image_path.is_file():
                            missing_images += 1
                            continue
                        digest = hashlib.sha256()
                        try:
                            with image_path.open("rb") as image_file:
                                for chunk in iter(lambda: image_file.read(1024 * 1024), b""):
                                    digest.update(chunk)
                            actual_hash = digest.hexdigest()
                        except OSError:
                            missing_images += 1
                            continue
                        expected_hash = row.get("file_sha256", "").lower()
                        if expected_hash != actual_hash:
                            checksum_failures += 1
                        try:
                            with Image.open(image_path) as image:
                                image.load()
                        except (OSError, UnidentifiedImageError, Image.DecompressionBombError):
                            undecodable_images += 1

                        if split in SPLITS:
                            hash_splits[actual_hash].append((split, row_number))
    except (OSError, csv.Error):
        issue_categories["manifest_read_error"] += 1

    duplicates = sum(count - 1 for sample_id, count in sample_ids.items() if sample_id and count > 1)
    if duplicates:
        issue_categories["duplicate_sample_ids"] += duplicates
    if len(dataset_versions - {""}) != 1 or "" in dataset_versions:
        issue_categories["dataset_version_errors"] += 1
    if total_records == 0:
        issue_categories["empty_manifest"] += 1
    if missing_images:
        issue_categories["missing_images"] += missing_images
    if checksum_failures:
        issue_categories["checksum_failures"] += checksum_failures
    if undecodable_images:
        issue_categories["undecodable_images"] += undecodable_images
    leakage_rows = {
        row_number
        for groups in (path_splits, hash_splits)
        for entries in groups.values()
        if len({split for split, _ in entries}) > 1
        for _, row_number in entries
    }
    if leakage_rows:
        issue_categories["cross_split_leakage_records"] += len(leakage_rows)
    if not issue_categories:
        # Capture semantic failures such as malformed CSV rows or a missing split.
        issue_categories[type(initial_error).__name__] += 1

    return {
        "manifest_path": str(path),
        "manifest_schema_version": sorted(version for version in schema_versions if version),
        "dataset_version": sorted(version for version in dataset_versions if version),
        "total_records": total_records,
        "class_distribution": {label: labels[label] for label in CANONICAL_LABELS},
        "split_distribution": {split: splits[split] for split in SPLITS},
        "split_class_distribution": {
            split: {label: split_class[split][label] for label in CANONICAL_LABELS}
            for split in SPLITS
        },
        "missing_images": missing_images,
        "checksum_failures": checksum_failures,
        "duplicate_sample_ids": duplicates,
        "cross_split_leakage_records": len(leakage_rows),
        "undecodable_images": undecodable_images,
        "technical_validation": "failed",
        "manifest_status": "not_ready",
        "patient_level_independence": "not_assessed",
        "human_duplicate_adjudication": "not_performed",
        "issues": dict(issue_categories),
    }


def inspect_manifest_readiness(manifest_path: str | Path) -> dict[str, Any]:
    """Run a read-only manifest/image audit without changing source files."""
    path = Path(manifest_path).expanduser().resolve(strict=False)
    try:
        records = load_manifest(path)
    except (ManifestValidationError, OSError, csv.Error) as exc:
        return _invalid_manifest_summary(path, exc)
    return _summary_from_records(records, path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Read-only NeuroAnvesha dataset readiness report")
    parser.add_argument(
        "--manifest",
        default=os.environ.get(MANIFEST_ENV),
        help=f"external manifest CSV (default: ${MANIFEST_ENV})",
    )
    args = parser.parse_args(argv)
    if not args.manifest:
        parser.error(f"provide --manifest or set {MANIFEST_ENV}")
    report = inspect_manifest_readiness(args.manifest)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["technical_validation"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
