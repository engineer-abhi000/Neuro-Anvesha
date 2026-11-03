"""Safely stage the existing NeuroAnvesha dataset and manifest in Colab Drive.

Run from the ai-service directory after placing the source archive and original
manifest under MyDrive/NeuroAnvesha/incoming. The script never deletes or
overwrites source or output files.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import stat
import sys
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any


SOURCE_ARCHIVE_SHA256 = "882817250048C78EF7A759CF23E540D7B581F2327B16663C9D3DB12F5D2FFDB4"
SOURCE_MANIFEST_SHA256 = "c3eb5b723fd7a1ff459febbfc4320d9b6e5e5c937c50afebfced3287c0410720"
SOURCE_IMAGE_ROOT = PureWindowsPath(r"E:\BEProject\archive")
DATASET_ID = "nickparvar_kaggle_v2_candidate"
EXPECTED_CLASSES = ("glioma", "meningioma", "pituitary_tumor", "no_tumor")
EXPECTED_ORIGINAL_PARTITIONS = {
    ("Training", "glioma"): 1400,
    ("Training", "meningioma"): 1400,
    ("Training", "notumor"): 1400,
    ("Training", "pituitary"): 1400,
    ("Testing", "glioma"): 400,
    ("Testing", "meningioma"): 400,
    ("Testing", "notumor"): 400,
    ("Testing", "pituitary"): 400,
}
EXPECTED_SPLITS = {"train": 5040, "validation": 1080, "test": 1080}
EXPECTED_SPLIT_CLASSES = {
    split: {label: count for label, count in zip(EXPECTED_CLASSES, per_class)}
    for split, per_class in {
        "train": (1260, 1260, 1260, 1260),
        "validation": (270, 270, 270, 270),
        "test": (270, 270, 270, 270),
    }.items()
}
LABEL_MAP = {
    "glioma": "glioma",
    "meningioma": "meningioma",
    "notumor": "no_tumor",
    "pituitary": "pituitary_tumor",
}


class StagingError(RuntimeError):
    """Raised when any staging or validation invariant fails."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_zip_name(name: str) -> str:
    path = PurePosixPath(name)
    if path.is_absolute() or not path.parts or any(part in ("", ".", "..") for part in path.parts):
        raise StagingError(f"Unsafe ZIP member path: {name!r}")
    if "\\" in name or ":" in path.parts[0]:
        raise StagingError(f"ZIP member is not a portable relative path: {name!r}")
    return path.as_posix()


def _source_relative_path(value: str) -> str:
    source_path = PureWindowsPath(value)
    try:
        relative = source_path.relative_to(SOURCE_IMAGE_ROOT)
    except ValueError as exc:
        raise StagingError(
            f"Original manifest path is outside the expected source root {SOURCE_IMAGE_ROOT}: {value!r}"
        ) from exc
    if len(relative.parts) != 3:
        raise StagingError(f"Unexpected source image path structure: {value!r}")
    partition, original_label, filename = relative.parts
    if partition not in {"Training", "Testing"} or original_label not in LABEL_MAP:
        raise StagingError(f"Unexpected source partition/class in path: {value!r}")
    if not filename.lower().endswith(".jpg"):
        raise StagingError(f"Unexpected image extension in source manifest: {value!r}")
    return PurePosixPath(*relative.parts).as_posix()


def _mount_drive() -> None:
    if not Path("/content").is_dir():
        raise StagingError("Run this script inside Google Colab at /content after cloning the project.")
    try:
        from google.colab import drive
    except ImportError as exc:
        raise StagingError("google.colab is unavailable; run this workflow in Google Colab.") from exc
    drive.mount("/content/drive")


def _read_source_manifest(path: Path) -> tuple[list[str], list[dict[str, str]], dict[str, str]]:
    actual_hash = sha256_file(path)
    if actual_hash.lower() != SOURCE_MANIFEST_SHA256.lower():
        raise StagingError(
            f"Original manifest SHA-256 mismatch: expected {SOURCE_MANIFEST_SHA256}, got {actual_hash}"
        )
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames:
            raise StagingError("Original manifest has no header")
        fields = list(reader.fieldnames)
        required = {
            "manifest_schema_version", "dataset_version", "sample_id", "image_path",
            "canonical_label", "split", "file_sha256", "source_partition",
        }
        if not required.issubset(fields):
            raise StagingError(f"Original manifest is missing required columns: {sorted(required - set(fields))}")
        if len(fields) != len(set(fields)):
            raise StagingError("Original manifest has duplicate column names")
        rows: list[dict[str, str]] = []
        by_relative: dict[str, str] = {}
        sample_ids: set[str] = set()
        for row_number, row in enumerate(reader, start=2):
            if None in row or any(value is None for value in row.values()):
                raise StagingError(f"Original manifest row {row_number} has a malformed column count")
            relative = _source_relative_path(row["image_path"])
            if relative in by_relative:
                raise StagingError(f"Duplicate source path in original manifest: {relative}")
            if row["sample_id"] in sample_ids:
                raise StagingError(f"Duplicate sample_id in original manifest: {row['sample_id']}")
            sample_ids.add(row["sample_id"])
            if row["canonical_label"] != LABEL_MAP[PurePosixPath(relative).parts[1]]:
                raise StagingError(f"Label/path mismatch for sample_id={row['sample_id']}")
            if row["source_partition"] != PurePosixPath(relative).parts[0]:
                raise StagingError(f"source_partition/path mismatch for sample_id={row['sample_id']}")
            if row["dataset_version"] != DATASET_ID or row["manifest_schema_version"] != "1":
                raise StagingError(f"Unexpected dataset/schema version for sample_id={row['sample_id']}")
            rows.append(dict(row))
            by_relative[relative] = row["file_sha256"].lower()
    if len(rows) != 7200:
        raise StagingError(f"Expected 7,200 original manifest rows, found {len(rows)}")
    return fields, rows, by_relative


def _zip_inventory(archive_path: Path, expected_paths: set[str]) -> list[tuple[zipfile.ZipInfo, str]]:
    if sha256_file(archive_path).lower() != SOURCE_ARCHIVE_SHA256.lower():
        raise StagingError("Source archive SHA-256 does not match the M5.2 fingerprint")
    try:
        archive = zipfile.ZipFile(archive_path)
    except (OSError, zipfile.BadZipFile) as exc:
        raise StagingError(f"Cannot open source archive: {exc}") from exc
    with archive:
        entries: list[tuple[zipfile.ZipInfo, str]] = []
        found: set[str] = set()
        for info in archive.infolist():
            if info.is_dir():
                continue
            relative = _safe_zip_name(info.filename)
            mode = (info.external_attr >> 16) & 0xFFFF
            if stat.S_ISLNK(mode):
                raise StagingError(f"Symbolic link is not allowed in dataset ZIP: {info.filename}")
            if relative in found:
                raise StagingError(f"Duplicate file path in ZIP: {relative}")
            found.add(relative)
            entries.append((info, relative))
        if len(entries) != 7200 or found != expected_paths:
            raise StagingError(
                f"ZIP inventory mismatch: entries={len(entries)}, missing={len(expected_paths - found)}, "
                f"extra={len(found - expected_paths)}"
            )
        return entries


def _extract_verified(
    archive_path: Path,
    entries: list[tuple[zipfile.ZipInfo, str]],
    expected_hashes: dict[str, str],
    destination: Path,
) -> dict[str, int]:
    if destination.exists():
        raise StagingError(f"Refusing to overwrite existing dataset directory: {destination}")
    destination.mkdir(parents=True, exist_ok=False)
    signatures: Counter[str] = Counter()
    with zipfile.ZipFile(archive_path) as archive:
        for info, relative in entries:
            output = destination.joinpath(*PurePosixPath(relative).parts)
            if not output.resolve().is_relative_to(destination.resolve()):
                raise StagingError(f"ZIP member escapes extraction directory: {relative}")
            output.parent.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256()
            prefix = bytearray()
            with archive.open(info, "r") as source, output.open("xb") as target:
                while chunk := source.read(1024 * 1024):
                    if len(prefix) < 8:
                        prefix.extend(chunk[: 8 - len(prefix)])
                    digest.update(chunk)
                    target.write(chunk)
            actual_hash = digest.hexdigest()
            if actual_hash != expected_hashes[relative]:
                raise StagingError(
                    f"SHA-256 mismatch during extraction for {relative}: expected "
                    f"{expected_hashes[relative]}, got {actual_hash}"
                )
            if prefix.startswith(b"\x89PNG\r\n\x1a\n"):
                signatures["png_signature"] += 1
            elif prefix.startswith(b"\xff\xd8\xff"):
                signatures["jpeg_signature"] += 1
            else:
                signatures["other_signature"] += 1
    return dict(signatures)


def _write_colab_manifest(
    path: Path,
    fields: list[str],
    source_rows: list[dict[str, str]],
    dataset_root: Path,
) -> None:
    if path.exists():
        raise StagingError(f"Refusing to overwrite existing Colab manifest: {path}")
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n", extrasaction="raise")
        writer.writeheader()
        for original in source_rows:
            row = dict(original)
            relative = _source_relative_path(row["image_path"])
            row["image_path"] = str((dataset_root / Path(*PurePosixPath(relative).parts)).resolve())
            writer.writerow(row)


def _validate_colab_manifest(
    path: Path,
    fields: list[str],
    original_rows: list[dict[str, str]],
    expected_hashes: dict[str, str],
    dataset_root: Path,
) -> dict[str, Any]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != fields:
            raise StagingError("Colab manifest columns or column order changed")
        rows = list(reader)
    if len(rows) != 7200 or len(rows) != len(original_rows):
        raise StagingError(f"Expected 7,200 rows after rewrite, got {len(rows)}")
    class_counts: Counter[str] = Counter()
    split_counts: Counter[str] = Counter()
    split_class_counts: dict[str, Counter[str]] = {split: Counter() for split in EXPECTED_SPLITS}
    original_partition_counts: Counter[tuple[str, str]] = Counter()
    signatures: Counter[str] = Counter()
    seen_ids: set[str] = set()
    expected_paths: set[Path] = set()
    for index, (row, original) in enumerate(zip(rows, original_rows), start=2):
        for field in fields:
            if field != "image_path" and row[field] != original[field]:
                raise StagingError(f"Non-path manifest field changed at row {index}: {field}")
        if row["sample_id"] in seen_ids:
            raise StagingError(f"Duplicate sample_id after rewrite: {row['sample_id']}")
        seen_ids.add(row["sample_id"])
        image_path = Path(row["image_path"]).resolve()
        if not image_path.is_relative_to(dataset_root.resolve()) or not image_path.is_file():
            raise StagingError(f"Missing or out-of-root image path at row {index}: {image_path}")
        relative = image_path.relative_to(dataset_root.resolve()).as_posix()
        if relative not in expected_hashes:
            raise StagingError(f"Image path is absent from source archive inventory: {relative}")
        if sha256_file(image_path) != row["file_sha256"].lower():
            raise StagingError(f"SHA-256 mismatch for {image_path}")
        with image_path.open("rb") as image:
            prefix = image.read(8)
        if prefix.startswith(b"\x89PNG\r\n\x1a\n"):
            signatures["png_signature"] += 1
        elif prefix.startswith(b"\xff\xd8\xff"):
            signatures["jpeg_signature"] += 1
        else:
            signatures["other_signature"] += 1
        expected_paths.add(image_path)
        label = row["canonical_label"]
        split = row["split"]
        class_counts[label] += 1
        split_counts[split] += 1
        split_class_counts[split][label] += 1
        source_class = PurePosixPath(relative).parts[1]
        original_partition_counts[(row["source_partition"], source_class)] += 1

    actual_paths = {path.resolve() for path in dataset_root.rglob("*") if path.is_file()}
    if actual_paths != expected_paths:
        raise StagingError(
            f"Extracted file-set mismatch: missing={len(expected_paths - actual_paths)}, "
            f"unrecorded={len(actual_paths - expected_paths)}"
        )
    if class_counts != Counter({label: 1800 for label in EXPECTED_CLASSES}):
        raise StagingError(f"Class distribution changed: {dict(class_counts)}")
    if dict(split_counts) != EXPECTED_SPLITS:
        raise StagingError(f"Split distribution changed: {dict(split_counts)}")
    for split, expected in EXPECTED_SPLIT_CLASSES.items():
        if dict(split_class_counts[split]) != expected:
            raise StagingError(f"Split/class distribution changed for {split}: {dict(split_class_counts[split])}")
    if dict(original_partition_counts) != EXPECTED_ORIGINAL_PARTITIONS:
        raise StagingError("Original Kaggle Training/Testing distribution changed")
    if signatures != Counter({"jpeg_signature": 7196, "png_signature": 4}):
        raise StagingError(f"Payload signature counts changed: {dict(signatures)}")
    return {
        "total_records": len(rows),
        "unique_sample_ids": len(seen_ids),
        "class_distribution": {label: class_counts[label] for label in EXPECTED_CLASSES},
        "split_distribution": {split: split_counts[split] for split in EXPECTED_SPLITS},
        "split_class_distribution": {
            split: {label: split_class_counts[split][label] for label in EXPECTED_CLASSES}
            for split in EXPECTED_SPLITS
        },
        "source_partition_distribution": {
            partition: sum(count for (part, _), count in original_partition_counts.items() if part == partition)
            for partition in ("Training", "Testing")
        },
        "payload_signatures": dict(signatures),
        "all_paths_exist_and_are_within_dataset_root": True,
        "all_sha256_checksums_match": True,
        "every_source_file_represented_exactly_once": True,
        "all_non_path_manifest_fields_preserved": True,
    }


def stage_dataset(
    *,
    drive_root: Path,
    source_archive: Path,
    source_manifest: Path,
) -> dict[str, Any]:
    drive_root = drive_root.expanduser().resolve()
    source_archive = source_archive.expanduser().resolve()
    source_manifest = source_manifest.expanduser().resolve()
    if not drive_root.is_dir():
        raise StagingError(f"Drive root is not mounted or is not a directory: {drive_root}")
    if not source_archive.is_file() or not source_manifest.is_file():
        raise StagingError("Input archive and original manifest must both exist as files")

    dataset_directory = drive_root / "datasets"
    dataset_directory.mkdir(parents=True, exist_ok=True)
    dataset_root = dataset_directory / "archive"
    original_copy = dataset_directory / "nickparvar_kaggle_v2_candidate_manifest_v1_original.csv"
    colab_manifest = dataset_directory / "nickparvar_kaggle_v2_candidate_manifest_v1_colab.csv"
    readiness_report_path = dataset_directory / "nickparvar_kaggle_v2_candidate_manifest_v1_colab_readiness.json"
    for output in (dataset_root, original_copy, colab_manifest, readiness_report_path):
        if output.exists():
            raise StagingError(f"Refusing to overwrite existing staging output: {output}")

    fields, source_rows, expected_hashes = _read_source_manifest(source_manifest)
    entries = _zip_inventory(source_archive, set(expected_hashes))
    shutil.copyfile(source_manifest, original_copy)
    if sha256_file(original_copy) != SOURCE_MANIFEST_SHA256:
        raise StagingError("Drive copy of original manifest failed byte-for-byte verification")
    signatures = _extract_verified(source_archive, entries, expected_hashes, dataset_root)
    _write_colab_manifest(colab_manifest, fields, source_rows, dataset_root)
    inventory = _validate_colab_manifest(
        colab_manifest, fields, source_rows, expected_hashes, dataset_root
    )

    service_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(service_root))
    try:
        from ml.data.readiness import inspect_manifest_readiness
    except ImportError as exc:
        raise StagingError("Cannot import ml.data.readiness; run from the cloned ai-service repository") from exc
    readiness = inspect_manifest_readiness(colab_manifest)
    if readiness.get("technical_validation") != "passed" or readiness.get("total_records") != 7200:
        raise StagingError(f"Existing M2 readiness validation failed: {readiness}")

    report: dict[str, Any] = {
        "status": "validated",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source_archive_path": str(source_archive),
        "source_archive_sha256": SOURCE_ARCHIVE_SHA256,
        "source_manifest_path": str(source_manifest),
        "source_manifest_sha256": SOURCE_MANIFEST_SHA256,
        "drive_original_manifest_copy": str(original_copy),
        "drive_original_manifest_copy_sha256": sha256_file(original_copy),
        "extracted_dataset_root": str(dataset_root),
        "colab_manifest_path": str(colab_manifest),
        "colab_manifest_sha256": sha256_file(colab_manifest),
        "colab_manifest_size_bytes": colab_manifest.stat().st_size,
        "inventory_validation": inventory,
        "extraction_payload_signatures": signatures,
        "readiness_validation": readiness,
        "provisional_split_status": "PROVISIONAL_NOT_FROZEN",
        "training_started": False,
    }
    with readiness_report_path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
        stream.write("\n")
    report["readiness_report_path"] = str(readiness_report_path)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--drive-root", type=Path, default=Path("/content/drive/MyDrive/NeuroAnvesha"),
        help="Mounted project folder in Google Drive",
    )
    parser.add_argument(
        "--archive", type=Path,
        default=Path("/content/drive/MyDrive/NeuroAnvesha/incoming/archive.zip"),
    )
    parser.add_argument(
        "--manifest", type=Path,
        default=Path("/content/drive/MyDrive/NeuroAnvesha/incoming/nickparvar_kaggle_v2_candidate_manifest_v1.csv"),
    )
    parser.add_argument("--no-mount", action="store_true", help="Drive has already been mounted")
    args = parser.parse_args(argv)
    try:
        if not args.no_mount:
            _mount_drive()
        result = stage_dataset(
            drive_root=args.drive_root,
            source_archive=args.archive,
            source_manifest=args.manifest,
        )
    except (OSError, StagingError, zipfile.BadZipFile) as exc:
        parser.exit(1, f"staging failed: {exc}\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
