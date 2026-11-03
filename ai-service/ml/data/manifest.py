"""Strict parser and validator for the external versioned dataset manifest."""

from __future__ import annotations

import csv
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from PIL import Image, UnidentifiedImageError

MANIFEST_SCHEMA_VERSION = "1"
CANONICAL_LABELS = ("glioma", "meningioma", "pituitary_tumor", "no_tumor")
SPLITS = ("train", "validation", "test")
REQUIRED_COLUMNS = (
    "manifest_schema_version",
    "dataset_version",
    "sample_id",
    "image_path",
    "canonical_label",
    "split",
    "file_sha256",
)
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")


class ManifestValidationError(ValueError):
    """Raised for an invalid manifest or an invalid referenced image."""


@dataclass(frozen=True)
class ManifestRecord:
    manifest_schema_version: str
    dataset_version: str
    sample_id: str
    image_path: Path
    canonical_label: str
    split: str
    file_sha256: str


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        raise ManifestValidationError(f"Cannot read image for checksum: {path}: {exc}") from exc
    return digest.hexdigest()


def _image_path(value: str, manifest_dir: Path, row_number: int) -> Path:
    if not value.strip():
        raise ManifestValidationError(f"Row {row_number}: image_path is empty")
    raw = Path(value.strip()).expanduser()
    path = raw if raw.is_absolute() else manifest_dir / raw
    path = path.resolve(strict=False)
    if not path.exists():
        raise ManifestValidationError(
            f"Row {row_number}: image is missing at {path}; correct image_path or restore the external file"
        )
    if not path.is_file():
        raise ManifestValidationError(f"Row {row_number}: image_path is not a file: {path}")
    return path


def _check_image_decodes(path: Path, sample_id: str, row_number: int) -> None:
    try:
        with Image.open(path) as image:
            image.load()
    except (OSError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
        raise ManifestValidationError(
            f"Row {row_number} (sample_id={sample_id}): image cannot be decoded at {path}: {exc}"
        ) from exc


def _check_split_leakage(records: Iterable[ManifestRecord]) -> None:
    path_splits: dict[Path, ManifestRecord] = {}
    hash_splits: dict[str, ManifestRecord] = {}
    for record in records:
        previous_path = path_splits.get(record.image_path)
        if previous_path and previous_path.split != record.split:
            raise ManifestValidationError(
                "Split leakage: the same image_path is assigned to "
                f"{previous_path.split} (sample_id={previous_path.sample_id}) and "
                f"{record.split} (sample_id={record.sample_id})"
            )
        path_splits.setdefault(record.image_path, record)

        previous_hash = hash_splits.get(record.file_sha256)
        if previous_hash and previous_hash.split != record.split:
            raise ManifestValidationError(
                "Split leakage: identical SHA-256 content appears in "
                f"{previous_hash.split} (sample_id={previous_hash.sample_id}) and "
                f"{record.split} (sample_id={record.sample_id}); assign exact duplicates to one split"
            )
        hash_splits.setdefault(record.file_sha256, record)


def load_manifest(
    manifest_path: str | Path,
    *,
    class_names: tuple[str, ...] = CANONICAL_LABELS,
) -> list[ManifestRecord]:
    """Parse and validate all rows, files, image decodes, hashes, and split leakage.

    Relative ``image_path`` values are resolved relative to the external
    manifest's parent directory. No row is skipped on any validation failure.
    """
    source = Path(manifest_path).expanduser().resolve(strict=False)
    if not source.exists() or not source.is_file():
        raise ManifestValidationError(
            f"Manifest does not exist or is not a file: {source}; set NEUROANVESHA_DATASET_MANIFEST"
        )

    records: list[ManifestRecord] = []
    sample_ids: set[str] = set()
    dataset_versions: set[str] = set()
    try:
        with source.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames is None:
                raise ManifestValidationError(f"Manifest has no header: {source}")
            missing_columns = [column for column in REQUIRED_COLUMNS if column not in reader.fieldnames]
            if missing_columns:
                raise ManifestValidationError(
                    f"Manifest is missing required columns {missing_columns}; required: {list(REQUIRED_COLUMNS)}"
                )

            for row_number, row in enumerate(reader, start=2):
                if None in row:
                    raise ManifestValidationError(f"Row {row_number}: more values than manifest columns")
                row = {key: (value or "").strip() for key, value in row.items() if key is not None}
                schema_version = row["manifest_schema_version"]
                if schema_version != MANIFEST_SCHEMA_VERSION:
                    raise ManifestValidationError(
                        f"Row {row_number}: unsupported manifest_schema_version {schema_version!r}; "
                        f"supported version is {MANIFEST_SCHEMA_VERSION}"
                    )

                dataset_version = row["dataset_version"]
                if not dataset_version:
                    raise ManifestValidationError(f"Row {row_number}: dataset_version is empty")
                dataset_versions.add(dataset_version)

                sample_id = row["sample_id"]
                if not sample_id:
                    raise ManifestValidationError(f"Row {row_number}: sample_id is empty")
                if sample_id in sample_ids:
                    raise ManifestValidationError(f"Row {row_number}: duplicate sample_id {sample_id!r}")
                sample_ids.add(sample_id)

                label = row["canonical_label"]
                if label not in class_names:
                    raise ManifestValidationError(
                        f"Row {row_number} (sample_id={sample_id}): invalid canonical_label {label!r}; "
                        f"expected one of {list(class_names)}"
                    )
                split = row["split"]
                if split not in SPLITS:
                    raise ManifestValidationError(
                        f"Row {row_number} (sample_id={sample_id}): invalid split {split!r}; "
                        f"expected one of {list(SPLITS)}"
                    )

                expected_hash = row["file_sha256"].lower()
                if not _SHA256_RE.fullmatch(expected_hash):
                    raise ManifestValidationError(
                        f"Row {row_number} (sample_id={sample_id}): file_sha256 must be 64 hexadecimal characters"
                    )

                image_path = _image_path(row["image_path"], source.parent, row_number)
                actual_hash = _sha256(image_path)
                if actual_hash != expected_hash:
                    raise ManifestValidationError(
                        f"Row {row_number} (sample_id={sample_id}): SHA-256 mismatch for {image_path}; "
                        f"manifest={expected_hash}, actual={actual_hash}"
                    )
                _check_image_decodes(image_path, sample_id, row_number)

                records.append(
                    ManifestRecord(
                        manifest_schema_version=schema_version,
                        dataset_version=dataset_version,
                        sample_id=sample_id,
                        image_path=image_path,
                        canonical_label=label,
                        split=split,
                        file_sha256=expected_hash,
                    )
                )
    except ManifestValidationError:
        raise
    except (OSError, csv.Error) as exc:
        raise ManifestValidationError(f"Cannot read manifest {source}: {exc}") from exc

    if not records:
        raise ManifestValidationError(f"Manifest contains no image records: {source}")
    if len(dataset_versions) != 1:
        raise ManifestValidationError(
            f"Manifest must contain one dataset_version; found {sorted(dataset_versions)}"
        )
    _check_split_leakage(records)
    return records
