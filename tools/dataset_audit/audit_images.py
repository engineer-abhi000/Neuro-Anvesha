#!/usr/bin/env python3
"""Read-only inventory, integrity, duplicate, and provisional split audit."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import random
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from PIL import Image, ImageOps

TOOL_VERSION = "0.1.0"
SOURCE_RECORD_URL = "https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset/versions/2"
SOURCE_LICENSE_ASSERTION = "Kaggle Version 2 listing states CC BY 4.0; this does not establish permissions for all upstream components."
RIGHTS_REVIEW_STATUS = "UPSTREAM_RIGHTS_UNRESOLVED_NOT_APPROVED"
EXPECTED_COUNTS = {
    "Training": {"glioma": 1400, "meningioma": 1400, "pituitary": 1400, "notumor": 1400},
    "Testing": {"glioma": 400, "meningioma": 400, "pituitary": 400, "notumor": 400},
}
CANONICAL_LABELS = {
    "glioma": "glioma",
    "meningioma": "meningioma",
    "pituitary": "pituitary_tumor",
    "notumor": "no_tumor",
}
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
EXPECTED_FORMAT_BY_EXTENSION = {
    ".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG", ".bmp": "BMP",
    ".tif": "TIFF", ".tiff": "TIFF", ".webp": "WEBP",
}
PROPOSED_SPLITS = ("train", "validation", "test")


class AuditError(RuntimeError):
    """Raised when an audit cannot safely proceed."""


class BKTree:
    """Deterministic BK-tree for radius searches over 64-bit hashes."""

    def __init__(self) -> None:
        self.root: dict[str, Any] | None = None

    @staticmethod
    def _distance(left: int, right: int) -> int:
        return (left ^ right).bit_count()

    def add(self, value: int, item: tuple[int, str]) -> None:
        if self.root is None:
            self.root = {"value": value, "items": [item], "children": {}}
            return
        node = self.root
        while True:
            distance = self._distance(value, node["value"])
            if distance == 0:
                node["items"].append(item)
                return
            child = node["children"].get(distance)
            if child is None:
                node["children"][distance] = {"value": value, "items": [item], "children": {}}
                return
            node = child

    def search(self, value: int, radius: int) -> Iterable[tuple[int, list[tuple[int, str]]]]:
        if self.root is None:
            return
        stack = [self.root]
        while stack:
            node = stack.pop()
            distance = self._distance(value, node["value"])
            if distance <= radius:
                yield distance, node["items"]
            low, high = distance - radius, distance + radius
            for edge, child in sorted(node["children"].items(), reverse=True):
                if low <= edge <= high:
                    stack.append(child)


class UnionFind:
    def __init__(self, members: Iterable[str]) -> None:
        member_ids = tuple(members)
        self.parent = {member: member for member in member_ids}
        self.rank = {member: 0 for member in member_ids}

    def find(self, member: str) -> str:
        parent = self.parent[member]
        if parent != member:
            self.parent[member] = self.find(parent)
        return self.parent[member]

    def union(self, left: str, right: str) -> None:
        root_left, root_right = self.find(left), self.find(right)
        if root_left == root_right:
            return
        if self.rank[root_left] < self.rank[root_right]:
            root_left, root_right = root_right, root_left
        self.parent[root_right] = root_left
        if self.rank[root_left] == self.rank[root_right]:
            self.rank[root_left] += 1


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha256_pixels(image: Image.Image) -> str:
    oriented = ImageOps.exif_transpose(image)
    rgb = oriented.convert("RGB")
    digest = hashlib.sha256()
    digest.update(f"RGB|{rgb.width}|{rgb.height}|uint8|".encode("ascii"))
    digest.update(rgb.tobytes())
    return digest.hexdigest()


def _dhash(image: Image.Image) -> int:
    """Return a 64-bit difference hash of the image's grayscale pixels."""
    gray = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    pixels = list(gray.get_flattened_data())
    value = 0
    for y in range(8):
        offset = y * 9
        for x in range(8):
            value = (value << 1) | int(pixels[offset + x] > pixels[offset + x + 1])
    return value


def _dhash_variants(image: Image.Image) -> list[tuple[str, int]]:
    """Return the canonical minimum dHash across rotations/reflections."""
    exif = ImageOps.exif_transpose(image).convert("L")
    transpose = Image.Transpose
    rotations = (
        ("identity", exif),
        ("rotate_90", exif.transpose(transpose.ROTATE_90)),
        ("rotate_180", exif.transpose(transpose.ROTATE_180)),
        ("rotate_270", exif.transpose(transpose.ROTATE_270)),
    )
    output: list[tuple[str, int, str]] = []
    for name, rotated in rotations:
        output.append((name, _dhash(rotated), name))
        output.append((f"mirror_{name}", _dhash(ImageOps.mirror(rotated)), f"mirror_{name}"))
    name, value, _ = min(output, key=lambda item: (item[1], item[0]))
    return [(f"canonical_dihedral_min:{name}", value)]


def _classify_path(root: Path, path: Path) -> tuple[str, str, str, str]:
    relative = path.relative_to(root)
    parts = relative.parts
    split = parts[0] if len(parts) >= 1 else ""
    original_label = parts[1] if len(parts) >= 3 else ""
    label_key = original_label.casefold()
    canonical = CANONICAL_LABELS.get(label_key, "")
    issue = "" if len(parts) == 3 and split in EXPECTED_COUNTS and canonical else "unexpected_path_or_label"
    return relative.as_posix(), split, original_label, canonical if not issue else ""


def _inspect_image(root: Path, path: Path) -> dict[str, Any]:
    relative, split, original_label, canonical_label = _classify_path(root, path)
    stat_before = path.stat()
    file_hash = _sha256_file(path)
    row: dict[str, Any] = {
        "sample_id": hashlib.sha256(relative.encode("utf-8")).hexdigest()[:20],
        "relative_path": relative,
        "split": split,
        "original_label": original_label,
        "canonical_label": canonical_label,
        "extension": path.suffix.lower(),
        "file_bytes": stat_before.st_size,
        "file_sha256": file_hash,
        "decoded_pixel_sha256": "",
        "actual_format": "",
        "mode": "",
        "channels": "",
        "width": "",
        "height": "",
        "format_mismatch": False,
        "decode_status": "error",
        "decode_error": "",
        "path_status": "ok" if not _classify_path(root, path)[-1] and len(path.relative_to(root).parts) == 3 else "unexpected_path_or_label",
        "_hash_variants": [],
        "_stat_before": (stat_before.st_size, stat_before.st_mtime_ns),
    }
    try:
        with Image.open(path) as image:
            actual_format = image.format or "unknown"
            image.load()
            row.update({
                "decoded_pixel_sha256": _sha256_pixels(image),
                "actual_format": actual_format,
                "mode": image.mode,
                "channels": len(image.getbands()),
                "width": image.width,
                "height": image.height,
                "format_mismatch": EXPECTED_FORMAT_BY_EXTENSION.get(path.suffix.lower()) != actual_format,
                "decode_status": "ok",
                "_hash_variants": _dhash_variants(image),
            })
    except Exception as exc:  # Pillow raises several decoder-specific exception types.
        row["decode_error"] = f"{type(exc).__name__}: {exc}"
    stat_after = path.stat()
    row["source_changed_during_audit"] = row["_stat_before"] != (stat_after.st_size, stat_after.st_mtime_ns)
    return row


def _group_rows(rows: list[dict[str, Any]], key: str) -> list[list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        value = row.get(key)
        if value:
            grouped[str(value)].append(row)
    return [grouped[value] for value in sorted(grouped) if len(grouped[value]) > 1]


def _find_near_pairs(rows: list[dict[str, Any]], threshold: int) -> list[dict[str, Any]]:
    tree = BKTree()
    pairs: dict[tuple[str, str], dict[str, Any]] = {}
    for row_index, row in enumerate(rows):
        variants = row["_hash_variants"]
        for current_name, current_hash in variants:
            for distance, items in tree.search(current_hash, threshold):
                for previous_index, previous_name in items:
                    if previous_index == row_index:
                        continue
                    previous = rows[previous_index]
                    left, right = sorted((previous["sample_id"], row["sample_id"]))
                    key = (left, right)
                    if key not in pairs or distance < pairs[key]["hamming_distance"]:
                        by_id = {previous["sample_id"]: previous_name, row["sample_id"]: current_name}
                        pairs[key] = {
                            "sample_id_a": left,
                            "sample_id_b": right,
                            "path_a": previous["relative_path"] if previous["sample_id"] == left else row["relative_path"],
                            "path_b": row["relative_path"] if row["sample_id"] == right else previous["relative_path"],
                            "hamming_distance": distance,
                            "hash_bits": 64,
                            "similarity": round(1 - distance / 64, 6),
                            "transform_a": by_id[left],
                            "transform_b": by_id[right],
                            "split_a": previous["split"] if previous["sample_id"] == left else row["split"],
                            "split_b": row["split"] if row["sample_id"] == right else previous["split"],
                            "label_a": previous["canonical_label"] if previous["sample_id"] == left else row["canonical_label"],
                            "label_b": row["canonical_label"] if row["sample_id"] == right else previous["canonical_label"],
                            "review_status": "candidate_requires_manual_review",
                        }
            tree.add(current_hash, (row_index, current_name))
    return [pairs[key] for key in sorted(pairs)]


def _components(rows: list[dict[str, Any]], exact_groups: list[list[dict[str, Any]]], pixel_groups: list[list[dict[str, Any]]], near_pairs: list[dict[str, Any]]) -> dict[str, str]:
    union = UnionFind(row["sample_id"] for row in rows)
    for group in exact_groups + pixel_groups:
        first = group[0]["sample_id"]
        for row in group[1:]:
            union.union(first, row["sample_id"])
    for pair in near_pairs:
        union.union(pair["sample_id_a"], pair["sample_id_b"])
    members: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        members[union.find(row["sample_id"])].append(row["sample_id"])
    component_for: dict[str, str] = {}
    for sample_ids in members.values():
        component_id = "cmp-" + hashlib.sha256("\n".join(sorted(sample_ids)).encode("ascii")).hexdigest()[:16]
        for sample_id in sample_ids:
            component_for[sample_id] = component_id
    return component_for


def _propose_group_split(rows: list[dict[str, Any]], component_for: dict[str, str], ratios: tuple[float, float, float], seed: int) -> dict[str, str]:
    labels = tuple(sorted({row["canonical_label"] for row in rows if row["canonical_label"]}))
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[component_for[row["sample_id"]]].append(row)
    rng = random.Random(seed)
    group_items = list(groups.items())
    rng.shuffle(group_items)
    group_items.sort(key=lambda item: (-len(item[1]), item[0]))
    target_total = {split: ratios[i] * len(rows) for i, split in enumerate(PROPOSED_SPLITS)}
    target_label = {
        split: {label: ratios[i] * sum(row["canonical_label"] == label for row in rows) for label in labels}
        for i, split in enumerate(PROPOSED_SPLITS)
    }
    totals = Counter()
    label_totals: dict[str, Counter[str]] = {split: Counter() for split in PROPOSED_SPLITS}
    assignment: dict[str, str] = {}
    for component_id, members in group_items:
        label_counts = Counter(row["canonical_label"] for row in members if row["canonical_label"])
        options: list[tuple[float, int, str]] = []
        for order, split in enumerate(PROPOSED_SPLITS):
            next_total = totals[split] + len(members)
            cost = ((next_total - target_total[split]) / max(target_total[split], 1)) ** 2
            for label in labels:
                target = max(target_label[split][label], 1)
                delta = label_totals[split][label] + label_counts[label] - target_label[split][label]
                cost += (delta / target) ** 2
            options.append((cost, order, split))
        split = min(options)[2]
        assignment[component_id] = split
        totals[split] += len(members)
        label_totals[split].update(label_counts)
    return {sample_id: assignment[component_for[sample_id]] for sample_id in component_for}


def _counts(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_split_class = Counter((row["split"], row["original_label"]) for row in rows)
    by_label = Counter(row["original_label"] for row in rows)
    by_extension = Counter(row["extension"] for row in rows)
    by_format = Counter(row["actual_format"] or "UNREADABLE" for row in rows)
    by_mode_channels = Counter((row["mode"] or "UNREADABLE", str(row["channels"])) for row in rows)
    dimensions = Counter((int(row["width"]), int(row["height"])) for row in rows if row["width"] != "")
    sizes = sorted(int(row["file_bytes"]) for row in rows)
    dimension_values = list(dimensions)
    return {
        "observed_total": len(rows),
        "expected_total": sum(sum(v.values()) for v in EXPECTED_COUNTS.values()),
        "observed_by_original_label": dict(sorted(by_label.items())),
        "observed_by_split_and_original_label": {f"{split}/{label}": count for (split, label), count in sorted(by_split_class.items())},
        "expected_by_split_and_original_label": {f"{split}/{label}": count for split, labels in EXPECTED_COUNTS.items() for label, count in labels.items()},
        "count_deltas": {f"{split}/{label}": by_split_class[(split, label)] - count for split, labels in EXPECTED_COUNTS.items() for label, count in labels.items()},
        "extension_counts": dict(sorted(by_extension.items())),
        "decoded_format_counts": dict(sorted(by_format.items())),
        "mode_channel_counts": {f"{mode}/{channels}": count for (mode, channels), count in sorted(by_mode_channels.items())},
        "dimension_summary": {
            "unique_width_height_pairs": len(dimensions),
            "min_width": min((width for width, _ in dimension_values), default=None),
            "max_width": max((width for width, _ in dimension_values), default=None),
            "min_height": min((height for _, height in dimension_values), default=None),
            "max_height": max((height for _, height in dimension_values), default=None),
            "most_common_width_height": [{"width": w, "height": h, "count": n} for (w, h), n in dimensions.most_common(20)],
        },
        "file_size_bytes": {
            "total": sum(sizes),
            "min": min(sizes, default=None),
            "median": (sizes[(len(sizes) - 1) // 2] + sizes[len(sizes) // 2]) / 2 if sizes else None,
            "p95_nearest_rank": sizes[max(0, (95 * len(sizes) + 99) // 100 - 1)] if sizes else None,
            "max": max(sizes, default=None),
        },
    }


def _write_csv(path: Path, fieldnames: list[str], rows: Iterable[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _format_group(group: list[dict[str, Any]], method: str, hash_field: str) -> dict[str, Any]:
    return {
        "match_type": method,
        "hash": group[0][hash_field],
        "member_count": len(group),
        "sample_ids": json.dumps([row["sample_id"] for row in group], separators=(",", ":")),
        "relative_paths": json.dumps([row["relative_path"] for row in group], separators=(",", ":")),
        "splits": json.dumps(sorted({row["split"] for row in group}), separators=(",", ":")),
        "labels": json.dumps(sorted({row["canonical_label"] for row in group}), separators=(",", ":")),
        "crosses_split": len({row["split"] for row in group}) > 1,
        "crosses_label": len({row["canonical_label"] for row in group}) > 1,
    }


def _within(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def run_audit(
    root: Path,
    output_dir: Path,
    dataset_id: str = "nickparvar-brain-tumor-mri-v2",
    near_hamming_threshold: int = 5,
    split_seed: int = 20261030,
    split_ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
) -> dict[str, Any]:
    root = root.expanduser().resolve(strict=True)
    output_dir = output_dir.expanduser().resolve(strict=False)
    repo_root = Path(__file__).resolve().parents[2]
    if not root.is_dir():
        raise AuditError(f"Dataset root is not a directory: {root}")
    if _within(output_dir, repo_root):
        raise AuditError(f"Audit output must be outside the project repository: {repo_root}")
    if _within(output_dir, root) or _within(root, output_dir):
        raise AuditError("Audit output and dataset source directories must not contain one another.")
    if output_dir.exists():
        raise AuditError(f"Refusing to overwrite an existing output directory: {output_dir}")
    if not 0 <= near_hamming_threshold <= 64:
        raise AuditError("Near-duplicate Hamming threshold must be in [0, 64].")
    if len(split_ratios) != 3 or any(ratio <= 0 for ratio in split_ratios) or abs(sum(split_ratios) - 1.0) > 1e-9:
        raise AuditError("Split ratios must be three positive values summing to 1.0.")

    output_dir.mkdir(parents=True, exist_ok=False)
    run_started = datetime.now(timezone.utc)
    root_before = root.stat()
    all_paths: list[Path] = []
    symlinks: list[str] = []
    for current, dirnames, filenames in os.walk(root, followlinks=False):
        current_path = Path(current)
        retained_dirs = []
        for dirname in sorted(dirnames):
            child = current_path / dirname
            if child.is_symlink():
                symlinks.append(child.relative_to(root).as_posix())
            else:
                retained_dirs.append(dirname)
        dirnames[:] = retained_dirs
        for filename in sorted(filenames):
            path = current_path / filename
            if path.is_symlink():
                symlinks.append(path.relative_to(root).as_posix())
            else:
                all_paths.append(path)
    all_paths.sort(key=lambda path: path.relative_to(root).as_posix().casefold())
    image_paths = [path for path in all_paths if path.suffix.lower() in SUPPORTED_EXTENSIONS]
    rows = [_inspect_image(root, path) for path in image_paths]
    raw_groups = _group_rows(rows, "file_sha256")
    pixel_groups = _group_rows(rows, "decoded_pixel_sha256")
    near_pairs = _find_near_pairs(rows, near_hamming_threshold)
    component_for = _components(rows, raw_groups, pixel_groups, near_pairs)
    proposed = _propose_group_split(rows, component_for, split_ratios, split_seed)
    count_summary = _counts(rows)

    manifest_fields = [
        "sample_id", "relative_path", "split", "original_label", "canonical_label", "extension",
        "file_bytes", "file_sha256", "decoded_pixel_sha256", "actual_format", "mode", "channels",
        "width", "height", "format_mismatch", "decode_status", "decode_error", "path_status",
        "duplicate_component_id", "proposed_split", "source_changed_during_audit",
    ]
    for row in rows:
        row["duplicate_component_id"] = component_for[row["sample_id"]]
        row["proposed_split"] = proposed[row["sample_id"]]
    _write_csv(output_dir / "manifest.csv", manifest_fields, rows)

    exact_group_rows = [
        _format_group(group, "raw_file_sha256", "file_sha256") for group in raw_groups
    ]
    exact_group_rows += [
        _format_group(group, "decoded_pixel_sha256", "decoded_pixel_sha256") for group in pixel_groups
    ]
    _write_csv(output_dir / "exact-duplicate-groups.csv", [
        "match_type", "hash", "member_count", "sample_ids", "relative_paths", "splits", "labels", "crosses_split", "crosses_label",
    ], exact_group_rows)
    _write_csv(output_dir / "near-duplicate-pairs.csv", [
        "sample_id_a", "sample_id_b", "path_a", "path_b", "hamming_distance", "hash_bits", "similarity",
        "transform_a", "transform_b", "split_a", "split_b", "label_a", "label_b", "review_status",
    ], near_pairs)
    crossings = []
    conflicts = []
    for row in exact_group_rows:
        if row["crosses_split"]:
            crossings.append({"match_type": row["match_type"], "sample_ids": row["sample_ids"], "paths": row["relative_paths"], "splits": row["splits"], "labels": row["labels"]})
        if row["crosses_label"]:
            conflicts.append({"match_type": row["match_type"], "sample_ids": row["sample_ids"], "paths": row["relative_paths"], "labels": row["labels"], "review_status": "label_conflict_requires_review"})
    for pair in near_pairs:
        if pair["split_a"] != pair["split_b"]:
            crossings.append({"match_type": "perceptual_dhash_candidate", "sample_ids": f"{pair['sample_id_a']},{pair['sample_id_b']}", "paths": f"{pair['path_a']},{pair['path_b']}", "splits": f"{pair['split_a']},{pair['split_b']}", "labels": f"{pair['label_a']},{pair['label_b']}"})
        if pair["label_a"] and pair["label_b"] and pair["label_a"] != pair["label_b"]:
            conflicts.append({"match_type": "perceptual_dhash_candidate", "sample_ids": f"{pair['sample_id_a']},{pair['sample_id_b']}", "paths": f"{pair['path_a']},{pair['path_b']}", "labels": f"{pair['label_a']},{pair['label_b']}", "review_status": "label_conflict_requires_review"})
    _write_csv(output_dir / "cross-split-duplicates.csv", ["match_type", "sample_ids", "paths", "splits", "labels"], crossings)
    _write_csv(output_dir / "label-conflicts.csv", ["match_type", "sample_ids", "paths", "labels", "review_status"], conflicts)
    _write_csv(output_dir / "decode-errors.csv", ["sample_id", "relative_path", "decode_error"], [row for row in rows if row["decode_status"] != "ok"])
    _write_csv(output_dir / "format-mismatches.csv", ["sample_id", "relative_path", "extension", "actual_format"], [row for row in rows if row["format_mismatch"]])
    _write_csv(output_dir / "unrecognized-files.csv", ["relative_path", "extension", "file_bytes"], [
        {"relative_path": path.relative_to(root).as_posix(), "extension": path.suffix.lower(), "file_bytes": path.stat().st_size}
        for path in all_paths if path.suffix.lower() not in SUPPORTED_EXTENSIONS
    ])
    _write_csv(output_dir / "proposed-split.csv", [
        "sample_id", "relative_path", "original_split", "canonical_label", "duplicate_component_id", "proposed_split",
    ], [{key: row[key] for key in ("sample_id", "relative_path", "split", "canonical_label", "duplicate_component_id", "proposed_split")} for row in rows])
    # Match the public column name to the source split terminology.
    proposed_path = output_dir / "proposed-split.csv"
    text = proposed_path.read_text(encoding="utf-8")
    text = text.replace("sample_id,relative_path,split,canonical_label", "sample_id,relative_path,original_split,canonical_label", 1)
    proposed_path.write_text(text, encoding="utf-8", newline="")

    changed_sources = [row["relative_path"] for row in rows if row["source_changed_during_audit"]]
    tree_digest = hashlib.sha256()
    for row in rows:
        tree_digest.update(f"{row['relative_path']}\0{row['file_sha256']}\n".encode("utf-8"))
    exact_raw_crossing_count = sum(len({row["split"] for row in group}) > 1 for group in raw_groups)
    exact_pixel_crossing_count = sum(len({row["split"] for row in group}) > 1 for group in pixel_groups)
    exact_crossing_count = exact_raw_crossing_count + exact_pixel_crossing_count
    near_crossing_count = sum(pair["split_a"] != pair["split_b"] for pair in near_pairs)
    components = Counter(component_for.values())
    root_after = root.stat()
    summary = {
        "tool": "neuroanvesha-dataset-audit",
        "tool_version": TOOL_VERSION,
        "dataset_id": dataset_id,
        "dataset_version": "Version 2 (directory contents; archive checksum unavailable)",
        "source_record_url": SOURCE_RECORD_URL,
        "source_license_assertion": SOURCE_LICENSE_ASSERTION,
        "rights_review_status": RIGHTS_REVIEW_STATUS,
        "source_root": str(root),
        "source_archive_sha256": None,
        "source_image_tree_sha256": tree_digest.hexdigest(),
        "patient_grouping": "not available in the local folder; patient-level independence unverified",
        "run_started_utc": run_started.isoformat(),
        "run_completed_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "pillow_version": Image.__version__,
        "platform": platform.platform(),
        "near_duplicate_method": "64-bit difference hash (dHash); canonical minimum across 8 rotations/reflections; candidate threshold by Hamming distance",
        "near_duplicate_hamming_threshold": near_hamming_threshold,
        "near_duplicate_candidate_pairs": len(near_pairs),
        "near_duplicate_candidate_cross_split_pairs": near_crossing_count,
        "exact_raw_duplicate_groups": len(raw_groups),
        "exact_raw_duplicate_files": sum(len(group) for group in raw_groups),
        "exact_raw_duplicate_extra_copies": sum(len(group) - 1 for group in raw_groups),
        "exact_decoded_pixel_duplicate_groups": len(pixel_groups),
        "exact_duplicate_groups_cross_split": exact_crossing_count,
        "exact_raw_sha256_groups_cross_split": exact_raw_crossing_count,
        "exact_decoded_pixel_groups_cross_split": exact_pixel_crossing_count,
        "label_conflict_candidate_count": len(conflicts),
        "decode_error_count": sum(row["decode_status"] != "ok" for row in rows),
        "extension_format_mismatch_count": sum(bool(row["format_mismatch"]) for row in rows),
        "symlink_paths_not_followed": sorted(symlinks),
        "unrecognized_file_count": sum(path.suffix.lower() not in SUPPORTED_EXTENSIONS for path in all_paths),
        "source_files_changed_during_audit": changed_sources,
        "source_root_metadata_unchanged": (root_before.st_mtime_ns, root_before.st_size) == (root_after.st_mtime_ns, root_after.st_size),
        "duplicate_component_count": len(components),
        "duplicate_component_max_size": max(components.values(), default=0),
        "proposed_split": {
            "status": "PROVISIONAL_REVIEW_REQUIRED_NOT_FROZEN",
            "ratios": dict(zip(PROPOSED_SPLITS, split_ratios)),
            "seed": split_seed,
            "algorithm": "greedy class-count/total balancing over connected components of exact byte, decoded-pixel, and perceptual candidate matches",
            "component_membership": "includes unreviewed near-duplicate candidates conservatively",
            "patient_independence": "unverified",
        },
        "counts": count_summary,
        "excluded_sample_count": 0,
        "exclusions": [],
        "audit_status": "REVIEW_REQUIRED",
    }
    _write_json(output_dir / "counts.json", count_summary)
    _write_json(output_dir / "split-check.json", {
        "supplied_split_exact_duplicate_crossings": exact_crossing_count,
        "supplied_split_raw_sha256_duplicate_crossings": exact_raw_crossing_count,
        "supplied_split_decoded_pixel_duplicate_crossings": exact_pixel_crossing_count,
        "supplied_split_perceptual_candidate_crossings": near_crossing_count,
        "proposed_split_component_crossings": 0,
        "proposed_split_status": "PROVISIONAL_REVIEW_REQUIRED_NOT_FROZEN",
        "patient_independence": "unverified",
        "near_duplicate_threshold": near_hamming_threshold,
    })
    config = {
        "tool_version": TOOL_VERSION,
        "dataset_id": dataset_id,
        "dataset_version": "Version 2",
        "source_record_url": SOURCE_RECORD_URL,
        "source_license_assertion": SOURCE_LICENSE_ASSERTION,
        "rights_review_status": RIGHTS_REVIEW_STATUS,
        "root": str(root),
        "output_dir": str(output_dir),
        "near_duplicate_algorithm": "dHash-64 on grayscale, EXIF-transposed image; minimum integer hash across identity/90/180/270 rotations and mirrored variants",
        "near_duplicate_hamming_threshold": near_hamming_threshold,
        "decoded_pixel_hash": "EXIF-transposed RGB uint8 bytes prefixed with RGB|width|height|uint8|",
        "split_ratios": dict(zip(PROPOSED_SPLITS, split_ratios)),
        "split_seed": split_seed,
        "split_uses_unreviewed_candidates": True,
        "patient_ids_available": False,
    }
    _write_json(output_dir / "audit-config.json", config)
    _write_json(output_dir / "audit-summary.json", summary)
    summary_md = [
        f"# Dataset audit: {dataset_id}",
        "",
        f"- Status: **{summary['audit_status']}**",
        f"- Source: `{root}` (read-only)",
        f"- Image files: {len(rows)}; expected count: {count_summary['expected_total']}",
        f"- Decoding errors: {summary['decode_error_count']}",
        f"- Extension/content mismatches: {summary['extension_format_mismatch_count']}",
        f"- Exact raw SHA-256 duplicate groups: {len(raw_groups)}; redundant extra copies: {summary['exact_raw_duplicate_extra_copies']}",
        f"- Raw SHA-256 duplicate groups crossing supplied splits: {exact_raw_crossing_count}",
        f"- Decoded-pixel exact duplicate groups crossing supplied splits: {exact_pixel_crossing_count}",
        f"- Perceptual duplicate candidates (dHash threshold {near_hamming_threshold}/64): {len(near_pairs)}; cross-split candidates: {near_crossing_count}",
        f"- Patient-level independence: **unverified** (no validated patient groups in the local folder)",
        f"- Proposed split: **provisional, review required, not frozen**; ratios {summary['proposed_split']['ratios']}, seed {split_seed}",
        f"- Source image-tree SHA-256: `{summary['source_image_tree_sha256']}`",
        "",
        "Near-duplicate matches are candidates requiring manual review. The proposed split conservatively groups all exact matches and perceptual candidates; it is not an approved final evaluation split.",
    ]
    (output_dir / "audit-summary.md").write_text("\n".join(summary_md) + "\n", encoding="utf-8")

    checksum_lines = []
    for path in sorted(output_dir.iterdir(), key=lambda item: item.name):
        if path.is_file() and path.name != "report-checksums.sha256":
            checksum_lines.append(f"{_sha256_file(path)}  {path.name}")
    (output_dir / "report-checksums.sha256").write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")
    return summary


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="Read-only dataset root, e.g. $env:NEUROANVESHA_DATA_ROOT")
    parser.add_argument("--output-dir", required=True, type=Path, help="New report directory outside the Git repository")
    parser.add_argument("--dataset-id", default="nickparvar-brain-tumor-mri-v2")
    parser.add_argument("--near-hamming-threshold", type=int, default=5, help="64-bit dHash candidate radius; default 5")
    parser.add_argument("--split-seed", type=int, default=20261030)
    parser.add_argument("--split-ratios", type=float, nargs=3, metavar=("TRAIN", "VALIDATION", "TEST"), default=(0.70, 0.15, 0.15))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        summary = run_audit(
            root=args.root,
            output_dir=args.output_dir,
            dataset_id=args.dataset_id,
            near_hamming_threshold=args.near_hamming_threshold,
            split_seed=args.split_seed,
            split_ratios=tuple(args.split_ratios),
        )
    except (AuditError, OSError) as exc:
        print(f"AUDIT_ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({
        "audit_status": summary["audit_status"],
        "proposed_split": summary["proposed_split"]["status"],
        "image_count": summary["counts"]["observed_total"],
        "exact_duplicate_groups": summary["exact_raw_duplicate_groups"],
        "near_duplicate_candidate_pairs": summary["near_duplicate_candidate_pairs"],
        "patient_independence": summary["patient_grouping"],
    }, indent=2))
    print(f"REPORT_DIRECTORY={args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
