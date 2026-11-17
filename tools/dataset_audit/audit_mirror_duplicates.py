#!/usr/bin/env python3
"""Audit candidate MRI pairs for horizontal, vertical, and both-axis mirror matches."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

TRANSFORMS = {
    "horizontal_flip": Image.Transpose.FLIP_LEFT_RIGHT,
    "vertical_flip": Image.Transpose.FLIP_TOP_BOTTOM,
    "both_axes_flip": Image.Transpose.ROTATE_180,
    "rotate_90": Image.Transpose.ROTATE_90,
    "rotate_270": Image.Transpose.ROTATE_270,
    "mirror_rotate_90": (Image.Transpose.FLIP_LEFT_RIGHT, Image.Transpose.ROTATE_90),
    "mirror_rotate_270": (Image.Transpose.FLIP_LEFT_RIGHT, Image.Transpose.ROTATE_270),
}


class MirrorAuditError(RuntimeError):
    pass


def _csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _dhash(image: Image.Image) -> int:
    gray = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    pixels = gray.get_flattened_data()
    value = 0
    for y in range(8):
        for x in range(8):
            value = (value << 1) | int(pixels[y * 9 + x] > pixels[y * 9 + x + 1])
    return value


class ImageCache:
    """Small LRU of canonical RGB decoded pixels to bound memory use."""

    def __init__(self, root: Path, capacity: int = 48) -> None:
        self.root, self.capacity = root.resolve(strict=True), capacity
        self.cache: OrderedDict[str, Image.Image] = OrderedDict()

    def get(self, relative: str) -> Image.Image:
        if relative in self.cache:
            self.cache.move_to_end(relative)
            return self.cache[relative]
        path = (self.root / Path(relative)).resolve(strict=True)
        try:
            path.relative_to(self.root)
        except ValueError as exc:
            raise MirrorAuditError(f"Candidate path escapes data root: {relative}") from exc
        with Image.open(path) as original:
            original.load()
            decoded = ImageOps.exif_transpose(original).convert("RGB").copy()
        self.cache[relative] = decoded
        while len(self.cache) > self.capacity:
            _, evicted = self.cache.popitem(last=False)
            evicted.close()
        return decoded

    def close(self) -> None:
        for image in self.cache.values():
            image.close()
        self.cache.clear()


def load_candidates(report_dir: Path) -> tuple[list[dict[str, Any]], dict[str, dict[str, str]]]:
    manifest_rows = _csv(report_dir / "manifest.csv")
    by_id = {row["sample_id"]: row for row in manifest_rows}
    candidates: dict[tuple[str, str], dict[str, Any]] = {}
    conflict_pairs = {
        tuple(sorted(row["sample_ids"].split(",")))
        for row in _csv(report_dir / "label-conflicts.csv")
        if row.get("match_type") == "perceptual_dhash_candidate"
    }

    def add_pair(a_id: str, b_id: str, distance: int | None, source: str) -> None:
        ids = tuple(sorted((a_id, b_id)))
        if ids[0] == ids[1] or ids[0] not in by_id or ids[1] not in by_id:
            return
        a, b = by_id[ids[0]], by_id[ids[1]]
        candidates.setdefault(ids, {
            "sample_id_a": ids[0], "sample_id_b": ids[1],
            "path_a": a["relative_path"], "path_b": b["relative_path"],
            "label_a": a["original_label"], "label_b": b["original_label"],
            "canonical_label_a": a["canonical_label"], "canonical_label_b": b["canonical_label"],
            "split_a": a["split"], "split_b": b["split"],
            "sha256_a": a["file_sha256"], "sha256_b": b["file_sha256"],
            "component_a": a.get("duplicate_component_id", ""), "component_b": b.get("duplicate_component_id", ""),
            "component_id": a.get("duplicate_component_id", "") if a.get("duplicate_component_id") == b.get("duplicate_component_id") else "",
            "source_reports": set(), "source_distance": distance,
            "cross_split": a["split"] != b["split"],
            "label_conflict": ids in conflict_pairs or a["canonical_label"] != b["canonical_label"],
        })
        candidates[ids]["source_reports"].add(source)
        if distance is not None:
            old = candidates[ids]["source_distance"]
            candidates[ids]["source_distance"] = distance if old is None else min(old, distance)

    for row in _csv(report_dir / "near-duplicate-pairs.csv"):
        add_pair(row["sample_id_a"], row["sample_id_b"], int(row["hamming_distance"]), "dhash_candidate")
    for row in _csv(report_dir / "exact-duplicate-groups.csv"):
        if row.get("match_type") != "decoded_pixel_sha256":
            continue
        ids = json.loads(row["sample_ids"])
        for index, left in enumerate(ids):
            for right in ids[index + 1:]:
                add_pair(left, right, None, "decoded_pixel_group")
    result = list(candidates.values())
    for item in result:
        item["source_reports"] = ";".join(sorted(item["source_reports"]))
        item["priority"] = 0 if item["label_conflict"] else 1 if item["cross_split"] else 2
    result.sort(key=lambda row: (row["priority"], not row["cross_split"], row["source_distance"] if row["source_distance"] is not None else -1, row["sample_id_a"], row["sample_id_b"]))
    return result, by_id


def compare_pair(cache: ImageCache, pair: dict[str, Any]) -> list[dict[str, Any]]:
    left, right = cache.get(pair["path_a"]), cache.get(pair["path_b"])
    base_right = ImageOps.exif_transpose(right)
    results = []
    for name, operation in TRANSFORMS.items():
        transformed = base_right
        for step in operation if isinstance(operation, tuple) else (operation,):
            transformed = transformed.transpose(step)
        pixel_exact = left.size == transformed.size and left.tobytes() == transformed.tobytes()
        distance = (_dhash(left) ^ _dhash(transformed)).bit_count()
        results.append({
            **pair,
            "transformation": name,
            "decoded_pixel_exact": pixel_exact,
            "dhash_hamming_distance": distance,
            "dhash_bits": 64,
            "dhash_similarity": round(1.0 - distance / 64, 6),
            "approximate_candidate": not pixel_exact and distance <= 5,
            "classification": "exact_transformed_pixel_match" if pixel_exact else "approximate_perceptual_candidate" if distance <= 5 else "not_mirror_match_by_threshold",
        })
    return results


def run_audit(report_dir: Path, dataset_root: Path, output_dir: Path, limit: int | None = None) -> dict[str, Any]:
    report_dir, dataset_root = report_dir.resolve(strict=True), dataset_root.resolve(strict=True)
    output_dir = output_dir.resolve(strict=False)
    repo = Path(__file__).resolve().parents[2]
    if output_dir == repo or repo in output_dir.parents:
        raise MirrorAuditError("Output must remain outside the repository.")
    if output_dir == dataset_root or output_dir in dataset_root.parents or dataset_root in output_dir.parents:
        raise MirrorAuditError("Output and dataset directories must not contain one another.")
    if output_dir.exists():
        raise MirrorAuditError(f"Refusing to overwrite existing report directory: {output_dir}")
    pairs, manifest = load_candidates(report_dir)
    if limit is not None:
        if limit < 1:
            raise MirrorAuditError("--limit must be positive")
        pairs = pairs[:limit]
    output_dir.mkdir(parents=True, exist_ok=False)
    cache = ImageCache(dataset_root)
    results: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    try:
        for pair in pairs:
            try:
                results.extend(compare_pair(cache, pair))
            except (OSError, ValueError, MirrorAuditError) as exc:
                errors.append({"sample_id_a": pair["sample_id_a"], "sample_id_b": pair["sample_id_b"], "error": f"{type(exc).__name__}: {exc}"})
    finally:
        cache.close()
    fields = ["sample_id_a", "sample_id_b", "path_a", "path_b", "label_a", "label_b", "split_a", "split_b", "sha256_a", "sha256_b", "source_distance", "transformation", "decoded_pixel_exact", "dhash_hamming_distance", "dhash_bits", "dhash_similarity", "approximate_candidate", "classification", "cross_split", "label_conflict", "component_id", "component_a", "component_b", "source_reports"]
    with (output_dir / "mirror-candidates.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore"); writer.writeheader(); writer.writerows(results)
    with (output_dir / "decode-errors.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["sample_id_a", "sample_id_b", "error"]); writer.writeheader(); writer.writerows(errors)

    exact = [r for r in results if r["decoded_pixel_exact"]]
    approximate = [r for r in results if r["approximate_candidate"]]
    component_stats: dict[str, Any] = {}
    summary_input = json.loads((report_dir / "audit-summary.json").read_text(encoding="utf-8"))
    largest_component = summary_input.get("duplicate_component_max_size", 0)
    component_ids = Counter(r["component_id"] for r in results if r["component_id"])
    largest_id = component_ids.most_common(1)[0][0] if component_ids else ""
    for key, records in (("all", results), ("largest_component", [r for r in results if largest_id and r["component_id"] == largest_id])):
        component_stats[key] = {
            "transformation_results": len(records),
            "exact_transformed_pixel_matches": sum(r["decoded_pixel_exact"] for r in records),
            "approximate_candidates_threshold_5": sum(r["approximate_candidate"] for r in records),
            "cross_split_exact_or_approximate": sum(r["cross_split"] and (r["decoded_pixel_exact"] or r["approximate_candidate"]) for r in records),
            "label_conflict_exact_or_approximate": sum(r["label_conflict"] and (r["decoded_pixel_exact"] or r["approximate_candidate"]) for r in records),
        }
    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source_report_dir": str(report_dir), "dataset_root": str(dataset_root),
        "candidate_pair_count": len(pairs), "transformation_comparison_count": len(results),
        "decode_error_pair_count": len(errors), "exact_transformed_pair_count": len({(r['sample_id_a'], r['sample_id_b']) for r in exact}),
        "approximate_pair_count": len({(r['sample_id_a'], r['sample_id_b']) for r in approximate}),
        "exact_transformation_counts": dict(Counter(r["transformation"] for r in exact)),
        "approximate_transformation_counts": dict(Counter(r["transformation"] for r in approximate)),
        "cross_split_exact_pairs": len({(r['sample_id_a'], r['sample_id_b']) for r in exact if r["cross_split"]}),
        "cross_split_approximate_pairs": len({(r['sample_id_a'], r['sample_id_b']) for r in approximate if r["cross_split"]}),
        "label_conflict_exact_pairs": len({(r['sample_id_a'], r['sample_id_b']) for r in exact if r["label_conflict"]}),
        "label_conflict_approximate_pairs": len({(r['sample_id_a'], r['sample_id_b']) for r in approximate if r["label_conflict"]}),
        "per_transformation_findings": component_stats,
        "largest_component_id": largest_id,
        "largest_component_size_from_original_audit": largest_component,
        "largest_component_note": "Mirror pair counts measure candidate edges within the original component, not independent patient groups or a frozen duplicate group.",
        "approximate_measure": "64-bit difference hash Hamming similarity: 1 - distance/64 on grayscale 9x8 dHash; candidate threshold distance <= 5. Perceptual candidates require human review.",
        "exact_measure": "EXIF-transposed RGB decoded pixel byte equality after applying the named flip to image B; image dimensions must match.",
    }
    (output_dir / "mirror-summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (output_dir / "mirror-summary.md").write_text("# Mirror transformation audit\n\n" + "\n".join(f"- **{key}:** {value}" for key, value in summary.items()) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", required=True, type=Path)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args(argv)
    try:
        summary = run_audit(args.report_dir, args.dataset_root, args.output_dir, args.limit)
    except (MirrorAuditError, OSError, KeyError, ValueError) as exc:
        print(f"MIRROR_AUDIT_ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
