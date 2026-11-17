#!/usr/bin/env python3
"""Create a full-resolution, read-only review package for flagged cross-label pairs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.dataset_audit.generate_provisional_split import SplitError, read_csv, sha256_file


def _safe_image_path(root: Path, relative: str) -> Path:
    path = (root / Path(relative)).resolve(strict=True)
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise SplitError(f"Image path escapes dataset root: {relative}") from exc
    return path


def build(prioritized_dir: Path, audit_dir: Path, dataset_root: Path, decisions_file: Path, output_dir: Path) -> dict:
    prioritized_dir = prioritized_dir.resolve(strict=True)
    audit_dir = audit_dir.resolve(strict=True)
    root = dataset_root.resolve(strict=True)
    decisions_file = decisions_file.resolve(strict=True)
    output = output_dir.resolve(strict=False)
    repo = Path(__file__).resolve().parents[2]
    if output.exists():
        raise SplitError(f"Refusing to overwrite existing output directory: {output}")
    if output == root or output in root.parents or root in output.parents or repo == output or repo in output.parents or output in repo.parents:
        raise SplitError("Review output must be outside the repository and dataset trees.")

    summary = json.loads((prioritized_dir / "pair-concentration-summary.json").read_text(encoding="utf-8"))
    target_ids = set(summary["cross_label_assessment"]["apparent_near_identical_pair_ids"])
    candidates = {row["pair_id"]: row for row in read_csv(prioritized_dir / "cross-label-priority.csv")}
    missing = sorted(target_ids - candidates.keys())
    if missing:
        raise SplitError(f"Prioritized cross-label report is missing flagged pair IDs: {', '.join(missing)}")
    manifest_rows = read_csv(audit_dir / "manifest.csv")
    manifest = {row["sample_id"]: row for row in manifest_rows}
    if len(manifest) != len(manifest_rows):
        raise SplitError("Audit manifest contains duplicate sample IDs")

    pairs = []
    image_cache: dict[str, Image.Image] = {}
    try:
        for pair_id in sorted(target_ids):
            source = candidates[pair_id]
            pair = {"pair_id": pair_id, "sample_id_a": source["sample_id_a"], "sample_id_b": source["sample_id_b"]}
            for side in ("a", "b"):
                sample = pair[f"sample_id_{side}"]
                if sample not in manifest:
                    raise SplitError(f"Pair {pair_id} references unknown audit sample {sample}")
                record = manifest[sample]
                path = _safe_image_path(root, record["relative_path"])
                digest = sha256_file(path)
                if digest != record["file_sha256"]:
                    raise SplitError(f"Current image hash mismatch for {sample}: audit manifest does not match {record['relative_path']}")
                pair[f"path_{side}"] = record["relative_path"]
                pair[f"raw_sha256_{side}"] = digest
                pair[f"original_label_{side}"] = record["original_label"]
                pair[f"canonical_label_{side}"] = record["canonical_label"]
                pair[f"source_width_{side}"] = record["width"]
                pair[f"source_height_{side}"] = record["height"]
                pair[f"decoded_pixel_sha256_{side}"] = record["decoded_pixel_sha256"]
                if sample not in image_cache:
                    with Image.open(path) as source_image:
                        image_cache[sample] = ImageOps.exif_transpose(source_image).convert("RGB")
                if source[f"canonical_label_{side}"] != record["canonical_label"]:
                    raise SplitError(f"Canonical label mismatch for pair {pair_id}, sample {sample}")
            for key in ("dhash_distance", "raw_sha256_equal", "decoded_pixel_sha256_equal", "exact_dihedral_pixel_match",
                        "global_ssim_best_dihedral", "global_ncc_best_dihedral", "recomputed_global_ssim", "recomputed_global_ncc",
                        "recomputed_alignment_transform", "alignment_method", "registration_alignment_quality_score",
                        "image_embedding_similarity", "visual_appearance_assessment", "human_decision_category", "human_event_id",
                        "human_reviewer", "human_reviewed_at_utc", "human_reason"):
                pair[key] = source.get(key, "")
            pair["v2_global_ssim_ncc_validity"] = "INVALID_SOURCE_VALUES; use recomputed_global_ssim/ncc"
            pair["human_adjudication_status"] = "UNADJUDICATED; EXCLUDED_PENDING_REVIEW"
            pairs.append(pair)

        # Keep the validated human events byte-for-byte; this focused review adds no decisions.
        output.mkdir(parents=True, exist_ok=False)
        (output / "human-review-decisions.jsonl").write_bytes(decisions_file.read_bytes())
        fields = list(pairs[0])
        with (output / "cross-label-review.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader(); writer.writerows(pairs)

        quarantine: dict[str, dict[str, set[str]]] = {}
        for pair in pairs:
            for side in ("a", "b"):
                sample = pair[f"sample_id_{side}"]
                item = quarantine.setdefault(sample, {"pair_ids": set(), "labels": set()})
                item["pair_ids"].add(pair["pair_id"])
                item["labels"].add(pair[f"canonical_label_{side}"])
        quarantine_rows = []
        for sample, item in sorted(quarantine.items()):
            quarantine_rows.append({"sample_id": sample,
                "quarantine_reason": "unadjudicated_cross_label_near_identical_visual_candidate",
                "source_pair_ids": ";".join(sorted(item["pair_ids"])),
                "canonical_labels_in_source_pairs": ";".join(sorted(item["labels"])),
                "status": "EXCLUDED_PENDING_INDEPENDENT_REVIEW"})
        with (output / "quarantine.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(quarantine_rows[0]))
            writer.writeheader(); writer.writerows(quarantine_rows)

        font = ImageFont.load_default()
        for pair in pairs:
            left, right = image_cache[pair["sample_id_a"]], image_cache[pair["sample_id_b"]]
            gap, margin, header = 24, 16, 104
            width = margin * 2 + left.width + gap + right.width
            height = margin * 2 + header + max(left.height, right.height)
            canvas = Image.new("RGB", (width, height), "white")
            draw = ImageDraw.Draw(canvas)
            draw.text((margin, margin), f"{pair['pair_id']}  |  {pair['sample_id_a']} [{pair['canonical_label_a']}]  <->  {pair['sample_id_b']} [{pair['canonical_label_b']}]", fill="black", font=font)
            draw.text((margin, margin + 22), f"dHash={pair['dhash_distance']}  recomputed SSIM={float(pair['recomputed_global_ssim']):.6f}  NCC={float(pair['recomputed_global_ncc']):.6f}", fill="black", font=font)
            draw.text((margin, margin + 44), f"A: {pair['path_a']}", fill="black", font=font)
            draw.text((margin, margin + 62), f"B: {pair['path_b']}", fill="black", font=font)
            x_left, y_images = margin, margin + header
            x_right = margin + left.width + gap
            canvas.paste(left, (x_left, y_images))
            canvas.paste(right, (x_right, y_images))
            canvas.save(output / f"{pair['pair_id']}.png", format="PNG", optimize=True)
            canvas.close()
        for image in image_cache.values():
            image.close()
        image_cache.clear()

        report = {"status": "REVIEW_PACKAGE_ONLY; NO_PAIR_ADJUDICATED", "pair_count": len(pairs),
                  "unique_sample_count": len(quarantine), "quarantined_sample_count": len(quarantine_rows),
                  "quarantine_semantics": "All endpoints of the 19 visually flagged pairs are excluded pending review; this does not assert duplication, distinctness, or label error.",
                  "patient_level_independence": "UNVERIFIED", "audit_manifest_sha256": sha256_file(audit_dir / "manifest.csv"),
                  "prioritized_cross_label_csv_sha256": sha256_file(prioritized_dir / "cross-label-priority.csv"),
                  "human_decisions_sha256": sha256_file(decisions_file), "image_representation": "EXIF-transposed RGB lossless PNG composite at original pixel dimensions; source files unchanged",
                  "v2_metric_warning": "Original v2 SSIM/NCC fields are invalid; recomputed scores are provided separately."}
        (output / "review-summary.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        (output / "README.md").write_text(
            "# Focused cross-label candidate review\n\n"
            "This package contains full-resolution, lossless side-by-side renderings for 19 cross-label pairs flagged by visual triage. "
            "It records trusted audit-manifest paths, canonical and original labels, raw and decoded-pixel hashes, and similarity evidence. "
            "The original human decisions are retained byte-for-byte. No pair was adjudicated here.\n\n"
            "All 25 unique sample endpoints are listed in `quarantine.csv` for exclusion from this experimental split pending independent review. "
            "This conservative holdout is not a finding that samples are duplicates or mislabeled. The generator also excludes any members of a confirmed exact-duplicate group that contain one of these samples.\n\n"
            "Open each `PAIR-*.png` at 100% zoom. The source MRI pixels are displayed at original decoded dimensions after EXIF orientation; the source image files were not altered. "
            "The source `global_ssim_best_dihedral` and `global_ncc_best_dihedral` fields from v2 were invalid and are retained for traceability only; use the separately recorded `recomputed_global_ssim` and `recomputed_global_ncc` as descriptive metrics. "
            "Neither metrics nor this visual screen establish patient identity or a diagnosis.\n", encoding="utf-8")
        checksums = []
        for path in sorted(output.iterdir(), key=lambda item: item.name):
            if path.is_file() and path.name != "checksums.sha256":
                checksums.append(f"{sha256_file(path)}  {path.name}")
        (output / "checksums.sha256").write_text("\n".join(checksums) + "\n", encoding="utf-8")
        return report
    finally:
        for image in image_cache.values():
            image.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prioritized-dir", type=Path, required=True)
    parser.add_argument("--audit-dir", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--decisions-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        print(json.dumps(build(args.prioritized_dir, args.audit_dir, args.dataset_root, args.decisions_file, args.output_dir), indent=2))
    except (SplitError, OSError, KeyError, ValueError) as exc:
        parser.exit(2, f"REVIEW_PACKAGE_ERROR: {exc}\n")


if __name__ == "__main__":
    main()
