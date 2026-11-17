#!/usr/bin/env python3
"""Evidence-first triage of residual approximate MRI pairs; never freezes a split."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import subprocess
import sys
from collections import Counter, OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import PIL
import numpy as np
from PIL import Image, ImageOps

from tools.dataset_audit.audit_mirror_duplicates import ImageCache as MirrorImageCache, compare_pair
from tools.dataset_audit.generate_provisional_split import _load_decisions, read_csv, sha256_file


TOOL_VERSION = "0.1.0"
OUTCOMES = ("HIGH_CONFIDENCE_DUPLICATE", "LIKELY_DISTINCT", "NEEDS_REVIEW")
TRANSFORMS = (
    ("identity", None),
    ("rotate_90", Image.Transpose.ROTATE_90),
    ("rotate_180", Image.Transpose.ROTATE_180),
    ("rotate_270", Image.Transpose.ROTATE_270),
    ("mirror_identity", "mirror"),
    ("mirror_rotate_90", ("mirror", Image.Transpose.ROTATE_90)),
    ("mirror_rotate_180", ("mirror", Image.Transpose.ROTATE_180)),
    ("mirror_rotate_270", ("mirror", Image.Transpose.ROTATE_270)),
)
THUMBNAIL_SIZE = 96


class TriageError(RuntimeError):
    pass


def _within(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def _resolve_source_path(root: Path, relative: str) -> Path:
    candidate = (root / Path(relative)).resolve(strict=True)
    if not _within(candidate, root):
        raise TriageError(f"Manifest path escapes dataset root: {relative}")
    return candidate


def _transform(image: Image.Image, transform_name: str) -> Image.Image:
    value = next((item for name, item in TRANSFORMS if name == transform_name), None)
    if transform_name != "identity" and value is None:
        raise ValueError(f"Unknown transform: {transform_name}")
    output = image.copy()
    if value == "mirror":
        return ImageOps.mirror(output)
    if isinstance(value, tuple):
        output = ImageOps.mirror(output)
        return output.transpose(value[1])
    if value is not None:
        return output.transpose(value)
    return output


def _fit_thumbnail(path: Path) -> Image.Image:
    with Image.open(path) as opened:
        image = ImageOps.exif_transpose(opened).convert("L")
        image.thumbnail((THUMBNAIL_SIZE, THUMBNAIL_SIZE), Image.Resampling.LANCZOS)
        canvas = Image.new("L", (THUMBNAIL_SIZE, THUMBNAIL_SIZE), 0)
        canvas.paste(image, ((THUMBNAIL_SIZE - image.width) // 2, (THUMBNAIL_SIZE - image.height) // 2))
        return canvas


def _global_ssim(left: Image.Image, right: Image.Image) -> tuple[float, float]:
    """Return global SSIM and global normalized cross-correlation for aligned thumbnails."""
    a = np.asarray(left.convert("L"), dtype=np.float64)
    b = np.asarray(right.convert("L"), dtype=np.float64)
    mean_a, mean_b = float(a.mean()), float(b.mean())
    delta_a, delta_b = a - mean_a, b - mean_b
    var_a, var_b = float(np.mean(delta_a * delta_a)), float(np.mean(delta_b * delta_b))
    covariance = float(np.mean(delta_a * delta_b))
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    denominator = (mean_a * mean_a + mean_b * mean_b + c1) * (var_a + var_b + c2)
    ssim = ((2 * mean_a * mean_b + c1) * (2 * covariance + c2) / denominator) if denominator else 1.0
    ncc_denominator = (max(var_a, 0) * max(var_b, 0)) ** 0.5
    ncc = covariance / ncc_denominator if ncc_denominator else (1.0 if mean_a == mean_b else 0.0)
    return float(np.clip(ssim, -1.0, 1.0)), float(np.clip(ncc, -1.0, 1.0))


class FeatureCache:
    """Cache verified source hashes and exact transformed-pixel signatures per sample."""

    def __init__(self, root: Path, manifest: dict[str, dict[str, str]], cache_size: int = 256):
        self.root = root
        self.manifest = manifest
        self.cache_size = cache_size
        self.features: dict[str, dict[str, Any]] = {}
        self.thumbnails: OrderedDict[str, Image.Image] = OrderedDict()
        self.errors: list[dict[str, str]] = []

    def get(self, sample_id: str) -> dict[str, Any]:
        if sample_id in self.features:
            return self.features[sample_id]
        row = self.manifest.get(sample_id)
        if row is None:
            result = {"error": f"Sample ID missing from audit manifest: {sample_id}"}
            self.features[sample_id] = result
            self.errors.append({"sample_id": sample_id, "error": result["error"]})
            return result
        try:
            path = _resolve_source_path(self.root, row["relative_path"])
            with Image.open(path) as source:
                source.load()
                image = ImageOps.exif_transpose(source).convert("RGB")
                width, height = image.size
                pixel_digest = hashlib.sha256()
                pixel_digest.update(f"RGB|{width}|{height}|uint8|".encode("ascii"))
                pixel_digest.update(image.tobytes())
                decoded_sha = pixel_digest.hexdigest()
            raw_sha = sha256_file(path)
            integrity_changed = raw_sha != row.get("file_sha256") or decoded_sha != row.get("decoded_pixel_sha256")
            result = {
                "path": path, "relative_path": row["relative_path"], "file_sha256": raw_sha,
                "decoded_pixel_sha256": decoded_sha,
                "width": width, "height": height, "aspect_ratio": round(width / height, 8) if height else None,
                "audit_integrity_changed": integrity_changed, "error": "",
            }
        except Exception as exc:
            result = {"path": None, "relative_path": row.get("relative_path", ""), "error": f"{type(exc).__name__}: {exc}"}
            self.errors.append({"sample_id": sample_id, "error": result["error"]})
        self.features[sample_id] = result
        return result

    def thumbnail(self, sample_id: str) -> Image.Image:
        if sample_id in self.thumbnails:
            self.thumbnails.move_to_end(sample_id)
            return self.thumbnails[sample_id]
        feature = self.get(sample_id)
        if feature.get("error"):
            raise OSError(feature["error"])
        thumb = _fit_thumbnail(feature["path"])
        self.thumbnails[sample_id] = thumb
        if len(self.thumbnails) > self.cache_size:
            self.thumbnails.popitem(last=False)
        return thumb


def _event_for_pair(decision_info: dict[str, Any], pair: tuple[str, str]) -> tuple[str, dict[str, Any] | None]:
    effective = decision_info["effective"].get(pair)
    if effective is None:
        return "", None
    category = effective["decision_category"]
    matching = [event for event in effective["events"] if event["decision_category"] == category]
    return category, (matching[-1] if matching else effective["events"][-1])


def _classify(row: dict[str, Any], human_category: str, evidence: list[str]) -> tuple[str, str, str]:
    if row.get("error_a") or row.get("error_b"):
        return "NEEDS_REVIEW", "LOW", "Image missing or unreadable; pair evidence is incomplete."
    if row.get("audit_integrity_changed"):
        return "NEEDS_REVIEW", "LOW", "Current source bytes/pixels differ from the audit manifest."
    exact_evidence = bool(evidence)
    if exact_evidence:
        if human_category == "visually_similar_distinct":
            return "NEEDS_REVIEW", "CONFLICT", "Exact pixel evidence conflicts with the human distinct adjudication."
        return "HIGH_CONFIDENCE_DUPLICATE", "HIGH", "; ".join(evidence)
    if human_category in {"confirmed_identical", "confirmed_transformed_copy"}:
        return "HIGH_CONFIDENCE_DUPLICATE", "HUMAN_CONFIRMED", f"Human review: {human_category}."
    if human_category == "visually_similar_distinct":
        return "LIKELY_DISTINCT", "HUMAN_REVIEW", "Existing human decision marks this exact pair visually similar but distinct."
    if human_category == "uncertain_manual_review":
        return "NEEDS_REVIEW", "LOW", "Existing human decision is uncertain; retain for further review."
    return "NEEDS_REVIEW", "LOW", "Similarity scores are screening evidence only and do not establish identity or distinctness."


def _csv_write(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _validation_examples(audit: Path, mirror_dir: Path | None, manifest: dict[str, dict[str, str]], cache: FeatureCache,
                        mirror_cache: MirrorImageCache, triage_rows: list[dict[str, Any]], decision_info: dict[str, Any]) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    triaged = {tuple(sorted((row["sample_id_a"], row["sample_id_b"]))): row for row in triage_rows}

    def add(example_type: str, ids: tuple[str, str], passed: bool, basis: str, reason: str,
            transform: str = "", event: dict[str, Any] | None = None) -> None:
        a, b = ids
        ra, rb = manifest[a], manifest[b]
        row = triaged.get(tuple(sorted(ids)), {})
        examples.append({
            "example_type": example_type, "sample_id_a": a, "sample_id_b": b,
            "path_a": ra["relative_path"], "path_b": rb["relative_path"],
            "canonical_label_a": ra.get("canonical_label", ""), "canonical_label_b": rb.get("canonical_label", ""),
            "validation_basis": basis, "validation_passed": passed,
            "expected_rule_outcome": "HIGH_CONFIDENCE_DUPLICATE" if "exact" in example_type else row.get("outcome", "NEEDS_REVIEW"),
            "observed_triage_outcome": row.get("outcome", "NOT_IN_RESIDUAL_CANDIDATES"),
            "transformation": transform,
            "human_decision_category": event.get("decision_category", "") if event else "",
            "human_reviewer": event.get("reviewer", "") if event else "",
            "human_reason": event.get("reason", "") if event else "",
            "reason": reason,
        })

    duplicate_groups = read_csv(audit / "exact-duplicate-groups.csv")
    for match_type, expected_feature, example_type in (
        ("raw_file_sha256", "file_sha256", "known_raw_exact_copy"),
        ("decoded_pixel_sha256", "decoded_pixel_sha256", "known_decoded_pixel_exact_copy"),
    ):
        found = False
        for group in duplicate_groups:
            if group.get("match_type") != match_type:
                continue
            ids = json.loads(group["sample_ids"])
            for index, left in enumerate(ids):
                for right in ids[index + 1:]:
                    if left not in manifest or right not in manifest:
                        continue
                    fa, fb = cache.get(left), cache.get(right)
                    passed = not fa.get("error") and not fb.get("error") and not fa.get("audit_integrity_changed") and not fb.get("audit_integrity_changed") and fa.get(expected_feature) == fb.get(expected_feature)
                    add(example_type, (left, right), passed, f"Existing audit {match_type} group, rechecked against current files.", f"Current {expected_feature} equality={passed}.")
                    found = True
                    break
                if found:
                    break
            if found:
                break

    if mirror_dir:
        mirror_path = mirror_dir / "mirror-candidates.csv"
        if mirror_path.is_file():
            for candidate in read_csv(mirror_path):
                if candidate.get("decoded_pixel_exact", "").casefold() != "true":
                    continue
                a, b = candidate["sample_id_a"], candidate["sample_id_b"]
                if a not in manifest or b not in manifest:
                    continue
                comparisons = compare_pair(mirror_cache, candidate)
                match = next((item for item in comparisons if item["decoded_pixel_exact"]), None)
                fa, fb = cache.get(a), cache.get(b)
                passed = match is not None and not fa.get("error") and not fb.get("error") and not fa.get("audit_integrity_changed") and not fb.get("audit_integrity_changed")
                add("known_transformed_exact_copy", (a, b), passed, "Existing mirror-audit exact transformed match, recomputed on current files.",
                    f"Current exact transformed pixel comparison={passed}.", match["transformation"] if match else "")
                break

    distinct_pair = next((pair for pair, result in sorted(decision_info["effective"].items())
                          if result["decision_category"] == "visually_similar_distinct" and pair in triaged), None)
    if distinct_pair:
        row = triaged[distinct_pair]
        event_category, event = _event_for_pair(decision_info, distinct_pair)
        passed = row["outcome"] == "LIKELY_DISTINCT" and event_category == "visually_similar_distinct"
        add("human_reviewed_distinct_pair", distinct_pair, passed, "Existing validated human decision_category; not an independent automated label.", row["reason"], event=event)

    ambiguous = next((row for row in triage_rows if row["outcome"] == "NEEDS_REVIEW" and not row["image_error_a"] and not row["image_error_b"]), None)
    if ambiguous:
        ids = (ambiguous["sample_id_a"], ambiguous["sample_id_b"])
        add("ambiguous_pair_retained_for_review", ids, ambiguous["outcome"] == "NEEDS_REVIEW",
            "No independent identity/distinctness ground truth; conservative routing rule.", ambiguous["reason"])
    return examples


def _git_commit(repo: Path) -> str | None:
    try:
        run = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True)
        return run.stdout.strip() or None
    except (OSError, subprocess.CalledProcessError):
        return None


def triage(
    dataset_root: Path,
    audit_dir: Path,
    proposal_dir: Path,
    review_dir: Path,
    output_dir: Path,
    mirror_dir: Path | None = None,
) -> dict[str, Any]:
    root = dataset_root.resolve(strict=True)
    audit = audit_dir.resolve(strict=True)
    proposal = proposal_dir.resolve(strict=True)
    review = review_dir.resolve(strict=True)
    mirror = mirror_dir.resolve(strict=True) if mirror_dir else None
    output = output_dir.resolve(strict=False)
    repo = Path(__file__).resolve().parents[2]
    if output.exists():
        raise TriageError(f"Refusing to overwrite existing output directory: {output}")
    if _within(output, repo) or _within(root, output) or _within(output, root):
        raise TriageError("Output must be outside both the repository and dataset tree.")
    sources = (audit, proposal, review) + ((mirror,) if mirror else ())
    if any(_within(output, source) or _within(source, output) for source in sources):
        raise TriageError("Output directory must not contain or be inside an existing audit, proposal, or review package.")

    manifest_rows = read_csv(audit / "manifest.csv")
    manifest = {row["sample_id"]: row for row in manifest_rows}
    if len(manifest) != len(manifest_rows):
        raise TriageError("Audit manifest contains duplicate sample IDs.")
    residual_rows = read_csv(proposal / "residual-approximate-crossings.csv")
    pairs = {}
    for line, item in enumerate(residual_rows, 2):
        pair = tuple(sorted((item["sample_id_a"], item["sample_id_b"])))
        if pair[0] == pair[1]:
            raise TriageError(f"Residual row {line} contains a self-pair: {pair[0]}")
        if pair in pairs:
            raise TriageError(f"Residual report contains duplicate unordered pair on row {line}: {pair}")
        pairs[pair] = item

    decision_path = review / "decisions.jsonl"
    queue_path = review / "review-priority.csv"
    decision_info = _load_decisions(decision_path, queue_path, manifest)
    queue_keys = {tuple(sorted((item["sample_id_a"], item["sample_id_b"]))) for item in read_csv(queue_path)}
    cache = FeatureCache(root, manifest)
    mirror_cache = MirrorImageCache(root, capacity=48)
    triage_rows: list[dict[str, Any]] = []
    for pair in sorted(pairs):
        source = pairs[pair]
        sample_a, sample_b = source["sample_id_a"], source["sample_id_b"]
        fa, fb = FeatureCache.get(cache, sample_a), FeatureCache.get(cache, sample_b)
        event_category, human_event = _event_for_pair(decision_info, pair)
        errors = [fa.get("error", ""), fb.get("error", "")]
        audit_integrity_changed = bool(fa.get("audit_integrity_changed") or fb.get("audit_integrity_changed"))
        raw_equal = bool(not any(errors) and fa["file_sha256"] == fb["file_sha256"])
        pixels_equal = bool(not any(errors) and fa["decoded_pixel_sha256"] == fb["decoded_pixel_sha256"])
        transformed_equal = False
        exact_transform_name = ""
        transform_error = ""
        if not any(errors) and not pixels_equal:
            try:
                comparisons = compare_pair(mirror_cache, source)
                exact_matches = [item for item in comparisons if item["decoded_pixel_exact"]]
                if exact_matches:
                    transformed_equal = True
                    exact_transform_name = exact_matches[0]["transformation"]
            except Exception as exc:
                transform_error = f"{type(exc).__name__}: {exc}"
        evidence = []
        if raw_equal:
            evidence.append("Current raw-file SHA-256 equality")
        if pixels_equal and not raw_equal:
            evidence.append("Current decoded RGB pixel SHA-256 equality")
        if transformed_equal and not pixels_equal:
            evidence.append("Exact RGB pixel equality after rotation/reflection canonicalization")
        phash_distance = int(source["hamming_distance"])
        ssim = ncc = None
        alignment_transform = "unavailable"
        alignment_error = ""
        if not any(errors):
            try:
                thumb_a, thumb_b = cache.thumbnail(sample_a), cache.thumbnail(sample_b)
                ssim, ncc, alignment_transform = _aligned_similarity_from_thumbnails(thumb_a, thumb_b)
            except Exception as exc:
                alignment_error = f"{type(exc).__name__}: {exc}"
        outcome, confidence, reason = _classify({"error_a": errors[0] if errors else "", "error_b": (errors[1] if len(errors) > 1 else "") or transform_error, "audit_integrity_changed": audit_integrity_changed}, event_category, evidence)
        label_a = manifest.get(sample_a, {}).get("canonical_label", source.get("label_a", ""))
        label_b = manifest.get(sample_b, {}).get("canonical_label", source.get("label_b", ""))
        conflict = bool(label_a and label_b and label_a != label_b)
        if conflict and outcome == "HIGH_CONFIDENCE_DUPLICATE":
            reason += " LABEL_CONFLICT: canonical classes differ; quarantine pending label review."
        if outcome == "NEEDS_REVIEW" and event_category == "":
            reason = "No high-confidence identity evidence; similarity scores do not prove distinctness."
        triage_rows.append({
            "sample_id_a": sample_a, "sample_id_b": sample_b,
            "path_a": source["path_a"], "path_b": source["path_b"],
            "canonical_label_a": label_a, "canonical_label_b": label_b,
            "proposed_split_a": source["proposed_split_a"], "proposed_split_b": source["proposed_split_b"],
            "raw_sha256_equal": raw_equal, "decoded_pixel_sha256_equal": pixels_equal,
            "raw_sha256_a": fa.get("file_sha256", ""), "raw_sha256_b": fb.get("file_sha256", ""),
            "decoded_pixel_sha256_a": fa.get("decoded_pixel_sha256", ""), "decoded_pixel_sha256_b": fb.get("decoded_pixel_sha256", ""),
            "exact_dihedral_pixel_match": transformed_equal, "dhash_distance": phash_distance,
            "exact_transform_name": exact_transform_name,
            "width_a": fa.get("width", ""), "height_a": fa.get("height", ""), "aspect_ratio_a": fa.get("aspect_ratio", ""),
            "width_b": fb.get("width", ""), "height_b": fb.get("height", ""), "aspect_ratio_b": fb.get("aspect_ratio", ""),
            "global_ssim_best_dihedral": round(ssim, 6) if ssim is not None else "",
            "global_ncc_best_dihedral": round(ncc, 6) if ncc is not None else "",
            "registration_alignment_quality_score": round(ssim, 6) if ssim is not None else "",
            "alignment_transform": alignment_transform, "alignment_method": "EXIF-transposed grayscale; aspect-preserving 96x96 letterbox; best of 8 rotations/reflections; no deformable registration",
            "image_embedding_similarity": "NOT_AVAILABLE_NO_EXISTING_EMBEDDING_MODEL",
            "human_decision_category": event_category,
            "human_event_id": human_event.get("event_id", "") if human_event else "",
            "human_reviewer": human_event.get("reviewer", "") if human_event else "",
            "human_reviewed_at_utc": human_event.get("reviewed_at_utc", "") if human_event else "",
            "human_reason": human_event.get("reason", "") if human_event else "",
            "review_queue_member": pair in queue_keys,
            "label_conflict": conflict, "source_manifest_mismatch": audit_integrity_changed,
            "outcome": outcome, "confidence": confidence, "reason": reason,
            "image_error_a": fa.get("error", ""), "image_error_b": fb.get("error", ""),
            "transformation_check_error": transform_error,
            "alignment_error": alignment_error,
        })
    validation_examples = _validation_examples(audit, mirror, manifest, cache, mirror_cache, triage_rows, decision_info)
    mirror_cache.close()

    fields = list(triage_rows[0]) if triage_rows else ["sample_id_a", "sample_id_b", "outcome", "confidence", "reason"]
    high = [row for row in triage_rows if row["outcome"] == "HIGH_CONFIDENCE_DUPLICATE"]
    distinct = [row for row in triage_rows if row["outcome"] == "LIKELY_DISTINCT"]
    manual = [row for row in triage_rows if row["outcome"] == "NEEDS_REVIEW"]
    conflict_rows = [row for row in triage_rows if row["label_conflict"]]
    errors = [row for row in triage_rows if row["image_error_a"] or row["image_error_b"] or row["transformation_check_error"] or row["alignment_error"]]
    output.mkdir(parents=True, exist_ok=False)
    (output / "human-decisions.jsonl").write_bytes(decision_path.read_bytes())
    _csv_write(output / "automated-triage.csv", triage_rows, fields)
    _csv_write(output / "high-confidence-duplicates.csv", high, fields)
    _csv_write(output / "likely-distinct.csv", distinct, fields)
    _csv_write(output / "needs-manual-review.csv", manual, fields)
    _csv_write(output / "label-conflicts.csv", conflict_rows, fields)
    _csv_write(output / "triage-errors.csv", errors, fields)
    validation_fields = list(validation_examples[0]) if validation_examples else ["example_type", "sample_id_a", "sample_id_b", "validation_basis", "validation_passed", "reason"]
    _csv_write(output / "validation-examples.csv", validation_examples, validation_fields)

    audit_config = json.loads((audit / "audit-config.json").read_text(encoding="utf-8")) if (audit / "audit-config.json").exists() else {}
    summary = {
        "status": "TRIAGE_ONLY_SPLIT_NOT_FROZEN", "patient_level_independence": "UNVERIFIED",
        "dataset_id": audit_config.get("dataset_id", "UNKNOWN"), "dataset_version": audit_config.get("dataset_version", "UNKNOWN"),
        "candidate_pair_count": len(pairs), "unique_candidate_pair_count": len(pairs),
        "high_confidence_duplicate_count": len(high), "likely_distinct_count": len(distinct),
        "needs_manual_review_count": len(manual), "cross_label_candidate_count": len(conflict_rows),
        "confirmed_duplicate_label_conflict_count": sum(row["label_conflict"] and row["outcome"] == "HIGH_CONFIDENCE_DUPLICATE" for row in triage_rows),
        "image_error_pair_count": sum(bool(row["image_error_a"] or row["image_error_b"]) for row in triage_rows),
        "transformation_check_error_pair_count": sum(bool(row["transformation_check_error"]) for row in triage_rows),
        "alignment_error_pair_count": sum(bool(row["alignment_error"]) for row in triage_rows),
        "source_manifest_mismatch_pair_count": sum(row["source_manifest_mismatch"] for row in triage_rows),
        "existing_human_decision_event_count": decision_info["record_count"],
        "human_decision_counts_by_category": decision_info["counts"],
        "retained_human_decisions_file": "human-decisions.jsonl",
        "retained_human_decisions_sha256": sha256_file(output / "human-decisions.jsonl"),
        "decision_semantics": {
            "high_confidence_duplicate": "Current exact raw/pixel/dihedral pixel identity, or an accepted human confirmed duplicate decision; conflicting exact evidence and human distinct decisions are sent to review.",
            "likely_distinct": "Only an existing validated visually_similar_distinct decision, absent contradictory exact pixel evidence.",
            "needs_review": "All other pairs, including uncertain decisions, unreadable images, and stale manifest inputs.",
            "soft_scores_used_as_automatic_classification_thresholds": False,
        },
        "validation": {
            "exact_identity_positive_examples": sum(row["raw_sha256_equal"] or row["decoded_pixel_sha256_equal"] for row in triage_rows),
            "exact_transformed_pixel_examples": sum(row["exact_dihedral_pixel_match"] and not row["decoded_pixel_sha256_equal"] for row in triage_rows),
            "existing_human_distinct_examples": sum(row["human_decision_category"] == "visually_similar_distinct" for row in triage_rows),
            "ambiguous_examples_retained_for_review": sum(row["outcome"] == "NEEDS_REVIEW" for row in triage_rows),
            "precision_recall_reported": False,
            "precision_recall_reason": "No independent, representative ground-truth labels exist for all candidate pairs; exact-equality examples validate rule execution, not general triage accuracy.",
            "real_data_examples": {"count": len(validation_examples), "passed": sum(bool(row["validation_passed"]) for row in validation_examples),
                                   "types": dict(Counter(row["example_type"] for row in validation_examples))},
        },
        "methods": {
            "candidate_generation": "Existing proposal residual-approximate-crossings.csv; all rows analyzed.",
            "dhash_distance": "Existing audit candidate value (64-bit dihedral-min dHash; candidate threshold was set by the source audit). Not used alone to classify.",
            "ssim": "Global SSIM formula using NumPy float64 pixel moments on EXIF-transposed grayscale thumbnails after aspect-preserving fit; report maximum over 8 relative rotations/reflections. Diagnostic only; no threshold applied.",
            "alignment_quality": "Best-dihedral global SSIM and NCC plus selected orientation; no translation, affine, or deformable registration is available in installed dependencies.",
            "transformed_copy_check": "Current decoded RGB byte equality under the existing mirror auditor's seven non-identity flips/rotations; decoded-pixel hash handles identity orientation.",
            "embeddings": "Not computed; no existing embedding model/runtime is installed and no dependency/model was downloaded.",
            "patient_identity": "Not inferred from image similarity.",
        },
        "reproducibility": {
            "tool_version": TOOL_VERSION, "git_commit": _git_commit(repo),
            "python_version": platform.python_version(), "pillow_version": PIL.__version__, "numpy_version": np.__version__,
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "audit_manifest_sha256": sha256_file(audit / "manifest.csv"),
            "proposal_residual_pairs_sha256": sha256_file(proposal / "residual-approximate-crossings.csv"),
            "review_queue_sha256": sha256_file(queue_path), "decision_file_sha256": sha256_file(decision_path),
            "mirror_report_dir": str(mirror) if mirror else None,
            "mirror_candidates_sha256": sha256_file(mirror / "mirror-candidates.csv") if mirror and (mirror / "mirror-candidates.csv").is_file() else None,
        },
    }
    (output / "triage-summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    readme = _render_readme(summary)
    (output / "README.md").write_text(readme, encoding="utf-8")
    checksums = []
    for path in sorted(output.iterdir(), key=lambda item: item.name):
        if path.is_file() and path.name != "checksums.sha256":
            checksums.append(f"{sha256_file(path)}  {path.name}")
    (output / "checksums.sha256").write_text("\n".join(checksums) + "\n", encoding="utf-8")
    return summary


def _aligned_similarity_from_thumbnails(left: Image.Image, right: Image.Image) -> tuple[float, float, str]:
    best: tuple[float, float, str] | None = None
    for name, _ in TRANSFORMS:
        scores = _global_ssim(left, _transform(right, name))
        item = (scores[0], scores[1], name)
        if best is None or item[0] > best[0]:
            best = item
    assert best is not None
    return best


def _render_readme(summary: dict[str, Any]) -> str:
    return f"""# Automated residual-pair triage

Status: **triage evidence only; split remains provisional and not frozen**.

Analyzed {summary['candidate_pair_count']} unique residual cross-split candidate pairs. Results are in `automated-triage.csv` and partitioned into `high-confidence-duplicates.csv`, `likely-distinct.csv`, and `needs-manual-review.csv`. `label-conflicts.csv` lists cross-label candidate pairs; only the summary's `confirmed_duplicate_label_conflict_count` counts evidence-backed duplicate conflicts. `validation-examples.csv` records real exact-group, transformed-copy, human-distinct, and ambiguous examples when available. Image read and comparison errors are also listed separately. No candidate is omitted from the master triage table.

## Methods and decision rules

- Raw file SHA-256 and decoded RGB pixel SHA-256 are recomputed from the current dataset files and compared with one another. Current values are checked against the audit manifest; stale or changed sources are routed to manual review.
- Exact transformed-copy evidence reuses the mirror auditor's current-image byte comparisons under all seven non-identity rotations/reflections; the existing decoded-pixel hash covers identity orientation. Equality is strong evidence of pixel-identical transformed copies.
- The dHash distance comes from the existing audit's 64-bit dihedral-minimum hash report. The source audit's Hamming radius of 5 selected candidate pairs; that radius is not used as an outcome threshold.
- Global SSIM and normalized cross-correlation (NCC) are calculated with NumPy float64 moments after EXIF transpose, aspect-preserving grayscale thumbnail fit, and testing eight relative rotations/reflections. These scores are descriptive only; no arbitrary SSIM/NCC threshold classifies a pair. This is discrete orientation/scale alignment, not translational, affine, or deformable medical-image registration.
- Image embeddings were unavailable because no embedding model/runtime was already installed. No model was downloaded and no dependency was installed.
- `HIGH_CONFIDENCE_DUPLICATE` requires exact raw/pixel/dihedral pixel evidence or a validated human confirmed-duplicate decision. Cross-class cases are flagged as label conflicts.
- `LIKELY_DISTINCT` is used only for the exact pair with an existing validated `visually_similar_distinct` decision and no contradictory exact-pixel evidence.
- All other candidates remain `NEEDS_REVIEW`; low similarity is never treated as proof of distinctness. Human uncertain decisions remain in manual review. Original human event ID, reviewer, timestamp, and reason are retained in the master CSV.

## Validation and limits

The repository's synthetic unit tests exercise exact copies, transformed copies, a human-distinct event, ambiguous pairs, conflicting labels, unreadable images, and deterministic output. `validation-examples.csv` separately rechecks existing exact groups and transformed matches against current files and includes the existing human-distinct pair plus an ambiguous residual. These checks do not form an independent representative ground-truth set, so precision and recall are not reported. Ambiguous candidates remain visible in `needs-manual-review.csv`. Image similarity does not establish patient identity or patient-level independence.

The original decision events are copied byte-for-byte to `human-decisions.jsonl`; their reasons and reviewer metadata are preserved even if an event is not the effective decision used for the row outcome. See `triage-summary.json` for counts, tool/runtime versions, input checksums, and generation time. `checksums.sha256` covers every generated report except itself.
"""


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--audit-dir", type=Path, required=True)
    parser.add_argument("--proposal-dir", type=Path, required=True)
    parser.add_argument("--review-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mirror-dir", type=Path, help="Optional existing mirror audit, used for independent transformed-copy validation examples")
    args = parser.parse_args(argv)
    try:
        print(json.dumps(triage(args.dataset_root, args.audit_dir, args.proposal_dir, args.review_dir, args.output_dir, args.mirror_dir), indent=2))
    except (TriageError, OSError, KeyError, ValueError) as exc:
        print(f"TRIAGE_ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
