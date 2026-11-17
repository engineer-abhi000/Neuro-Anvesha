#!/usr/bin/env python3
"""Build a provisional group-aware split from exact and human-confirmed links."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DECISION_CATEGORIES = {
    "confirmed_identical",
    "confirmed_transformed_copy",
    "visually_similar_distinct",
    "uncertain_manual_review",
}
CONFIRMED_CATEGORIES = {"confirmed_identical", "confirmed_transformed_copy"}
REQUIRED_DECISION_FIELDS = {
    "event_id", "reviewed_at_utc", "reviewer", "sample_id_a", "sample_id_b",
    "decision_category", "reason",
}
OPTIONAL_DECISION_FIELDS = {"relative_path_a", "relative_path_b", "sha256_a", "sha256_b"}


class SplitError(RuntimeError):
    pass


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_pair(a: str, b: str) -> tuple[str, str]:
    return tuple(sorted((a, b)))


def _load_decisions(decisions_file: Path | None, review_queue: Path | None, manifest: dict[str, dict[str, str]]):
    empty = {
        "records": [], "counts": {category: 0 for category in sorted(DECISION_CATEGORIES)},
        "effective": {}, "confirmed_edges": set(), "reviewed_distinct_pairs": set(),
        "uncertain_pairs": set(), "decision_file_sha256": None, "review_queue_sha256": None,
        "record_count": 0, "validated_count": 0,
    }
    if decisions_file is None:
        return empty
    decisions_file = decisions_file.resolve(strict=True)
    queue_path = (review_queue or decisions_file.parent / "review-priority.csv").resolve(strict=True)
    queue_rows = read_csv(queue_path)
    queue: dict[tuple[str, str], dict[str, str]] = {}
    for row_no, row in enumerate(queue_rows, 2):
        try:
            pair = _canonical_pair(row["sample_id_a"], row["sample_id_b"])
        except KeyError as exc:
            raise SplitError(f"Review queue row {row_no} is missing required column {exc.args[0]}") from exc
        if pair[0] == pair[1]:
            raise SplitError(f"Review queue row {row_no} contains a self-pair: {pair[0]}")
        if pair in queue:
            raise SplitError(f"Review queue contains duplicate pair {pair[0]}, {pair[1]}")
        queue[pair] = row

    by_pair: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    event_ids: set[str] = set()
    seen_records: set[str] = set()
    category_counts = Counter()
    raw_lines = decisions_file.read_text(encoding="utf-8-sig").splitlines()
    for line_number, line in enumerate(raw_lines, 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise SplitError(f"Decision line {line_number} is malformed JSON: {exc.msg}") from exc
        if not isinstance(record, dict):
            raise SplitError(f"Decision line {line_number} must be a JSON object")
        missing = sorted(REQUIRED_DECISION_FIELDS - record.keys())
        extra = sorted(record.keys() - REQUIRED_DECISION_FIELDS - OPTIONAL_DECISION_FIELDS)
        if missing:
            raise SplitError(f"Decision line {line_number} is missing required field(s): {', '.join(missing)}")
        if extra:
            raise SplitError(f"Decision line {line_number} has unsupported field(s): {', '.join(extra)}")
        for field in REQUIRED_DECISION_FIELDS:
            if not isinstance(record[field], str) or not record[field].strip():
                raise SplitError(f"Decision line {line_number} field '{field}' must be a non-empty string")
        category = record["decision_category"]
        if not isinstance(category, str) or category not in DECISION_CATEGORIES:
            raise SplitError(f"Decision line {line_number} has unsupported decision_category '{category}'; expected one of {', '.join(sorted(DECISION_CATEGORIES))}")
        event_id = record["event_id"].strip()
        if event_id in event_ids:
            raise SplitError(f"Decision line {line_number} duplicates event_id '{event_id}'")
        event_ids.add(event_id)
        canonical_record = json.dumps(record, sort_keys=True, separators=(",", ":"))
        if canonical_record in seen_records:
            raise SplitError(f"Decision line {line_number} duplicates an earlier JSONL record")
        seen_records.add(canonical_record)
        try:
            reviewed_at = datetime.fromisoformat(record["reviewed_at_utc"].replace("Z", "+00:00"))
        except ValueError as exc:
            raise SplitError(f"Decision line {line_number} has invalid reviewed_at_utc; use an ISO-8601 timestamp") from exc
        if reviewed_at.tzinfo is None:
            raise SplitError(f"Decision line {line_number} reviewed_at_utc must include a timezone")

        a, b = record["sample_id_a"].strip(), record["sample_id_b"].strip()
        if not a or not b:
            raise SplitError(f"Decision line {line_number} has an empty sample ID")
        if a == b:
            raise SplitError(f"Decision line {line_number} is a self-pair: {a}")
        unknown = [sample for sample in (a, b) if sample not in manifest]
        if unknown:
            raise SplitError(f"Decision line {line_number} references sample ID(s) absent from audit manifest: {', '.join(unknown)}")
        pair = _canonical_pair(a, b)
        queue_row = queue.get(pair)
        if queue_row is None:
            raise SplitError(f"Decision line {line_number} pair {pair[0]}, {pair[1]} is not present in the review-priority queue")

        # Optional duplicated metadata is accepted only as a consistency check. The queue and
        # manifest remain authoritative for paths and raw-file hashes.
        for side, sample in (("a", a), ("b", b)):
            audit_row = manifest[sample]
            queue_side = "a" if queue_row["sample_id_a"] == sample else "b"
            for optional, trusted in ((f"relative_path_{side}", audit_row["relative_path"]), (f"sha256_{side}", audit_row["file_sha256"])):
                if optional in record and record[optional] != trusted:
                    raise SplitError(f"Decision line {line_number} {optional} mismatch for sample {sample}; trusted queue/manifest value is {trusted!r}")
            for queue_field, trusted in ((f"path_{queue_side}", audit_row["relative_path"]), (f"sha256_{queue_side}", audit_row["file_sha256"])):
                if queue_field in queue_row and queue_row[queue_field] != trusted:
                    raise SplitError(f"Review queue metadata mismatch for sample {sample}: {queue_field} does not match audit manifest")

        copied = dict(record)
        copied["sample_id_a"], copied["sample_id_b"] = pair
        copied["_line_number"] = line_number
        copied["_reviewed_at"] = reviewed_at.isoformat()
        by_pair[pair].append(copied)
        category_counts[category] += 1

    effective: dict[tuple[str, str], dict[str, Any]] = {}
    for pair, events in by_pair.items():
        definitive = {event["decision_category"] for event in events if event["decision_category"] != "uncertain_manual_review"}
        if len(definitive) > 1:
            lines = ", ".join(str(event["_line_number"]) for event in events)
            raise SplitError(f"Conflicting definitive decisions for pair {pair[0]}, {pair[1]} on JSONL lines {lines}: {', '.join(sorted(definitive))}")
        events.sort(key=lambda event: (event["_reviewed_at"], event["event_id"]))
        # Preserve the review tool's secondary-adjudication convention: an uncertain event
        # followed or preceded by one consistent definitive category resolves to that category.
        category = next(iter(definitive), "uncertain_manual_review")
        effective[pair] = {"decision_category": category, "events": events}

    confirmed_edges = {
        (pair[0], pair[1], "human_confirmed")
        for pair, result in effective.items() if result["decision_category"] in CONFIRMED_CATEGORIES
    }
    distinct = {pair for pair, result in effective.items() if result["decision_category"] == "visually_similar_distinct"}
    uncertain = {pair for pair, result in effective.items() if result["decision_category"] == "uncertain_manual_review"}
    return {
        "records": [event for events in by_pair.values() for event in events],
        "counts": {category: category_counts[category] for category in sorted(DECISION_CATEGORIES)},
        "effective": effective, "confirmed_edges": confirmed_edges,
        "reviewed_distinct_pairs": distinct, "uncertain_pairs": uncertain,
        "decision_file_sha256": sha256_file(decisions_file), "review_queue_sha256": sha256_file(queue_path),
        "record_count": sum(category_counts.values()), "validated_count": sum(category_counts.values()),
        "decision_file": decisions_file, "review_queue": queue_path,
    }


def _load_quarantine(quarantine_file: Path | None, manifest: dict[str, dict[str, str]]):
    if quarantine_file is None:
        return {"rows": {}, "path": None, "sha256": None}
    path = quarantine_file.resolve(strict=True)
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"sample_id", "quarantine_reason"}
        missing = sorted(required - set(reader.fieldnames or []))
        if missing:
            raise SplitError(f"Quarantine file is missing required column(s): {', '.join(missing)}")
        result = {}
        for row_number, row in enumerate(reader, 2):
            sample = (row.get("sample_id") or "").strip()
            reason = (row.get("quarantine_reason") or "").strip()
            if not sample:
                raise SplitError(f"Quarantine row {row_number} has an empty sample_id")
            if sample not in manifest:
                raise SplitError(f"Quarantine row {row_number} references sample ID absent from audit manifest: {sample}")
            if not reason:
                raise SplitError(f"Quarantine row {row_number} has an empty quarantine_reason")
            if sample in result:
                raise SplitError(f"Quarantine file contains duplicate sample_id: {sample}")
            result[sample] = {"quarantine_reason": reason,
                              "source_pair_ids": (row.get("source_pair_ids") or "").strip()}
    return {"rows": result, "path": path, "sha256": sha256_file(path)}


class UF:
    def __init__(self, ids):
        self.parent = {x: x for x in ids}

    def find(self, x):
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def build_groups(audit_dir: Path, mirror_dir: Path | None = None, decisions_file: Path | None = None, review_queue: Path | None = None):
    manifest_rows = read_csv(audit_dir / "manifest.csv")
    manifest = {r["sample_id"]: r for r in manifest_rows}
    if len(manifest) != len(manifest_rows):
        raise SplitError("Audit manifest contains duplicate sample_id values")
    decision_info = _load_decisions(decisions_file, review_queue, manifest)
    uf = UF(manifest)
    confirmed_edges: set[tuple[str, str, str]] = set()
    relationship_type = {
        "raw_file_sha256": "raw_sha256",
        "decoded_pixel_sha256": "decoded_pixel",
    }
    for row in read_csv(audit_dir / "exact-duplicate-groups.csv"):
        edge_type = relationship_type.get(row.get("match_type", ""))
        if edge_type is None:
            continue
        ids = json.loads(row["sample_ids"])
        for index, a in enumerate(ids):
            for b in ids[index + 1:]:
                if a not in manifest or b not in manifest:
                    raise SplitError(f"Exact duplicate report references unknown sample IDs: {a}, {b}")
                uf.union(a, b)
                confirmed_edges.add((min(a, b), max(a, b), edge_type))
    if mirror_dir:
        for row in read_csv(mirror_dir / "mirror-candidates.csv"):
            if row.get("decoded_pixel_exact", "").casefold() != "true":
                continue
            a, b = row["sample_id_a"], row["sample_id_b"]
            if a not in manifest or b not in manifest:
                raise SplitError(f"Mirror report contains unknown sample IDs: {a}, {b}")
            uf.union(a, b)
            confirmed_edges.add((min(a, b), max(a, b), "exact_transformed_pixel"))
    confirmed_edges.update(decision_info["confirmed_edges"])
    for a, b, _ in decision_info["confirmed_edges"]:
        uf.union(a, b)
    components: dict[str, list[str]] = defaultdict(list)
    for sample in manifest:
        components[uf.find(sample)].append(sample)
    group_for = {}
    for members in components.values():
        group_id = "grp-" + hashlib.sha256("\n".join(sorted(members)).encode()).hexdigest()[:16]
        for sample in members:
            group_for[sample] = group_id
    conflicting = set()
    for members in components.values():
        labels = {manifest[s]["canonical_label"] for s in members if manifest[s]["canonical_label"]}
        if len(labels) > 1:
            conflicting.update(members)
    return manifest_rows, manifest, group_for, components, conflicting, confirmed_edges, decision_info


def assign_groups(manifest: dict[str, dict[str, str]], components: dict[str, list[str]], conflicting: set[str], seed: int, ratios=(0.70, 0.15, 0.15), excluded: set[str] | None = None, test_ineligible: set[str] | None = None):
    split_names = ("train", "validation", "test")
    excluded = excluded or conflicting
    test_ineligible = test_ineligible or set()
    eligible = [members for members in components.values() if not any(s in excluded for s in members)]
    labels = sorted({r["canonical_label"] for r in manifest.values() if r["canonical_label"] and r["sample_id"] not in excluded})
    totals_by_label = Counter(manifest[s]["canonical_label"] for group in eligible for s in group)
    targets = {split: {label: ratios[i] * totals_by_label[label] for label in labels} for i, split in enumerate(split_names)}
    current = {split: Counter() for split in split_names}
    assignments = {}
    rng = random.Random(seed)
    shuffled = list(eligible)
    rng.shuffle(shuffled)
    shuffled.sort(key=lambda g: (-len(g), tuple(sorted(g))))
    for members in shuffled:
        counts = Counter(manifest[s]["canonical_label"] for s in members)
        choices = []
        allowed_splits = ("train", "validation") if any(sample in test_ineligible for sample in members) else split_names
        for order, split in enumerate(allowed_splits):
            cost = 0.0
            for candidate_split in split_names:
                for label in labels:
                    value = current[candidate_split][label] + (counts[label] if candidate_split == split else 0)
                    target = max(targets[candidate_split][label], 1)
                    cost += ((value - targets[candidate_split][label]) / target) ** 2
            choices.append((cost, order, split))
        chosen = min(choices)[2]
        for sample in members:
            assignments[sample] = chosen
        current[chosen].update(counts)
    return assignments, current, totals_by_label


def generate(audit_dir: Path, mirror_dir: Path, output_dir: Path, decisions_file: Path | None = None, seed: int = 20261030, review_queue: Path | None = None, quarantine_file: Path | None = None, review_evidence_dir: Path | None = None, expected_review_queue_sha256: str | None = None):
    audit_dir, mirror_dir = audit_dir.resolve(strict=True), mirror_dir.resolve(strict=True)
    output_dir = output_dir.resolve(strict=False)
    repo = Path(__file__).resolve().parents[2]
    if output_dir == repo or repo in output_dir.parents or output_dir.exists():
        raise SplitError("Output must be a new, non-existing directory outside the repository.")
    rows, manifest, group_for, components, conflicting, edges, decision_info = build_groups(audit_dir, mirror_dir, decisions_file, review_queue)
    if decisions_file and expected_review_queue_sha256:
        actual_queue_hash = decision_info["review_queue_sha256"]
        if actual_queue_hash.lower() != expected_review_queue_sha256.strip().lower():
            raise SplitError(f"Review queue SHA-256 does not match approved provenance: expected {expected_review_queue_sha256}, actual {actual_queue_hash}")
    elif decisions_file:
        raise SplitError("Human review decisions require --expected-review-queue-sha256 from the trusted review provenance summary")
    quarantine_info = _load_quarantine(quarantine_file, manifest)
    review_evidence = review_evidence_dir.resolve(strict=True) if review_evidence_dir else None
    if review_evidence and not all((review_evidence / name).is_file() for name in ("cross-label-review.csv", "review-summary.json", "checksums.sha256")):
        raise SplitError("Review evidence directory must contain cross-label-review.csv, review-summary.json, and checksums.sha256")
    review_evidence_summary = json.loads((review_evidence / "review-summary.json").read_text(encoding="utf-8")) if review_evidence else {}
    explicit_quarantine = set(quarantine_info["rows"])
    if review_evidence and review_evidence_summary.get("pair_count", 0):
        if quarantine_file is None:
            raise SplitError("Focused review evidence contains unresolved flagged pairs; supply its quarantine.csv before generating a split")
        evidence_pairs = read_csv(review_evidence / "cross-label-review.csv")
        evidence_samples = {row[f"sample_id_{side}"] for row in evidence_pairs for side in ("a", "b")}
        if evidence_samples != explicit_quarantine:
            missing = sorted(evidence_samples - explicit_quarantine)
            extra = sorted(explicit_quarantine - evidence_samples)
            raise SplitError(f"Quarantine IDs do not exactly match focused review endpoints; missing={missing[:5]}, extra={extra[:5]}")
        if len(evidence_pairs) != review_evidence_summary["pair_count"]:
            raise SplitError("Focused review CSV row count does not match its review summary")
    quarantined = set(conflicting) | explicit_quarantine
    quarantine_reasons: dict[str, dict[str, str]] = {}
    for members in components.values():
        sources = [sample for sample in members if sample in explicit_quarantine]
        if sources:
            inherited_reason = "; ".join(sorted({quarantine_info["rows"][sample]["quarantine_reason"] for sample in sources}))
            pair_ids = ";".join(sorted({pid for sample in sources for pid in quarantine_info["rows"][sample]["source_pair_ids"].split(";") if pid}))
            for sample in members:
                quarantined.add(sample)
                quarantine_reasons[sample] = {"quarantine_reason": inherited_reason,
                                              "source_pair_ids": pair_ids,
                                              "quarantine_source": "explicit" if sample in sources else "confirmed_group_expansion"}
        elif any(sample in conflicting for sample in members):
            for sample in members:
                quarantined.add(sample)
                quarantine_reasons[sample] = {"quarantine_reason": "confirmed_duplicate_group_label_conflict",
                                              "source_pair_ids": "", "quarantine_source": "confirmed_group_label_conflict"}
    for sample in explicit_quarantine:
        current = quarantine_reasons.get(sample, {})
        current.update(quarantine_info["rows"][sample])
        current["quarantine_source"] = "explicit"
        quarantine_reasons[sample] = current
    unresolved_pairs = set()
    for row in read_csv(audit_dir / "near-duplicate-pairs.csv"):
        pair = _canonical_pair(row["sample_id_a"], row["sample_id_b"])
        if pair not in decision_info["reviewed_distinct_pairs"]:
            unresolved_pairs.add(pair)
    unresolved_endpoints = {sample for pair in unresolved_pairs for sample in pair}
    test_ineligible: set[str] = set()
    for members in components.values():
        if set(members) & unresolved_endpoints:
            test_ineligible.update(members)
    assignment, split_counts, class_totals = assign_groups(
        manifest, components, conflicting, seed, excluded=quarantined, test_ineligible=test_ineligible
    )
    output_dir.mkdir(parents=True, exist_ok=False)
    output_rows = []
    for row in rows:
        sample = row["sample_id"]
        qinfo = quarantine_reasons.get(sample, {})
        output_rows.append({"sample_id": sample, "relative_path": row["relative_path"], "original_label": row["original_label"],
            "canonical_label": row["canonical_label"], "original_split": row["split"], "file_sha256": row["file_sha256"],
            "source_partition": row["split"],
            "confirmed_group_id": group_for[sample], "group_label_conflict": sample in conflicting,
            "proposal_status": "quarantined_conflicting_group" if sample in conflicting else "quarantined_pending_review" if sample in quarantined else "provisional_assignment",
            "quarantine_reason": qinfo.get("quarantine_reason", ""), "quarantine_source": qinfo.get("quarantine_source", ""),
            "source_pair_ids": qinfo.get("source_pair_ids", ""),
            "proposed_split": assignment.get(sample, "QUARANTINE_PENDING_REVIEW")})
    fields = list(output_rows[0]) if output_rows else []
    proposed_path = output_dir / "proposed-manifest.csv"
    with proposed_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader(); writer.writerows(output_rows)
    if decision_info.get("decision_file"):
        # Retain the original append-only event bytes as part of generated audit evidence.
        (output_dir / "human-review-decisions.jsonl").write_bytes(decision_info["decision_file"].read_bytes())
    if quarantine_info.get("path"):
        (output_dir / "quarantine.csv").write_bytes(quarantine_info["path"].read_bytes())
    if review_evidence:
        (output_dir / "cross-label-review.csv").write_bytes((review_evidence / "cross-label-review.csv").read_bytes())
        (output_dir / "cross-label-review-summary.json").write_bytes((review_evidence / "review-summary.json").read_bytes())
    approximate_crossings = []
    residual_risk = []
    for row in read_csv(audit_dir / "near-duplicate-pairs.csv"):
        a, b = row["sample_id_a"], row["sample_id_b"]
        sa, sb = assignment.get(a), assignment.get(b)
        pair = _canonical_pair(a, b)
        if pair in decision_info["reviewed_distinct_pairs"]:
            continue
        record = {"sample_id_a": a, "sample_id_b": b, "path_a": row["path_a"], "path_b": row["path_b"], "label_a": row["label_a"], "label_b": row["label_b"], "original_split_a": row["split_a"], "original_split_b": row["split_b"], "proposed_split_a": sa or "QUARANTINED", "proposed_split_b": sb or "QUARANTINED", "hamming_distance": row["hamming_distance"], "disposition": "unresolved_candidate", "crosses_project_split": bool(sa and sb and sa != sb), "test_ineligible_a": a in test_ineligible, "test_ineligible_b": b in test_ineligible}
        residual_risk.append(record)
        if record["crosses_project_split"]:
            approximate_crossings.append(record)
    residual_path = output_dir / "residual-approximate-crossings.csv"
    with residual_path.open("w", encoding="utf-8", newline="") as f:
        out_fields = list(approximate_crossings[0]) if approximate_crossings else ["sample_id_a", "sample_id_b", "path_a", "path_b", "label_a", "label_b", "original_split_a", "original_split_b", "proposed_split_a", "proposed_split_b", "hamming_distance"]
        writer = csv.DictWriter(f, fieldnames=out_fields); writer.writeheader(); writer.writerows(approximate_crossings)
    residual_risk_path = output_dir / "residual-approximate-risk.csv"
    with residual_risk_path.open("w", encoding="utf-8", newline="") as f:
        fields = list(residual_risk[0]) if residual_risk else ["sample_id_a", "sample_id_b", "disposition", "crosses_project_split"]
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader(); writer.writerows(residual_risk)
    distribution = {split: {label: split_counts[split][label] for label in sorted(class_totals)} for split in ("train", "validation", "test")}
    group_split_sets: dict[str, set[str]] = defaultdict(set)
    for sample, split in assignment.items():
        group_split_sets[group_for[sample]].add(split)
    unquarantined_groups = [members for members in components.values() if not any(sample in quarantined for sample in members)]
    test_ineligible_groups = [members for members in unquarantined_groups if any(sample in test_ineligible for sample in members)]
    split_checks = {"confirmed_groups_crossing_splits": sum(len(splits) > 1 for splits in group_split_sets.values()), "all_confirmed_groups_within_one_split": all(len(splits) == 1 for splits in group_split_sets.values()), "quarantined_conflicting_sample_count": len(conflicting), "quarantined_review_sample_count": len(quarantined - conflicting), "patient_level_independence": "UNVERIFIED"}
    audit_config_path = audit_dir / "audit-config.json"
    dataset_config = json.loads(audit_config_path.read_text(encoding="utf-8")) if audit_config_path.exists() else {}
    audit_manifest_path = audit_dir / "manifest.csv"
    queue_path = decision_info.get("review_queue")
    input_paths = {name: path for name, path in {
        "audit_manifest": audit_manifest_path,
        "audit_exact_duplicate_groups": audit_dir / "exact-duplicate-groups.csv",
        "audit_near_duplicate_pairs": audit_dir / "near-duplicate-pairs.csv",
        "audit_config": audit_config_path,
        "mirror_candidates": mirror_dir / "mirror-candidates.csv",
    }.items() if path.exists()}
    if queue_path:
        input_paths["review_queue"] = queue_path
    if decision_info.get("decision_file"):
        input_paths["human_decisions"] = decision_info["decision_file"]
    if quarantine_info.get("path"):
        input_paths["quarantine_file"] = quarantine_info["path"]
    if review_evidence:
        input_paths["review_evidence_checksum_manifest"] = review_evidence / "checksums.sha256"
    code_path = Path(__file__).resolve()
    try:
        import subprocess
        code_commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=code_path.parents[2], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        code_commit = None
    summary = {
        "status": "PROVISIONAL_NOT_FROZEN", "dataset_version": dataset_config.get("dataset_version", "UNKNOWN"),
        "seed": seed, "ratios": {"train": .7, "validation": .15, "test": .15},
        "dataset_image_count": len(rows), "assigned_image_count": len(assignment),
        "excluded_image_count": len(quarantined), "explicit_quarantine_sample_count": len(explicit_quarantine),
        "confirmed_group_expanded_quarantine_sample_count": len(quarantined - explicit_quarantine - conflicting),
        "quarantine_reason_counts": dict(Counter(info["quarantine_source"] for info in quarantine_reasons.values())),
        "confirmed_duplicate_group_count": len(components), "confirmed_duplicate_edge_count": len(edges),
        "decision_record_count": decision_info["record_count"], "validated_human_decision_count": decision_info["validated_count"],
        "decision_counts_by_category": decision_info["counts"],
        "confirmed_duplicate_relationships_added": len(decision_info["confirmed_edges"]),
        "reviewed_distinct_pair_count": len(decision_info["reviewed_distinct_pairs"]),
        "uncertain_pair_count": len(decision_info["uncertain_pairs"]),
        "unresolved_approximate_pair_count": len(unresolved_pairs),
        "conflicting_group_count": len({group_for[s] for s in conflicting}),
        "quarantined_conflicting_sample_count": len(conflicting), "class_distribution": distribution,
        "eligible_class_totals": dict(class_totals), "group_checks": split_checks,
        "residual_approximate_cross_split_pair_count": len(approximate_crossings),
        "unresolved_approximate_pair_count": len(residual_risk),
        "test_ineligible_sample_count": len(test_ineligible - quarantined),
        "test_ineligible_confirmed_group_count": len(test_ineligible_groups),
        "test_ineligible_class_counts": dict(Counter(manifest[s]["canonical_label"] for s in test_ineligible - quarantined)),
        "test_eligible_group_count": len(unquarantined_groups) - len(test_ineligible_groups),
        "excluded_test_eligible_group_count": len(test_ineligible_groups),
        "excluded_test_eligible_class_counts": dict(Counter(manifest[sample]["canonical_label"] for members in test_ineligible_groups for sample in members)),
        "test_assigned_group_count": len({group_for[s] for s, split in assignment.items() if split == "test"}),
        "test_ineligible_unresolved_pair_count": len(unresolved_pairs),
        "test_class_representation_infeasible": sorted(label for label in class_totals if split_counts["test"][label] == 0),
        "approximate_matches_used_as_confirmed_groups": 0, "patient_level_independence": "UNVERIFIED",
        "audit_report_dir": str(audit_dir), "mirror_report_dir": str(mirror_dir),
        "decision_file": str(decision_info["decision_file"]) if decision_info.get("decision_file") else None,
        "decision_file_sha256": decision_info["decision_file_sha256"],
        "retained_decision_evidence_file": "human-review-decisions.jsonl" if decision_info.get("decision_file") else None,
        "review_queue_file": str(queue_path) if queue_path else None,
        "review_queue_sha256": decision_info["review_queue_sha256"],
        "quarantine_file": str(quarantine_info["path"]) if quarantine_info.get("path") else None,
        "quarantine_file_sha256": quarantine_info["sha256"],
        "review_evidence_dir": str(review_evidence) if review_evidence else None,
        "review_evidence_checksum_manifest_sha256": sha256_file(review_evidence / "checksums.sha256") if review_evidence else None,
        "audit_manifest_sha256": sha256_file(audit_manifest_path),
        "split_assignment_sha256": sha256_file(proposed_path),
        "input_checksums": {name: sha256_file(path) for name, path in input_paths.items()},
        "code_version": {"git_commit": code_commit, "working_tree_state": "dirty_or_uncommitted_changes_possible",
                          "generator_sha256": sha256_file(code_path), "tool_version": "0.2.0"},
        "generated_utc": datetime.now(timezone.utc).isoformat(),
    }
    (output_dir / "split-summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (output_dir / "dataset-use-limitations.md").write_text(
        "# Dataset use and evaluation limitations\n\n"
        "This is a provisional image-level split for controlled Objective 1/2 development. It does not establish patient-independent evaluation; patient identifiers are absent and `patient_level_independence` is `UNVERIFIED`.\n\n"
        "The project provenance records that Kaggle Version 2 displayed CC BY 4.0, based on owner-provided evidence. The local archive is strongly associated with that listing by counts and size, but no cryptographic acquisition receipt binds the exact ZIP to that release. The uploader's authority over all images and upstream component rights remain unresolved. The displayed license is not treated here as proof that the full archive is cleared for redistribution. Do not redistribute these images. A teammate who needs the images should obtain them independently from the authorized source/version or receive written permission covering the underlying material. See repository documents `docs/M5.2A-archive-provenance-assessment.md` and `docs/M5.2B-acquisition-provenance-investigation.md`.\n\n"
        f"The focused review package contains {review_evidence_summary.get('pair_count', 0)} visually screened cross-label pairs, with {review_evidence_summary.get('unique_sample_count', 0)} unique candidate endpoints. {len(explicit_quarantine)} samples were explicitly quarantined and {len(quarantined - explicit_quarantine)} additional samples were excluded through confirmed-group or label-conflict safeguards. Quarantine is not a finding that any pair is identical, distinct, or mislabeled. Existing human decisions are retained in `human-review-decisions.jsonl`. Approximate matches are not promoted to duplicate groups based on similarity scores. The split remains `PROVISIONAL_NOT_FROZEN`.\n", encoding="utf-8")
    checksums = []
    for path in sorted(output_dir.iterdir(), key=lambda p: p.name):
        if path.is_file() and path.name != "checksums.sha256":
            checksums.append(f"{sha256_file(path)}  {path.name}")
    (output_dir / "checksums.sha256").write_text("\n".join(checksums) + "\n", encoding="utf-8")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-dir", type=Path, required=True)
    parser.add_argument("--mirror-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--decisions-file", type=Path, help="Append-only JSONL decisions from review_residual_pairs.py")
    parser.add_argument("--review-queue", type=Path, help="Review-priority.csv; defaults to the decisions file's directory")
    parser.add_argument("--quarantine-file", type=Path, help="CSV with sample_id, quarantine_reason, and optional source_pair_ids; excludes listed samples and their confirmed duplicate-group members")
    parser.add_argument("--review-evidence-dir", type=Path, help="Optional focused review package to retain its CSV and summary and record its checksum-manifest hash")
    parser.add_argument("--expected-review-queue-sha256", help="Expected review queue digest from a trusted provenance summary")
    parser.add_argument("--seed", type=int, default=20261030)
    args = parser.parse_args(argv)
    try:
        print(json.dumps(generate(args.audit_dir, args.mirror_dir, args.output_dir, args.decisions_file, args.seed, args.review_queue, args.quarantine_file, args.review_evidence_dir, args.expected_review_queue_sha256), indent=2))
    except (SplitError, OSError, KeyError, ValueError) as exc:
        print(f"SPLIT_ERROR: {exc}", file=sys.stderr); return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
