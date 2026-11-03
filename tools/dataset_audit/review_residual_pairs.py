#!/usr/bin/env python3
"""Prepare deterministic residual-pair review sheets and append decisions."""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import os
import random
import sys
import uuid
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageOps

DECISION_CATEGORIES = {
    "confirmed_identical",
    "confirmed_transformed_copy",
    "visually_similar_distinct",
    "uncertain_manual_review",
}
SPLIT_PAIRS = {"train_validation", "train_test", "validation_test"}

DISJOINT_TIER_NAMES = [
    "tier1_test_different_label",
    "tier2_test_distance_0",
    "tier3_test_distance_1_2",
    "tier4_calibration_sample",
    "tier5_touches_confirmed",
]

TIER_ALIASES = {
    "tier1": "tier1_test_different_label",
    "tier_1": "tier1_test_different_label",
    "test_different_label": "tier1_test_different_label",
    "different_label": "tier1_test_different_label",
    "tier2": "tier2_test_distance_0",
    "tier_2": "tier2_test_distance_0",
    "test_distance_0": "tier2_test_distance_0",
    "distance_0": "tier2_test_distance_0",
    "tier3": "tier3_test_distance_1_2",
    "tier_3": "tier3_test_distance_1_2",
    "test_distance_1_2": "tier3_test_distance_1_2",
    "distance_1_2": "tier3_test_distance_1_2",
    "tier4": "tier4_calibration_sample",
    "tier_4": "tier4_calibration_sample",
    "calibration_residual": "tier4_calibration_sample",
    "tier5": "tier5_touches_confirmed",
    "tier_5": "tier5_touches_confirmed",
    "touches_confirmed": "tier5_touches_confirmed",
    "pilot": "pilot_calibration_all",
    "calibration": "pilot_calibration_all",
    "all": "all",
}


class ReviewPackageError(RuntimeError):
    pass


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _cross_name(a: str, b: str) -> str:
    order = {"train": 0, "validation": 1, "test": 2}
    values = sorted((a.casefold(), b.casefold()), key=lambda value: (order.get(value, 99), value))
    return f"{values[0]}_{values[1]}"


def get_disjoint_tier(priority_categories: str | list[str] | set[str]) -> str:
    if isinstance(priority_categories, str):
        cats = set(priority_categories.split(";"))
    else:
        cats = set(priority_categories)
    if "test_different_label" in cats:
        return "tier1_test_different_label"
    if "test_distance_0" in cats:
        return "tier2_test_distance_0"
    if "test_distance_1_2" in cats:
        return "tier3_test_distance_1_2"
    if "same_label_sample" in cats:
        return "tier4_calibration_sample"
    if "touches_confirmed_group" in cats:
        return "tier5_touches_confirmed"
    return "tier_other"


def select_candidates(proposal_dir: Path, audit_dir: Path, same_label_per_split_pair: int = 30, seed: int = 20261030) -> tuple[list[dict[str, Any]], dict[str, int]]:
    raw_rows = read_csv(proposal_dir / "residual-approximate-crossings.csv")
    proposed = {r["sample_id"]: r for r in read_csv(proposal_dir / "proposed-manifest.csv")}
    manifest = {r["sample_id"]: r for r in read_csv(audit_dir / "manifest.csv")}
    group_sizes = Counter(r["confirmed_group_id"] for r in proposed.values())
    confirmed_group_ids = {g for g, n in group_sizes.items() if n > 1}
    canonical_rows: dict[tuple[str, str], dict[str, str]] = {}
    for row_number, row in enumerate(raw_rows, 2):
        input_ids = (row["sample_id_a"], row["sample_id_b"])
        ids = tuple(sorted(input_ids))
        if ids[0] == ids[1] or any(sample not in proposed or sample not in manifest for sample in ids):
            raise ReviewPackageError(f"Residual CSV row {row_number} has invalid/unknown sample IDs: {ids}")
        sides = {input_ids[0]: "a", input_ids[1]: "b"}
        normalized = {"sample_id_a": ids[0], "sample_id_b": ids[1], "hamming_distance": str(int(row["hamming_distance"]))}
        for out_side, sample in zip(("a", "b"), ids):
            in_side = sides[sample]
            for field in ("path", "label", "original_split", "proposed_split"):
                normalized[f"{field}_{out_side}"] = row[f"{field}_{in_side}"]
            source = manifest[sample]
            proposal = proposed[sample]
            expected = {"path": source["relative_path"], "label": source["canonical_label"], "original_split": source["split"], "proposed_split": proposal["proposed_split"]}
            for field, value in expected.items():
                if normalized[f"{field}_{out_side}"] != value:
                    raise ReviewPackageError(f"Residual CSV row {row_number} has conflicting {field} for sample {sample}")
        previous = canonical_rows.get(ids)
        if previous is not None and previous != normalized:
            differing = sorted(key for key in normalized if normalized[key] != previous[key])
            raise ReviewPackageError(f"Conflicting metadata for duplicate canonical pair {ids}; differing fields: {', '.join(differing)}")
        canonical_rows[ids] = normalized
    residual = list(canonical_rows.values())
    candidates: dict[tuple[str, str], dict[str, Any]] = {}
    same_label_pool: dict[str, list[dict[str, Any]]] = defaultdict(list)
    category_counts = Counter()

    for row in residual:
        ids = tuple(sorted((row["sample_id_a"], row["sample_id_b"])))
        if ids[0] not in proposed or ids[1] not in proposed or ids[0] not in manifest or ids[1] not in manifest:
            raise ReviewPackageError(f"Residual candidate missing from manifests: {ids}")
        a, b = proposed[ids[0]], proposed[ids[1]]
        ma, mb = manifest[ids[0]], manifest[ids[1]]
        if a["file_sha256"] != ma["file_sha256"] or b["file_sha256"] != mb["file_sha256"]:
            raise ReviewPackageError(f"Proposal SHA-256 does not match audit manifest for pair {ids}")
        test_involved = "test" in (a["proposed_split"], b["proposed_split"])
        distance = int(row["hamming_distance"])
        different_label = a["canonical_label"] != b["canonical_label"]
        touches_confirmed = a["confirmed_group_id"] in confirmed_group_ids or b["confirmed_group_id"] in confirmed_group_ids
        applicable = []
        if distance == 0 and test_involved:
            applicable.append("test_distance_0")
        if different_label and test_involved:
            applicable.append("test_different_label")
        if distance in (1, 2) and test_involved:
            applicable.append("test_distance_1_2")
        if touches_confirmed:
            applicable.append("touches_confirmed_group")
        name = _cross_name(a["proposed_split"], b["proposed_split"])
        if a["canonical_label"] == b["canonical_label"]:
            same_label_pool[name].append(row)
        if not applicable:
            continue
        if ids in candidates:
            new_categories = set(applicable) - set(candidates[ids]["priority_categories"])
            category_counts.update(new_categories)
            candidates[ids]["priority_categories"].extend(sorted(new_categories))
        else:
            category_counts.update(applicable)
            item = _make_entry(ids, row, a, b, ma, mb, applicable)
            item["touches_confirmed_group"] = a["confirmed_group_id"] in confirmed_group_ids or b["confirmed_group_id"] in confirmed_group_ids
            candidates[ids] = item

    # Deterministic same-label sample: up to N per partition combination.
    rng = random.Random(seed)
    sampled_counts = Counter()
    for split_pair in sorted(SPLIT_PAIRS):
        pool = sorted(same_label_pool.get(split_pair, []), key=lambda r: (r["sample_id_a"], r["sample_id_b"]))
        # Seeded ranking avoids dependence on filesystem/CSV iteration ordering.
        pool.sort(key=lambda r: hashlib.sha256(f"{seed}:{r['sample_id_a']}:{r['sample_id_b']}".encode()).hexdigest())
        for row in pool[:same_label_per_split_pair]:
            ids = tuple(sorted((row["sample_id_a"], row["sample_id_b"])))
            if ids in candidates:
                candidates[ids]["priority_categories"].append("same_label_sample")
            else:
                a, b = proposed[ids[0]], proposed[ids[1]]
                ma, mb = manifest[ids[0]], manifest[ids[1]]
                candidates[ids] = _make_entry(ids, row, a, b, ma, mb, ["same_label_sample"])
                candidates[ids]["touches_confirmed_group"] = a["confirmed_group_id"] in confirmed_group_ids or b["confirmed_group_id"] in confirmed_group_ids
            sampled_counts[split_pair] += 1
    entries = list(candidates.values())
    for entry in entries:
        entry["priority_categories"] = ";".join(sorted(set(entry["priority_categories"])))
    entries.sort(key=lambda r: (0 if "test_different_label" in r["priority_categories"] else 1 if "test_distance_0" in r["priority_categories"] else 2 if "test_distance_1_2" in r["priority_categories"] else 3 if "touches_confirmed_group" in r["priority_categories"] else 4, int(r["dhash_distance"]), r["sample_id_a"], r["sample_id_b"]))
    counts = {
        "raw_input_row_count": len(raw_rows),
        "unique_canonical_pair_count": len(canonical_rows),
        "test_distance_0": category_counts["test_distance_0"],
        "test_different_label": category_counts["test_different_label"],
        "test_distance_1_2": category_counts["test_distance_1_2"],
        "touches_confirmed_group": category_counts["touches_confirmed_group"],
        "same_label_sample_selected": sum(sampled_counts.values()),
        "unique_candidates_after_deduplication": len(entries),
    }
    counts.update({f"same_label_sample_{key}": value for key, value in sampled_counts.items()})
    return entries, counts


def _make_entry(ids, row, a, b, ma, mb, categories):
    return {"sample_id_a": ids[0], "sample_id_b": ids[1], "path_a": ma["relative_path"], "path_b": mb["relative_path"],
        "original_label_a": ma["original_label"], "original_label_b": mb["original_label"], "canonical_label_a": a["canonical_label"], "canonical_label_b": b["canonical_label"],
        "original_split_a": ma["split"], "original_split_b": mb["split"], "proposed_partition_a": a["proposed_split"], "proposed_partition_b": b["proposed_split"],
        "sha256_a": ma["file_sha256"], "sha256_b": mb["file_sha256"], "confirmed_group_id_a": a["confirmed_group_id"], "confirmed_group_id_b": b["confirmed_group_id"],
        "touches_confirmed_group": False,
        "dhash_distance": int(row["hamming_distance"]), "priority_categories": list(categories), "contact_sheet": ""}


def create_contact_sheets(entries: list[dict[str, Any]], dataset_root: Path, output: Path, pairs_per_sheet: int = 8) -> int:
    root = dataset_root.resolve(strict=True)
    out_dir = output / "contact-sheets"
    out_dir.mkdir(parents=True, exist_ok=True)
    panel_w, panel_h, cap_h, pad = 240, 200, 82, 12
    sheets = 0
    for start in range(0, len(entries), pairs_per_sheet):
        chunk = entries[start:start + pairs_per_sheet]
        canvas = Image.new("RGB", (panel_w * 2 + pad * 3, (panel_h + cap_h + pad) * len(chunk) + pad), "#f4f4f4")
        draw = ImageDraw.Draw(canvas)
        for offset, entry in enumerate(chunk):
            y = pad + offset * (panel_h + cap_h + pad)
            for side, x in (("a", pad), ("b", panel_w + pad * 2)):
                p = (root / Path(entry[f"path_{side}"])).resolve(strict=True)
                p.relative_to(root)
                with Image.open(p) as source:
                    source.load(); image = ImageOps.exif_transpose(source).convert("RGB"); image.thumbnail((panel_w, panel_h), Image.Resampling.LANCZOS)
                    canvas.paste(image, (x + (panel_w-image.width)//2, y + (panel_h-image.height)//2))
                label = entry[f"original_label_{side}"]
                partition = entry[f"proposed_partition_{side}"]
                draw.multiline_text((x, y + panel_h), f"ID {entry[f'sample_id_{side}']} | {label} | {partition}\n{entry[f'path_{side}']}", fill="black", spacing=3)
            draw.text((pad, y + panel_h + cap_h - 18), f"dHash distance {entry['dhash_distance']} | {entry['priority_categories']}", fill="#333")
            entry["contact_sheet"] = f"contact-sheets/sheet-{sheets+1:04d}.png"
        sheets += 1
        canvas.save(out_dir / f"sheet-{sheets:04d}.png", format="PNG", optimize=True)
        canvas.close()
    return sheets


def load_package_candidates(output_dir: Path) -> tuple[list[dict[str, Any]], dict[tuple[str, str], dict[str, Any]], set[str]]:
    csv_path = output_dir / "review-priority.csv"
    if not csv_path.is_file():
        raise ReviewPackageError(f"review-priority.csv not found in package directory: {output_dir}")
    raw_rows = read_csv(csv_path)
    rows: list[dict[str, Any]] = []
    pair_map: dict[tuple[str, str], dict[str, Any]] = {}
    known_ids: set[str] = set()
    for index, row in enumerate(raw_rows, 1):
        id_a, id_b = row["sample_id_a"], row["sample_id_b"]
        canonical = tuple(sorted((id_a, id_b)))
        known_ids.add(id_a)
        known_ids.add(id_b)
        row_copy = dict(row)
        row_copy["queue_index"] = index
        row_copy["disjoint_tier"] = get_disjoint_tier(row.get("priority_categories", ""))
        rows.append(row_copy)
        pair_map[canonical] = row_copy
    return rows, pair_map, known_ids


def lookup_pair_by_index(output_dir: Path, pair_index: int) -> dict[str, Any]:
    rows, pair_map, known_ids = load_package_candidates(output_dir)
    if pair_index < 1 or pair_index > len(rows):
        raise ReviewPackageError(f"Pair index {pair_index} is out of range (valid range: 1 to {len(rows)})")
    row = dict(rows[pair_index - 1])
    row["pair_index"] = pair_index
    row["disjoint_tier"] = get_disjoint_tier(row.get("priority_categories", ""))
    return row


def resolve_decisions(output_dir: Path) -> tuple[dict[tuple[str, str], dict[str, Any]], dict[str, Any]]:
    rows, pair_map, known_ids = load_package_candidates(output_dir)
    decisions_path = output_dir / "decisions.jsonl"

    events_by_pair: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    raw_event_count = 0
    corrupt_records: list[dict[str, Any]] = []
    orphaned_events: list[dict[str, Any]] = []

    if decisions_path.is_file():
        with decisions_path.open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                clean = line.strip()
                if not clean:
                    continue
                raw_event_count += 1
                try:
                    record = json.loads(clean)
                except Exception as exc:
                    corrupt_records.append({"line": line_no, "error": f"JSON parse error: {exc}", "content": clean})
                    continue

                req_fields = ("event_id", "reviewed_at_utc", "reviewer", "sample_id_a", "sample_id_b", "decision_category", "reason")
                if any(k not in record or not str(record[k]).strip() for k in req_fields):
                    corrupt_records.append({"line": line_no, "error": "Missing required schema fields", "content": clean})
                    continue

                cat = record["decision_category"]
                if cat not in DECISION_CATEGORIES:
                    corrupt_records.append({"line": line_no, "error": f"Invalid category: {cat}", "content": clean})
                    continue

                ids = tuple(sorted((str(record["sample_id_a"]).strip(), str(record["sample_id_b"]).strip())))
                if ids not in pair_map:
                    orphaned_events.append({"line": line_no, "pair": ids, "record": record})
                    continue

                record["_line_no"] = line_no
                events_by_pair[ids].append(record)

    resolved: dict[tuple[str, str], dict[str, Any]] = {}
    repeated_event_count = 0
    secondary_adjudication_count = 0
    disagreement_count = 0
    uncertain_count = 0

    for pair_key, events in events_by_pair.items():
        sorted_events = sorted(events, key=lambda ev: (ev.get("reviewed_at_utc", ""), ev.get("event_id", "")))
        event_count = len(sorted_events)
        if event_count > 1:
            repeated_event_count += (event_count - 1)

        categories = [ev["decision_category"] for ev in sorted_events]
        unique_cats = set(categories)
        latest = sorted_events[-1]

        if event_count == 1:
            status = "resolved_initial" if latest["decision_category"] != "uncertain_manual_review" else "uncertain_manual_review"
            has_conflict = False
        else:
            if len(unique_cats) == 1:
                status = "concordant_repeated" if unique_cats != {"uncertain_manual_review"} else "uncertain_manual_review"
                has_conflict = False
            else:
                definitive = [c for c in categories if c != "uncertain_manual_review"]
                if len(set(definitive)) == 1:
                    status = "adjudicated_secondary"
                    secondary_adjudication_count += 1
                    has_conflict = False
                elif len(set(definitive)) > 1:
                    status = "conflict_disagreement"
                    disagreement_count += 1
                    has_conflict = True
                else:
                    status = "uncertain_manual_review"
                    has_conflict = False

        is_uncertain = (latest["decision_category"] == "uncertain_manual_review" and status != "adjudicated_secondary")
        if is_uncertain:
            uncertain_count += 1

        resolved[pair_key] = {
            "sample_id_a": pair_key[0],
            "sample_id_b": pair_key[1],
            "status": status,
            "decision_category": latest["decision_category"],
            "final_reviewer": latest["reviewer"],
            "final_reviewed_at_utc": latest["reviewed_at_utc"],
            "final_reason": latest["reason"],
            "event_count": event_count,
            "has_conflict": has_conflict,
            "is_uncertain": is_uncertain,
            "history": sorted_events,
        }

    stats = {
        "raw_event_count": raw_event_count,
        "valid_event_count": raw_event_count - len(corrupt_records) - len(orphaned_events),
        "unique_pairs_reviewed": len(resolved),
        "repeated_events": repeated_event_count,
        "secondary_adjudications": secondary_adjudication_count,
        "unresolved_disagreements": disagreement_count,
        "uncertain_cases": uncertain_count,
        "orphaned_events": orphaned_events,
        "corrupt_records": corrupt_records,
    }
    return resolved, stats


def append_decision(output: Path, candidate_id_a: str, candidate_id_b: str, category: str, reason: str, reviewer: str) -> dict[str, Any]:
    if category not in DECISION_CATEGORIES:
        raise ReviewPackageError(f"Decision category must be one of {sorted(DECISION_CATEGORIES)}")
    if not reason or not reason.strip():
        raise ReviewPackageError("Reviewer and non-empty reason are required")
    if not reviewer or not reviewer.strip():
        raise ReviewPackageError("Reviewer and non-empty reason are required")

    id_a = str(candidate_id_a).strip()
    id_b = str(candidate_id_b).strip()
    if not id_a or not id_b:
        raise ReviewPackageError("Sample IDs must be non-empty")
    if id_a == id_b:
        raise ReviewPackageError(f"Self-pair rejected: sample_id_a ({id_a}) cannot equal sample_id_b ({id_b})")

    rows, pair_map, known_ids = load_package_candidates(output)

    if id_a not in known_ids or id_b not in known_ids:
        missing = [x for x in (id_a, id_b) if x not in known_ids]
        raise ReviewPackageError(f"Unknown sample ID(s) not in candidate queue: {', '.join(missing)}")

    pair_key = tuple(sorted((id_a, id_b)))
    if pair_key not in pair_map:
        raise ReviewPackageError(f"Candidate pair ({pair_key[0]}, {pair_key[1]}) is not present in the review queue")

    path = output / "decisions.jsonl"
    record = {
        "event_id": str(uuid.uuid4()),
        "reviewed_at_utc": datetime.now(timezone.utc).isoformat(),
        "reviewer": reviewer.strip(),
        "sample_id_a": pair_key[0],
        "sample_id_b": pair_key[1],
        "decision_category": category,
        "reason": reason.strip(),
    }
    output.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(record, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    return record


def get_package_progress(output_dir: Path) -> dict[str, Any]:
    rows, pair_map, known_ids = load_package_candidates(output_dir)
    resolved, stats = resolve_decisions(output_dir)
    total_candidates = len(rows)

    tier_totals = Counter()
    tier_reviewed = Counter()
    category_counts = Counter()
    pilot_total = 0
    pilot_reviewed = 0

    for row in rows:
        key = tuple(sorted((row["sample_id_a"], row["sample_id_b"])))
        tier = row["disjoint_tier"]
        tier_totals[tier] += 1
        is_pilot = "same_label_sample" in row.get("priority_categories", "").split(";")
        if is_pilot:
            pilot_total += 1

        if key in resolved:
            dec = resolved[key]
            tier_reviewed[tier] += 1
            if is_pilot:
                pilot_reviewed += 1
            category_counts[dec["decision_category"]] += 1

    total_reviewed = len(resolved)
    total_pending = total_candidates - total_reviewed
    pct = round((total_reviewed / total_candidates * 100), 2) if total_candidates > 0 else 0.0

    disjoint_progress = {}
    for tier in DISJOINT_TIER_NAMES:
        tot = tier_totals[tier]
        rev = tier_reviewed[tier]
        pend = tot - rev
        t_pct = round((rev / tot * 100), 2) if tot > 0 else 0.0
        disjoint_progress[tier] = {
            "total": tot,
            "reviewed": rev,
            "pending": pend,
            "percentage": t_pct,
        }

    return {
        "output_dir": str(output_dir),
        "total_candidate_pairs": total_candidates,
        "reviewed_pairs": total_reviewed,
        "pending_pairs": total_pending,
        "progress_percentage": pct,
        "disjoint_tier_progress": disjoint_progress,
        "pilot_calibration_90": {
            "total": pilot_total,
            "reviewed": pilot_reviewed,
            "pending": pilot_total - pilot_reviewed,
            "percentage": round((pilot_reviewed / pilot_total * 100), 2) if pilot_total > 0 else 0.0,
        },
        "decisions_by_category": {cat: category_counts[cat] for cat in sorted(DECISION_CATEGORIES)},
        "audit_quality": {
            "raw_event_count": stats["raw_event_count"],
            "repeated_events": stats["repeated_events"],
            "secondary_adjudications": stats["secondary_adjudications"],
            "unresolved_disagreements": stats["unresolved_disagreements"],
            "uncertain_cases_pending": stats["uncertain_cases"],
            "orphaned_events_count": len(stats["orphaned_events"]),
            "corrupt_records_count": len(stats["corrupt_records"]),
        },
    }


def list_pending_pairs(output_dir: Path, tier_filter: str = "all", include_uncertain: bool = False, limit: int = 20) -> tuple[list[dict[str, Any]], int]:
    rows, pair_map, known_ids = load_package_candidates(output_dir)
    resolved, stats = resolve_decisions(output_dir)

    target_tier = TIER_ALIASES.get(tier_filter.lower(), tier_filter.lower())

    pending_list = []
    for index, row in enumerate(rows, 1):
        key = tuple(sorted((row["sample_id_a"], row["sample_id_b"])))
        tier = row["disjoint_tier"]
        cats = set(row.get("priority_categories", "").split(";"))

        if target_tier == "pilot_calibration_all":
            if "same_label_sample" not in cats:
                continue
        elif target_tier != "all" and tier != target_tier:
            continue

        if key in resolved:
            res = resolved[key]
            if res["is_uncertain"] and include_uncertain:
                item = dict(row)
                item["pair_index"] = index
                item["review_status"] = "uncertain_manual_review_revisit"
                pending_list.append(item)
            elif res["has_conflict"]:
                item = dict(row)
                item["pair_index"] = index
                item["review_status"] = "disagreement_requires_arbitration"
                pending_list.append(item)
            else:
                continue
        else:
            item = dict(row)
            item["pair_index"] = index
            item["review_status"] = "unreviewed"
            pending_list.append(item)

    total_matching = len(pending_list)
    if limit > 0:
        return pending_list[:limit], total_matching
    return pending_list, total_matching


def format_status_report(progress: dict[str, Any]) -> str:
    lines = [
        "=" * 72,
        "NeuroAnvesha Review Package Progress Report",
        "=" * 72,
        f"Package Directory:            {progress['output_dir']}",
        f"Total Unique Candidate Pairs: {progress['total_candidate_pairs']}",
        f"Reviewed Pairs:               {progress['reviewed_pairs']} ({progress['progress_percentage']}%)",
        f"Pending Pairs:                {progress['pending_pairs']}",
        "",
        "Progress by Disjoint Tier:",
    ]
    for tier, data in progress["disjoint_tier_progress"].items():
        lines.append(f"  {tier:30s} {data['reviewed']:5d} / {data['total']:5d} ({data['percentage']:6.2f}%) | Pending: {data['pending']:5d}")

    pilot = progress["pilot_calibration_90"]
    lines.extend([
        f"  {'[Subtotal] 90 Calibration Pilot':30s} {pilot['reviewed']:5d} / {pilot['total']:5d} ({pilot['percentage']:6.2f}%) | Pending: {pilot['pending']:5d}",
        "",
        "Decisions by Category:",
    ])
    for cat, cnt in progress["decisions_by_category"].items():
        lines.append(f"  {cat:30s} {cnt:5d}")

    audit = progress["audit_quality"]
    lines.extend([
        "",
        "Event Audit & Data Quality:",
        f"  Total Raw Decision Events:    {audit['raw_event_count']}",
        f"  Repeated Events:              {audit['repeated_events']}",
        f"  Secondary Adjudications:      {audit['secondary_adjudications']}",
        f"  Unresolved Disagreements:     {audit['unresolved_disagreements']}",
        f"  Uncertain Cases Pending:      {audit['uncertain_cases_pending']}",
        f"  Orphaned Events:              {audit['orphaned_events_count']}",
        f"  Corrupt Records:              {audit['corrupt_records_count']}",
        "=" * 72,
    ])
    return "\n".join(lines)


def prepare(proposal_dir: Path, audit_dir: Path, dataset_root: Path, output: Path, same_label_sample: int = 30, seed: int = 20261030) -> dict[str, Any]:
    proposal_dir, audit_dir, dataset_root = (p.resolve(strict=True) for p in (proposal_dir, audit_dir, dataset_root))
    output = output.resolve(strict=False)
    repo = Path(__file__).resolve().parents[2]
    if output.exists() or output == repo or repo in output.parents or output == dataset_root or output in dataset_root.parents or dataset_root in output.parents:
        raise ReviewPackageError("Output must be a new directory outside Git and separate from the dataset.")
    if same_label_sample < 0:
        raise ReviewPackageError("Same-label sample size cannot be negative")
    entries, counts = select_candidates(proposal_dir, audit_dir, same_label_sample, seed)
    output.mkdir(parents=True, exist_ok=False)
    sheets = create_contact_sheets(entries, dataset_root, output)
    fields = list(entries[0]) if entries else []
    with (output / "review-priority.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader(); writer.writerows(entries)
    (output / "decisions.jsonl").touch(exist_ok=True)
    summary = {"status": "HUMAN_REVIEW_REQUIRED_NO_DECISIONS_INFERRED", "proposal_dir": str(proposal_dir), "audit_dir": str(audit_dir), "dataset_root": str(dataset_root), "seed": seed, "priority_counts": counts, "contact_sheet_count": sheets, "pairs_per_contact_sheet": 8, "decision_categories": sorted(DECISION_CATEGORIES), "decisions_recorded_during_package_creation": 0}
    (output / "README.md").write_text("# Residual pair review package\n\n" + json.dumps(summary, indent=2) + "\n\n## Review guidance\n\nOpen the PNG listed in the `contact_sheet` column for each row of `review-priority.csv`. Compare both panels; image similarity is a screening signal, not proof of identity. Reviewers should independently record one category and a concise reason. Use `confirmed_identical` only for the same decoded image; `confirmed_transformed_copy` for an established transformed/re-encoded copy; `visually_similar_distinct` for distinct acquisitions/content; and `uncertain_manual_review` when evidence is insufficient. Do not infer patient identity from filenames. Do not change source labels or split assignments.\n\n## Append a decision\n\nRun from the repository root, replacing IDs and the reason with the selected CSV row and your observation:\n\n```powershell\npython tools\\dataset_audit\\review_residual_pairs.py `\n  --output-dir $env:NEUROANVESHA_REVIEW_ROOT `\n  --record SAMPLE_ID_A SAMPLE_ID_B `\n  --decision uncertain_manual_review `\n  --reason \"Needs second reviewer: explain what is unclear\" `\n  --reviewer \"Your Name\"\n```\n\nAllowed decisions: `confirmed_identical`, `confirmed_transformed_copy`, `visually_similar_distinct`, `uncertain_manual_review`. Both a reviewer and non-empty reason are required. Every event appends one JSON line to `decisions.jsonl`; prior events are not edited.\n", encoding="utf-8")
    sums = []
    for path in sorted(output.rglob("*")):
        if path.is_file() and path.name != "checksums.sha256":
            sums.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(output).as_posix()}")
    (output / "checksums.sha256").write_text("\n".join(sums) + "\n", encoding="utf-8")
    return {**summary, "unique_pair_count": len(entries)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proposal-dir", type=Path)
    parser.add_argument("--audit-dir", type=Path)
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--same-label-sample", type=int, default=30)
    parser.add_argument("--seed", type=int, default=20261030)
    parser.add_argument("--record", nargs=2, metavar=("SAMPLE_A", "SAMPLE_B"))
    parser.add_argument("--pair-index", type=int, metavar="N", help="1-based candidate index in review-priority.csv to record or inspect")
    parser.add_argument("--decision", choices=sorted(DECISION_CATEGORIES))
    parser.add_argument("--reason")
    parser.add_argument("--reviewer")
    parser.add_argument("--status", action="store_true", help="Print progress and decision audit status")
    parser.add_argument("--pending", nargs="?", const="all", default=None, metavar="TIER", help="List unreviewed candidate pairs in the specified tier (default: all)")
    parser.add_argument("--include-uncertain", action="store_true", help="Include uncertain cases when listing pending pairs")
    parser.add_argument("--limit", type=int, default=20, help="Maximum number of pending pairs to display (default: 20, 0 for unlimited)")
    parser.add_argument("--json", action="store_true", help="Output status/pending results in JSON format")

    args = parser.parse_args(argv)
    output_dir = args.output_dir.resolve(strict=False)

    try:
        if args.status:
            progress = get_package_progress(output_dir)
            if args.json:
                print(json.dumps(progress, indent=2))
            else:
                print(format_status_report(progress))
            return 0

        if args.pending is not None:
            pairs, total_count = list_pending_pairs(
                output_dir,
                tier_filter=args.pending,
                include_uncertain=args.include_uncertain,
                limit=args.limit,
            )
            if args.json:
                print(json.dumps({"tier": args.pending, "total_matching": total_count, "returned": len(pairs), "pairs": pairs}, indent=2))
            else:
                target_alias = TIER_ALIASES.get(args.pending.lower(), args.pending)
                print(f"Pending review candidate pairs for tier '{target_alias}' (total pending: {total_count}, displaying: {len(pairs)}):")
                print("-" * 80)
                for p in pairs:
                    idx = p["pair_index"]
                    id_a, id_b = p["sample_id_a"], p["sample_id_b"]
                    lbl_a, lbl_b = p["canonical_label_a"], p["canonical_label_b"]
                    prt_a, prt_b = p["proposed_partition_a"], p["proposed_partition_b"]
                    dist = int(p["dhash_distance"])
                    sheet = p.get("contact_sheet", "")
                    st = p.get("review_status", "")
                    print(f"  [Index {idx:4d}] {id_a} <-> {id_b} | {lbl_a} ({prt_a}) vs {lbl_b} ({prt_b}) | dHash: {dist:2d} | Sheet: {sheet} | Status: {st}")
                print("-" * 80)
                if total_count > len(pairs):
                    print(f"  ... {total_count - len(pairs)} more pairs pending. Use --limit 0 to show all.")
            return 0

        if args.pair_index is not None and not args.decision:
            # Inspection mode for a single pair by index
            pair = lookup_pair_by_index(output_dir, args.pair_index)
            if args.json:
                print(json.dumps(pair, indent=2))
            else:
                print(f"Candidate Pair #{pair['pair_index']} Details:")
                print(f"  Sample ID A:       {pair['sample_id_a']} (canonical label: {pair['canonical_label_a']}, partition: {pair['proposed_partition_a']})")
                print(f"  Path A:            {pair['path_a']}")
                print(f"  Sample ID B:       {pair['sample_id_b']} (canonical label: {pair['canonical_label_b']}, partition: {pair['proposed_partition_b']})")
                print(f"  Path B:            {pair['path_b']}")
                print(f"  dHash Distance:    {pair['dhash_distance']}")
                print(f"  Disjoint Tier:     {pair['disjoint_tier']}")
                print(f"  Priority Tags:     {pair['priority_categories']}")
                print(f"  Contact Sheet:     {pair['contact_sheet']}")
            return 0

        if args.record or (args.pair_index is not None and args.decision):
            if not args.decision or not args.reason or not args.reviewer:
                raise ReviewPackageError("Recording a decision requires --decision, --reason, and --reviewer")

            if args.pair_index is not None:
                pair = lookup_pair_by_index(output_dir, args.pair_index)
                if args.record:
                    sorted_rec = sorted(args.record)
                    sorted_idx = sorted((pair["sample_id_a"], pair["sample_id_b"]))
                    if sorted_rec != sorted_idx:
                        raise ReviewPackageError(f"Provided --record IDs {sorted_rec} do not match pair #{args.pair_index} ({sorted_idx})")
                sample_a, sample_b = pair["sample_id_a"], pair["sample_id_b"]
            else:
                sample_a, sample_b = args.record

            record = append_decision(output_dir, sample_a, sample_b, args.decision, args.reason, args.reviewer)
            print(f"Decision recorded for pair {record['sample_id_a']} <-> {record['sample_id_b']}: {record['decision_category']}")
            return 0

        # Package generation mode
        if not args.proposal_dir or not args.audit_dir or not args.dataset_root:
            raise ReviewPackageError("Package generation requires --proposal-dir, --audit-dir, and --dataset-root")
        result = prepare(args.proposal_dir, args.audit_dir, args.dataset_root, output_dir, args.same_label_sample, args.seed)
        print(json.dumps(result, indent=2))
        return 0

    except (ReviewPackageError, OSError, ValueError, KeyError) as exc:
        print(f"REVIEW_PACKAGE_ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
