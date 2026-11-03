#!/usr/bin/env python3
"""Build a provisional group-aware split from confirmed pixel identity only."""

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


class SplitError(RuntimeError):
    pass


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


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


def build_groups(audit_dir: Path, mirror_dir: Path | None = None, decisions_file: Path | None = None):
    manifest_rows = read_csv(audit_dir / "manifest.csv")
    manifest = {r["sample_id"]: r for r in manifest_rows}
    uf = UF(manifest)
    confirmed_edges: set[tuple[str, str, str]] = set()
    groups = read_csv(audit_dir / "exact-duplicate-groups.csv")
    for row in groups:
        if row.get("match_type") != "decoded_pixel_sha256":
            continue
        ids = json.loads(row["sample_ids"])
        for index, a in enumerate(ids):
            for b in ids[index + 1:]:
                uf.union(a, b)
                confirmed_edges.add((min(a, b), max(a, b), "decoded_pixel"))
    if mirror_dir:
        for row in read_csv(mirror_dir / "mirror-candidates.csv"):
            if row.get("decoded_pixel_exact", "").casefold() != "true":
                continue
            a, b = row["sample_id_a"], row["sample_id_b"]
            if a not in manifest or b not in manifest:
                raise SplitError(f"Mirror report contains unknown sample IDs: {a}, {b}")
            uf.union(a, b)
            confirmed_edges.add((min(a, b), max(a, b), "exact_transformed_pixel"))
    validated_decisions = 0
    if decisions_file:
        for line_number, line in enumerate(decisions_file.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                decision = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SplitError(f"Malformed decision JSON on line {line_number}") from exc
            if decision.get("decision") not in {"confirmed_identical", "confirmed_transformed_copy"}:
                continue
            a, b = decision.get("sample_id_a"), decision.get("sample_id_b")
            if a not in manifest or b not in manifest or a == b:
                raise SplitError(f"Decision line {line_number} references unknown/invalid sample IDs")
            for side, sample in (("a", a), ("b", b)):
                row = manifest[sample]
                if decision.get(f"sha256_{side}") != row["file_sha256"] or decision.get(f"relative_path_{side}") != row["relative_path"]:
                    raise SplitError(f"Decision line {line_number} fails manifest path/hash validation")
            if not str(decision.get("reason", "")).strip():
                raise SplitError(f"Decision line {line_number} has no reviewer reason")
            uf.union(a, b)
            confirmed_edges.add((min(a, b), max(a, b), "human_confirmed"))
            validated_decisions += 1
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
    return manifest_rows, manifest, group_for, components, conflicting, confirmed_edges, validated_decisions


def assign_groups(manifest: dict[str, dict[str, str]], components: dict[str, list[str]], conflicting: set[str], seed: int, ratios=(0.70, 0.15, 0.15)):
    split_names = ("train", "validation", "test")
    eligible = [members for members in components.values() if not any(s in conflicting for s in members)]
    labels = sorted({r["canonical_label"] for r in manifest.values() if r["canonical_label"] and r["sample_id"] not in conflicting})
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
        for order, split in enumerate(split_names):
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


def generate(audit_dir: Path, mirror_dir: Path, output_dir: Path, decisions_file: Path | None = None, seed: int = 20261030):
    audit_dir, mirror_dir = audit_dir.resolve(strict=True), mirror_dir.resolve(strict=True)
    output_dir = output_dir.resolve(strict=False)
    repo = Path(__file__).resolve().parents[2]
    if output_dir == repo or repo in output_dir.parents or output_dir.exists():
        raise SplitError("Output must be a new, non-existing directory outside the repository.")
    rows, manifest, group_for, components, conflicting, edges, validated = build_groups(audit_dir, mirror_dir, decisions_file)
    assignment, split_counts, class_totals = assign_groups(manifest, components, conflicting, seed)
    output_dir.mkdir(parents=True, exist_ok=False)
    output_rows = []
    for row in rows:
        sample = row["sample_id"]
        output_rows.append({"sample_id": sample, "relative_path": row["relative_path"], "original_label": row["original_label"],
            "canonical_label": row["canonical_label"], "original_split": row["split"], "file_sha256": row["file_sha256"],
            "confirmed_group_id": group_for[sample], "group_label_conflict": sample in conflicting,
            "proposal_status": "quarantined_conflicting_group" if sample in conflicting else "provisional_assignment",
            "proposed_split": assignment.get(sample, "QUARANTINE_PENDING_REVIEW")} )
    fields = list(output_rows[0]) if output_rows else []
    with (output_dir / "proposed-manifest.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader(); writer.writerows(output_rows)
    # Residual approximate pairs across the newly proposed partitions; never used as grouping links.
    approximate_crossings = []
    for row in read_csv(audit_dir / "near-duplicate-pairs.csv"):
        a, b = row["sample_id_a"], row["sample_id_b"]
        sa, sb = assignment.get(a), assignment.get(b)
        if sa and sb and sa != sb:
            approximate_crossings.append({"sample_id_a": a, "sample_id_b": b, "path_a": row["path_a"], "path_b": row["path_b"], "label_a": row["label_a"], "label_b": row["label_b"], "original_split_a": row["split_a"], "original_split_b": row["split_b"], "proposed_split_a": sa, "proposed_split_b": sb, "hamming_distance": row["hamming_distance"]})
    with (output_dir / "residual-approximate-crossings.csv").open("w", encoding="utf-8", newline="") as f:
        fields = list(approximate_crossings[0]) if approximate_crossings else ["sample_id_a", "sample_id_b", "path_a", "path_b", "label_a", "label_b", "original_split_a", "original_split_b", "proposed_split_a", "proposed_split_b", "hamming_distance"]
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader(); writer.writerows(approximate_crossings)
    distribution = {split: {label: split_counts[split][label] for label in sorted(class_totals)} for split in ("train", "validation", "test")}
    group_split_sets: dict[str, set[str]] = defaultdict(set)
    for sample, split in assignment.items():
        group_split_sets[group_for[sample]].add(split)
    split_checks = {"confirmed_groups_crossing_splits": sum(len(splits) > 1 for splits in group_split_sets.values()), "all_confirmed_groups_within_one_split": all(len(splits) == 1 for splits in group_split_sets.values()), "quarantined_conflicting_sample_count": len(conflicting), "patient_level_independence": "UNVERIFIED"}
    summary = {"status": "PROVISIONAL_NOT_FROZEN", "seed": seed, "ratios": {"train": .7, "validation": .15, "test": .15}, "dataset_image_count": len(rows), "assigned_image_count": len(assignment), "confirmed_duplicate_group_count": len(components), "confirmed_duplicate_edge_count": len(edges), "validated_human_decision_count": validated, "conflicting_group_count": len({group_for[s] for s in conflicting}), "quarantined_conflicting_sample_count": len(conflicting), "class_distribution": distribution, "eligible_class_totals": dict(class_totals), "group_checks": split_checks, "residual_approximate_cross_split_pair_count": len(approximate_crossings), "approximate_matches_used_as_confirmed_groups": 0, "patient_level_independence": "UNVERIFIED", "audit_report_dir": str(audit_dir), "mirror_report_dir": str(mirror_dir), "decision_file": str(decisions_file.resolve()) if decisions_file else None, "generated_utc": datetime.now(timezone.utc).isoformat()}
    (output_dir / "split-summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    checksums = []
    for path in sorted(output_dir.iterdir(), key=lambda p: p.name):
        if path.is_file() and path.name != "checksums.sha256":
            checksums.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}")
    (output_dir / "checksums.sha256").write_text("\n".join(checksums) + "\n", encoding="utf-8")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-dir", type=Path, required=True)
    parser.add_argument("--mirror-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--decisions-file", type=Path)
    parser.add_argument("--seed", type=int, default=20261030)
    args = parser.parse_args(argv)
    try:
        print(json.dumps(generate(args.audit_dir, args.mirror_dir, args.output_dir, args.decisions_file, args.seed), indent=2))
    except (SplitError, OSError, KeyError, ValueError) as exc:
        print(f"SPLIT_ERROR: {exc}", file=sys.stderr); return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
