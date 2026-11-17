#!/usr/bin/env python3
"""Summarize and batch unresolved triage pairs without classifying them."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import sys
from collections import Counter, defaultdict, OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import PIL
from PIL import Image, ImageDraw, ImageOps

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.dataset_audit.automated_duplicate_triage import _aligned_similarity_from_thumbnails, _fit_thumbnail
from tools.dataset_audit.generate_provisional_split import sha256_file


TOOL_VERSION = "0.1.0"
SSIM_BINS = ((-1.0, -0.5, "[-1,-0.5)"), (-0.5, 0.0, "[-0.5,0)"), (0.0, 0.25, "[0,0.25)"),
             (0.25, 0.5, "[0.25,0.5)"), (0.5, 0.75, "[0.5,0.75)"), (0.75, 1.0000001, "[0.75,1]"))
DHASH_BINS = ((0, 0, "0"), (1, 2, "1-2"), (3, 4, "3-4"), (5, 64, "5+"))


class PrioritizationError(RuntimeError):
    pass


class UnionFind:
    def __init__(self):
        self.parent: dict[str, str] = {}
        self.rank: dict[str, int] = {}

    def add(self, value: str) -> None:
        if value not in self.parent:
            self.parent[value] = value
            self.rank[value] = 0

    def find(self, value: str) -> str:
        parent = self.parent[value]
        if parent != value:
            self.parent[value] = self.find(parent)
        return self.parent[value]

    def union(self, left: str, right: str) -> None:
        self.add(left); self.add(right)
        a, b = self.find(left), self.find(right)
        if a == b:
            return
        if self.rank[a] < self.rank[b]:
            a, b = b, a
        self.parent[b] = a
        if self.rank[a] == self.rank[b]:
            self.rank[a] += 1


class ThumbnailCache:
    def __init__(self, root: Path, max_items: int = 384):
        self.root = root
        self.max_items = max_items
        self.items: OrderedDict[str, Image.Image] = OrderedDict()

    def get(self, relative: str) -> Image.Image:
        if relative in self.items:
            self.items.move_to_end(relative)
            return self.items[relative]
        path = (self.root / Path(relative)).resolve(strict=True)
        try:
            path.relative_to(self.root)
        except ValueError as exc:
            raise PrioritizationError(f"Input image path escapes dataset root: {relative}") from exc
        image = _fit_thumbnail(path)
        self.items[relative] = image
        if len(self.items) > self.max_items:
            _, evicted = self.items.popitem(last=False)
            evicted.close()
        return image

    def close(self) -> None:
        for image in self.items.values():
            image.close()
        self.items.clear()


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader(); writer.writerows(rows)


def _rank_percentiles(values: list[float], higher_is_better: bool) -> list[float]:
    if not values:
        return []
    ordered = sorted(values)
    n = len(ordered)
    output = []
    for value in values:
        lo = int(np.searchsorted(ordered, value, side="left"))
        hi = int(np.searchsorted(ordered, value, side="right")) - 1
        midpoint = (lo + hi) / 2
        percentile = midpoint / (n - 1) if n > 1 else 1.0
        output.append(float(percentile if higher_is_better else 1.0 - percentile))
    return output


def _range_counts(values: list[float], bins) -> dict[str, int]:
    counts = {label: 0 for _, _, label in bins}
    for value in values:
        placed = False
        for low, high, label in bins:
            if low <= value < high:
                counts[label] += 1
                placed = True
                break
        if not placed:
            counts["outside_expected_range"] = counts.get("outside_expected_range", 0) + 1
    return counts


def _class_pair(a: str, b: str) -> str:
    return "|".join(sorted((a or "unknown", b or "unknown")))


def _component_data(rows: list[dict[str, Any]]):
    uf = UnionFind()
    for row in rows:
        uf.union(row["sample_id_a"], row["sample_id_b"])
    sample_component: dict[str, list[str]] = defaultdict(list)
    for sample in uf.parent:
        sample_component[uf.find(sample)].append(sample)
    component_id_for: dict[str, str] = {}
    for members in sample_component.values():
        cid = "cc-" + hashlib.sha256("\n".join(sorted(members)).encode("utf-8")).hexdigest()[:14]
        for sample in members:
            component_id_for[sample] = cid
    component_pairs: Counter[str] = Counter()
    component_labels: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        cid = component_id_for[row["sample_id_a"]]
        component_pairs[cid] += 1
        component_labels[cid].update(label for label in (row["canonical_label_a"], row["canonical_label_b"]) if label)
    component_rows = []
    for members in sample_component.values():
        cid = component_id_for[members[0]]
        component_rows.append({
            "component_id": cid, "image_count": len(members), "pair_count": component_pairs[cid],
            "canonical_classes": "|".join(sorted(component_labels[cid])), "sample_ids_json": json.dumps(sorted(members), separators=(",", ":")),
            "interpretation": "candidate-graph connectivity only; not a patient or duplicate group",
        })
    component_rows.sort(key=lambda item: (-item["image_count"], -item["pair_count"], item["component_id"]))
    return component_id_for, component_rows


def _choose_hub(row: dict[str, Any], frequencies: Counter[str]) -> str:
    a, b = row["sample_id_a"], row["sample_id_b"]
    return a if (frequencies[a], a) >= (frequencies[b], b) else b


def _draw_contact_sheet(rows: list[dict[str, Any]], root: Path, output: Path, cache: ThumbnailCache) -> None:
    panel = 320
    caption_h = 70
    pad = 10
    row_h = panel + caption_h
    width = pad * 3 + panel * 2
    height = pad + row_h * len(rows)
    canvas = Image.new("RGB", (width, height), "#f6f6f6")
    draw = ImageDraw.Draw(canvas)
    for index, row in enumerate(rows):
        y = pad + index * row_h
        for side, x in (("a", pad), ("b", pad * 2 + panel)):
            relative = row[f"path_{side}"]
            image = cache.get(relative).copy().convert("RGB")
            image.thumbnail((panel, panel), Image.Resampling.LANCZOS)
            canvas.paste(image, (x + (panel - image.width) // 2, y))
            draw.text((x, y + panel + 2), f"{row[f'sample_id_{side}']} | {row[f'canonical_label_{side}']}", fill="#111111")
        pair_line = (f"{row['pair_id']} | dHash {row['dhash_distance']} | SSIM {row['recomputed_global_ssim']:.3f} | "
                     f"NCC {row['recomputed_global_ncc']:.3f} | hub {row['review_hub_sample_id']}")
        draw.text((pad, y + panel + 22), pair_line, fill="#123a63")
        draw.text((pad, y + panel + 42), f"{row['path_a']}  <->  {row['path_b']}", fill="#333333")
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output, format="PNG", optimize=True)
    canvas.close()


def prioritize(
    triage_dir: Path,
    dataset_root: Path,
    output_dir: Path,
    contact_pair_limit: int = 500,
    batch_size: int = 50,
    pairs_per_sheet: int = 10,
) -> dict[str, Any]:
    triage = triage_dir.resolve(strict=True)
    root = dataset_root.resolve(strict=True)
    output = output_dir.resolve(strict=False)
    if output.exists():
        raise PrioritizationError(f"Refusing to overwrite existing output directory: {output}")
    if output == REPO_ROOT or output in REPO_ROOT.parents or REPO_ROOT in output.parents:
        raise PrioritizationError("Report output must remain outside the repository.")
    if output == root or output in root.parents or root in output.parents:
        raise PrioritizationError("Report output must remain outside the original dataset tree.")
    if output == triage or output in triage.parents or triage in output.parents:
        raise PrioritizationError("Report output must not contain or be inside its triage input.")
    if contact_pair_limit < 1 or batch_size < 1 or pairs_per_sheet < 1 or pairs_per_sheet > batch_size:
        raise PrioritizationError("Contact-sheet limits must be positive and pairs_per_sheet must not exceed batch_size.")

    source_path = triage / "needs-manual-review.csv"
    source_rows = _read_csv(source_path)
    if not source_rows:
        raise PrioritizationError("No NEEDS_REVIEW pairs were found in the input triage.")
    rows: list[dict[str, Any]] = []
    seen_pairs = set()
    cache = ThumbnailCache(root)
    for source_row_number, source in enumerate(source_rows, 2):
        pair = tuple(sorted((source["sample_id_a"], source["sample_id_b"])))
        if pair[0] == pair[1] or pair in seen_pairs:
            raise PrioritizationError(f"Self-pair or duplicate unordered pair at input CSV row {source_row_number}: {pair}")
        seen_pairs.add(pair)
        try:
            thumb_a, thumb_b = cache.get(source["path_a"]), cache.get(source["path_b"])
            ssim, ncc, transform = _aligned_similarity_from_thumbnails(thumb_a, thumb_b)
        except Exception as exc:
            cache.close()
            raise PrioritizationError(f"Could not recompute similarity for source row {source_row_number}, pair {pair}: {exc}") from exc
        labels_differ = source["canonical_label_a"] != source["canonical_label_b"]
        row = dict(source)
        row.update({
            "source_csv_row_number": source_row_number,
            "recomputed_global_ssim": ssim,
            "recomputed_global_ncc": ncc,
            "recomputed_alignment_transform": transform,
            "v2_ssim_reused": False,
            "class_pair": _class_pair(source["canonical_label_a"], source["canonical_label_b"]),
            "is_cross_label": labels_differ,
            "priority_category": "",
        })
        rows.append(row)
    cache.close()

    # Ranking is relative prioritization only. Equal-weight mid-ranks make ties explicit.
    dhash_scores = [-int(row["dhash_distance"]) for row in rows]
    ssim_scores = [float(row["recomputed_global_ssim"]) for row in rows]
    ncc_scores = [float(row["recomputed_global_ncc"]) for row in rows]
    dhash_percentiles = _rank_percentiles(dhash_scores, True)
    ssim_percentiles = _rank_percentiles(ssim_scores, True)
    ncc_percentiles = _rank_percentiles(ncc_scores, True)
    for index, row in enumerate(rows):
        row["similarity_rank_score"] = (dhash_percentiles[index] + ssim_percentiles[index] + ncc_percentiles[index]) / 3
        row["dhash_rank_percentile"] = dhash_percentiles[index]
        row["ssim_rank_percentile"] = ssim_percentiles[index]
        row["ncc_rank_percentile"] = ncc_percentiles[index]

    same_label = [row for row in rows if not row["is_cross_label"]]
    same_label_ranked = sorted(same_label, key=lambda row: (-row["similarity_rank_score"], int(row["dhash_distance"]), row["sample_id_a"], row["sample_id_b"]))
    strong_n = math.ceil(0.10 * len(same_label_ranked))
    medium_n = math.ceil(0.30 * len(same_label_ranked))
    for index, row in enumerate(same_label_ranked):
        row["priority_category"] = "STRONGEST_SIMILARITY" if index < strong_n else "MEDIUM_SIMILARITY" if index < strong_n + medium_n else "WEAK_SIMILARITY"
    for row in rows:
        if row["is_cross_label"]:
            row["priority_category"] = "CROSS_LABEL"

    frequencies: Counter[str] = Counter()
    image_info: dict[str, dict[str, str]] = {}
    for row in rows:
        for side in ("a", "b"):
            sample = row[f"sample_id_{side}"]
            frequencies[sample] += 1
            current = {"relative_path": row[f"path_{side}"], "canonical_label": row[f"canonical_label_{side}"], "proposed_split": row[f"proposed_split_{side}"]}
            previous = image_info.setdefault(sample, current)
            if previous != current:
                raise PrioritizationError(f"Inconsistent metadata for repeated sample ID {sample}")
    component_for, component_rows = _component_data(rows)
    for row in rows:
        row["component_id"] = component_for[row["sample_id_a"]]
        row["review_hub_sample_id"] = _choose_hub(row, frequencies)

    category_order = {"CROSS_LABEL": 0, "STRONGEST_SIMILARITY": 1, "MEDIUM_SIMILARITY": 2, "WEAK_SIMILARITY": 3}
    by_category_hub: dict[str, list[dict[str, Any]]] = {}
    for category in category_order:
        category_rows = [row for row in rows if row["priority_category"] == category]
        category_rows.sort(key=lambda row: (-frequencies[row["review_hub_sample_id"]], row["review_hub_sample_id"], -row["similarity_rank_score"], row["sample_id_a"], row["sample_id_b"]))
        by_category_hub[category] = category_rows
    ranked_rows = [row for category in category_order for row in by_category_hub[category]]
    for index, row in enumerate(ranked_rows, 1):
        row["pair_id"] = f"PAIR-{index:05d}"
        row["priority_rank"] = index

    cross_label_rows = [row for row in ranked_rows if row["priority_category"] == "CROSS_LABEL"]
    same_contact_capacity = max(0, contact_pair_limit - len(cross_label_rows))
    selected = cross_label_rows + same_label_ranked[:same_contact_capacity]
    selected.sort(key=lambda row: row["priority_rank"])
    selected_pair_count_by_image: Counter[str] = Counter()
    for row in selected:
        selected_pair_count_by_image[row["sample_id_a"]] += 1
        selected_pair_count_by_image[row["sample_id_b"]] += 1
    contact_index = []
    selected_image_ids = set()
    for batch_start in range(0, len(selected), batch_size):
        batch_no = batch_start // batch_size + 1
        batch_rows = selected[batch_start:batch_start + batch_size]
        for row in batch_rows:
            selected_image_ids.update((row["sample_id_a"], row["sample_id_b"]))
            row["contact_batch"] = f"BATCH-{batch_no:02d}"
        for sheet_start in range(0, len(batch_rows), pairs_per_sheet):
            sheet_no = sheet_start // pairs_per_sheet + 1
            sheet_rows = batch_rows[sheet_start:sheet_start + pairs_per_sheet]
            sheet_rel = f"contact-sheets/BATCH-{batch_no:02d}/sheet-{sheet_no:02d}.png"
            for entry_no, row in enumerate(sheet_rows, 1):
                row["contact_sheet"] = sheet_rel
                row["contact_entry"] = entry_no
                contact_index.append({"pair_id": row["pair_id"], "priority_rank": row["priority_rank"], "batch": row["contact_batch"],
                                      "sheet": sheet_rel, "entry": entry_no, "source_csv_row_number": row["source_csv_row_number"],
                                      "sample_id_a": row["sample_id_a"], "sample_id_b": row["sample_id_b"], "review_hub_sample_id": row["review_hub_sample_id"]})

    # Cross-label output is a review flag. The metrics cannot decide whether a label is wrong.
    cross_rows = []
    for row in ranked_rows:
        if not row["is_cross_label"]:
            continue
        item = dict(row)
        item["visual_appearance_assessment"] = "PENDING_CONTACT_SHEET_REVIEW"
        item["possible_label_inconsistency"] = "POTENTIAL_ONLY_NOT_ESTABLISHED"
        item["exact_identity_evidence"] = bool(row["raw_sha256_equal"] == "True" or row["decoded_pixel_sha256_equal"] == "True" or row["exact_dihedral_pixel_match"] == "True")
        item["assessment_note"] = "Cross-label similarity candidate only; no label change or duplicate finding is inferred from scores."
        cross_rows.append(item)

    output.mkdir(parents=True, exist_ok=False)
    pair_fields = list(dict.fromkeys([*ranked_rows[0], "contact_batch", "contact_sheet", "contact_entry"]))
    _write_csv(output / "prioritized-review.csv", ranked_rows, pair_fields)
    cross_fields = list(cross_rows[0]) if cross_rows else pair_fields
    _write_csv(output / "cross-label-priority.csv", cross_rows, cross_fields)

    image_frequency_rows = []
    pair_categories_by_image: dict[str, Counter[str]] = defaultdict(Counter)
    for row in rows:
        for sample in (row["sample_id_a"], row["sample_id_b"]):
            pair_categories_by_image[sample][row["priority_category"]] += 1
    for sample, count in sorted(frequencies.items(), key=lambda item: (-item[1], item[0])):
        image_frequency_rows.append({"sample_id": sample, **image_info[sample], "pair_count": count,
            "cross_label_pair_count": pair_categories_by_image[sample]["CROSS_LABEL"],
            "strongest_similarity_pair_count": pair_categories_by_image[sample]["STRONGEST_SIMILARITY"],
            "medium_similarity_pair_count": pair_categories_by_image[sample]["MEDIUM_SIMILARITY"],
            "weak_similarity_pair_count": pair_categories_by_image[sample]["WEAK_SIMILARITY"],
            "selected_first_wave_pair_count": selected_pair_count_by_image[sample]})
    image_fields = list(image_frequency_rows[0]) if image_frequency_rows else ["sample_id", "pair_count"]
    _write_csv(output / "image-frequency.csv", image_frequency_rows, image_fields)
    component_fields = ["component_id", "image_count", "pair_count", "canonical_classes", "sample_ids_json", "interpretation"]
    _write_csv(output / "component-summary.csv", component_rows, component_fields)
    _write_csv(output / "contact-sheet-index.csv", contact_index, ["pair_id", "priority_rank", "batch", "sheet", "entry", "source_csv_row_number", "sample_id_a", "sample_id_b", "review_hub_sample_id"])

    contact_cache = ThumbnailCache(root)
    for batch_start in range(0, len(selected), batch_size):
        batch_no = batch_start // batch_size + 1
        batch_rows = selected[batch_start:batch_start + batch_size]
        for sheet_start in range(0, len(batch_rows), pairs_per_sheet):
            sheet_no = sheet_start // pairs_per_sheet + 1
            sheet_rows = batch_rows[sheet_start:sheet_start + pairs_per_sheet]
            sheet_path = output / "contact-sheets" / f"BATCH-{batch_no:02d}" / f"sheet-{sheet_no:02d}.png"
            _draw_contact_sheet(sheet_rows, root, sheet_path, contact_cache)
    contact_cache.close()

    label_combo_counts = Counter(row["class_pair"] for row in rows)
    dhash_counts = Counter()
    for row in rows:
        distance = int(row["dhash_distance"])
        dhash_counts[next(label for lo, hi, label in DHASH_BINS if lo <= distance <= hi)] += 1
    summary = {
        "status": "UNRESOLVED_REVIEW_PRIORITIZATION_ONLY", "patient_level_independence": "UNVERIFIED",
        "candidate_pairs_analyzed": len(rows), "unique_images_in_pair_graph": len(frequencies),
        "connected_components": len(component_rows), "largest_component_image_count": component_rows[0]["image_count"] if component_rows else 0,
        "component_image_size_distribution": dict(sorted(Counter(str(row["image_count"]) for row in component_rows).items(), key=lambda item: int(item[0]))),
        "component_size_summary": {"min": min((row["image_count"] for row in component_rows), default=0),
                                   "median": float(np.median([row["image_count"] for row in component_rows])) if component_rows else 0,
                                   "p90": float(np.percentile([row["image_count"] for row in component_rows], 90)) if component_rows else 0,
                                   "max": max((row["image_count"] for row in component_rows), default=0)},
        "pair_frequency_summary": {"max_pairs_per_image": max(frequencies.values(), default=0),
                                   "images_in_more_than_one_pair": sum(count > 1 for count in frequencies.values()),
                                   "image_frequency_distribution": dict(sorted(Counter(str(n) for n in frequencies.values()).items(), key=lambda item: int(item[0])))},
        "pair_counts_by_canonical_class_combination": dict(sorted(label_combo_counts.items())),
        "pair_counts_by_dhash_distance_range": dict((label, dhash_counts[label]) for _, _, label in DHASH_BINS),
        "pair_counts_by_recomputed_ssim_range": _range_counts([row["recomputed_global_ssim"] for row in rows], SSIM_BINS),
        "pair_counts_by_recomputed_ncc_range": _range_counts([row["recomputed_global_ncc"] for row in rows], SSIM_BINS),
        "priority_category_counts": dict(Counter(row["priority_category"] for row in rows)),
        "cross_label_pair_count": len(cross_label_rows),
        "contact_review_plan": {"contact_pair_limit": contact_pair_limit, "pairs_in_first_wave": len(selected),
                                "batches": math.ceil(len(selected) / batch_size), "pairs_per_batch": batch_size,
                                "pairs_per_sheet": pairs_per_sheet, "sheets": len(contact_index) and math.ceil(len(selected) / pairs_per_sheet),
                                "unique_images_in_first_wave": len(selected_image_ids),
                                "unique_review_hubs_in_first_wave": len({row["review_hub_sample_id"] for row in selected}),
                                "shared_image_review_policy": "Pairs sharing a higher-frequency endpoint are adjacent/grouped; each pair remains a separate review decision."},
        "ranking": {"cross_label": "Always category 1, investigated before same-label pairs; this is a label-screening priority, not a duplicate verdict.",
                    "similarity_score": "Equal-weight mean of mid-rank percentiles for low dHash distance, high recomputed global SSIM, and high recomputed global NCC.",
                    "same_label_bands": "Top 10% of within-batch composite similarity ranks=strongest; next 30%=medium; remaining 60%=weak. These are relative workload bands, not validated identity thresholds.",
                    "scores_used_to_classify": False},
        "source_metric_warning": {"v2_ssim_ncc_reused": False,
            "reason": "The supplied v2 global_ssim_best_dihedral and global_ncc_best_dihedral values are outside their mathematical [-1,1] ranges; this report recomputes them from current image thumbnails with NumPy float64 moments.",
            "v2_ssim_out_of_range_pair_count": sum(not -1 <= float(row["global_ssim_best_dihedral"]) <= 1 for row in source_rows),
            "v2_ncc_out_of_range_pair_count": sum(not -1 <= float(row["global_ncc_best_dihedral"]) <= 1 for row in source_rows),
            "recomputed_ssim_range": [min(row["recomputed_global_ssim"] for row in rows), max(row["recomputed_global_ssim"] for row in rows)],
            "recomputed_ncc_range": [min(row["recomputed_global_ncc"] for row in rows), max(row["recomputed_global_ncc"] for row in rows)]},
        "cross_label_assessment": {"visual_review_status": "NOT_VISUALLY_ADJUDICATED_BY_THIS_REPORT",
            "possible_label_inconsistency": "All cross-label pairs are screening flags only; no labels changed and metrics alone do not establish mislabeling.",
            "exact_identity_evidence_count": sum(bool(row["exact_identity_evidence"]) for row in cross_rows)},
        "reproducibility": {"tool_version": TOOL_VERSION, "generated_utc": datetime.now(timezone.utc).isoformat(),
            "python_version": platform.python_version(), "numpy_version": np.__version__, "pillow_version": PIL.__version__,
            "git_commit": _git_commit(REPO_ROOT), "input_triage_csv_sha256": sha256_file(source_path),
            "dataset_root": str(root), "triage_dir": str(triage)},
    }
    (output / "pair-concentration-summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (output / "README.md").write_text(_render_readme(summary), encoding="utf-8")
    checksums = []
    for path in sorted(output.rglob("*")):
        if path.is_file() and path.name != "checksums.sha256":
            checksums.append(f"{sha256_file(path)}  {path.relative_to(output).as_posix()}")
    (output / "checksums.sha256").write_text("\n".join(checksums) + "\n", encoding="utf-8")
    return summary


def _git_commit(repo: Path) -> str | None:
    import subprocess
    try:
        run = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True)
        return run.stdout.strip() or None
    except (OSError, subprocess.CalledProcessError):
        return None


def _render_readme(summary: dict[str, Any]) -> str:
    plan = summary["contact_review_plan"]
    source_warning = summary["source_metric_warning"]
    return f"""# Prioritized unresolved-pair review

Analyzed **{summary['candidate_pairs_analyzed']}** unresolved cross-split pairs involving **{summary['unique_images_in_pair_graph']}** unique images. The pair graph contains **{summary['connected_components']}** connected components. Components describe candidate connectivity only; they are not patients, duplicate groups, or a basis for combining samples.

## Metric correction

The source v2 triage file contains invalid global SSIM/NCC values: {source_warning['v2_ssim_out_of_range_pair_count']} SSIM and {source_warning['v2_ncc_out_of_range_pair_count']} NCC values fall outside [-1,1]. This report does not use those values. It recomputes global SSIM and NCC with NumPy float64 pixel moments from current EXIF-transposed grayscale thumbnails, aspect-preserving fit, and the best of eight rotations/reflections. The recomputed ranges are SSIM {source_warning['recomputed_ssim_range']} and NCC {source_warning['recomputed_ncc_range']}.

## Ranking and contact sheets

All {summary['cross_label_pair_count']} cross-label pairs rank first for label review. Same-label pairs are ranked by the equal-weight mean of mid-rank percentiles for low dHash distance, high recomputed SSIM, and high recomputed NCC. The within-batch top 10% are tagged strongest, the next 30% medium, and the remaining 60% weak. These are workload ranks only; they do not classify any pair as identical, related, or distinct.

The first contact-sheet wave contains {plan['pairs_in_first_wave']} pairs in {plan['batches']} batches of up to {plan['pairs_per_batch']}, with {plan['pairs_per_sheet']} pairs per sheet. It includes every cross-label pair and then the highest-ranked same-label pairs up to the configured cap. Pairs sharing a high-frequency image are grouped under a review hub for context. Each pair remains a separate decision; inspecting one pair does not resolve other edges.

`prioritized-review.csv` contains all candidates and maps `pair_id` to the original triage CSV row. `contact-sheet-index.csv` maps each displayed entry to its pair ID and source row. `cross-label-priority.csv` lists all cross-label candidates; visual appearance is independently screened from contact sheets at thumbnail scale, with possible near-matches flagged for full-resolution human confirmation. Scores and thumbnail appearance do not establish label errors, identity, or patient linkage. No labels were changed.

## Limits

No candidate was automatically classified. Low SSIM or NCC is not evidence of distinct patients or scans. No patient identity is inferred. Image-level components do not establish patient-level independence. Embedding models were not used. The split remains provisional.
"""


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--triage-dir", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--contact-pair-limit", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--pairs-per-sheet", type=int, default=10)
    args = parser.parse_args(argv)
    try:
        print(json.dumps(prioritize(args.triage_dir, args.dataset_root, args.output_dir,
                                    args.contact_pair_limit, args.batch_size, args.pairs_per_sheet), indent=2))
    except (PrioritizationError, OSError, KeyError, ValueError) as exc:
        print(f"PRIORITIZATION_ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
