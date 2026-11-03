#!/usr/bin/env python3
"""Human review queue and side-by-side viewer for dataset audit candidates."""

from __future__ import annotations

import argparse
import csv
import html
import json
import os
import sys
import uuid
import webbrowser
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageOps

DECISIONS = {
    "identical": "confirmed_identical",
    "transformed": "confirmed_transformed_copy",
    "distinct": "visually_similar_distinct",
    "uncertain": "uncertain_manual_review",
}


class ReviewError(RuntimeError):
    pass


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def load_candidates(report_dir: Path, component_id: str | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    report_dir = report_dir.resolve(strict=True)
    manifest_rows = _read_csv(report_dir / "manifest.csv")
    manifest = {row["sample_id"]: row for row in manifest_rows}
    component_sizes = Counter(row.get("duplicate_component_id", "") for row in manifest_rows)
    component_sizes.pop("", None)
    largest_id, largest_size = component_sizes.most_common(1)[0] if component_sizes else (None, 0)
    selected_component = component_id or largest_id

    pair_rows = _read_csv(report_dir / "near-duplicate-pairs.csv")
    conflicts = _read_csv(report_dir / "label-conflicts.csv")
    conflict_pairs = {
        tuple(sorted(ids))
        for row in conflicts
        if row.get("match_type") == "perceptual_dhash_candidate"
        for ids in [row.get("sample_ids", "").split(",")]
        if len(ids) == 2
    }
    candidates: dict[tuple[str, str], dict[str, Any]] = {}
    for row in pair_rows:
        ids = tuple(sorted((row["sample_id_a"], row["sample_id_b"])))
        if selected_component and any(manifest.get(sample, {}).get("duplicate_component_id") != selected_component for sample in ids):
            continue
        first, second = (manifest.get(sample, {}) for sample in ids)
        item = {
            "sample_id_a": ids[0], "sample_id_b": ids[1],
            "relative_path_a": first.get("relative_path", ""), "relative_path_b": second.get("relative_path", ""),
            "original_label_a": first.get("original_label", ""), "original_label_b": second.get("original_label", ""),
            "canonical_label_a": first.get("canonical_label", ""), "canonical_label_b": second.get("canonical_label", ""),
            "split_a": first.get("split", ""), "split_b": second.get("split", ""),
            "sha256_a": first.get("file_sha256", ""), "sha256_b": second.get("file_sha256", ""),
            "hamming_distance": int(row["hamming_distance"]), "hash_bits": int(row.get("hash_bits", 64)),
            "cross_split": first.get("split") != second.get("split"),
            "label_conflict": ids in conflict_pairs,
            "duplicate_component_id": selected_component,
        }
        candidates[ids] = item
    # Exact decoded-pixel groups are definitive byte-independent identical pixels.
    exact_groups = [row for row in _read_csv(report_dir / "exact-duplicate-groups.csv") if row.get("match_type") == "decoded_pixel_sha256"]
    exact_pairs: dict[tuple[str, str], dict[str, Any]] = {}
    for group in exact_groups:
        ids = json.loads(group["sample_ids"])
        for i, left in enumerate(ids):
            for right in ids[i + 1:]:
                key = tuple(sorted((left, right)))
                if key in candidates:
                    candidates[key]["exact_pixel_match"] = True
                else:
                    a, b = (manifest.get(sample, {}) for sample in key)
                    exact_pairs[key] = {
                        "sample_id_a": key[0], "sample_id_b": key[1],
                        "relative_path_a": a.get("relative_path", ""), "relative_path_b": b.get("relative_path", ""),
                        "original_label_a": a.get("original_label", ""), "original_label_b": b.get("original_label", ""),
                        "canonical_label_a": a.get("canonical_label", ""), "canonical_label_b": b.get("canonical_label", ""),
                        "split_a": a.get("split", ""), "split_b": b.get("split", ""),
                        "sha256_a": a.get("file_sha256", ""), "sha256_b": b.get("file_sha256", ""),
                        "hamming_distance": 0, "hash_bits": 64,
                        "cross_split": a.get("split") != b.get("split"),
                        "label_conflict": a.get("canonical_label") != b.get("canonical_label"),
                        "exact_pixel_match": True, "duplicate_component_id": selected_component,
                    }
    candidates.update(exact_pairs)
    items = list(candidates.values())
    for item in items:
        item["priority"] = 0 if item.get("label_conflict") else 1 if item.get("cross_split") else 2
    items.sort(key=lambda item: (item["priority"], item["hamming_distance"], item["sample_id_a"], item["sample_id_b"]))
    component_edges = [item for item in items if item.get("duplicate_component_id") == selected_component]
    diagnostics = {
        "largest_component_id": largest_id,
        "largest_component_size": largest_size,
        "selected_component_id": selected_component,
        "selected_component_sample_count": component_sizes.get(selected_component, 0),
        "selected_component_candidate_edges": len(component_edges),
        "selected_component_label_conflict_edges": sum(bool(item["label_conflict"]) for item in component_edges),
        "selected_component_cross_split_edges": sum(bool(item["cross_split"]) for item in component_edges),
        "selected_component_exact_pixel_edges": sum(bool(item.get("exact_pixel_match")) for item in component_edges),
        "component_note": "Connected-component size counts transitively linked samples; it does not mean all members are duplicates.",
    }
    return items, diagnostics


def _safe_image_path(root: Path, relative: str) -> Path:
    path = (root / Path(relative)).resolve(strict=True)
    try:
        path.relative_to(root.resolve(strict=True))
    except ValueError as exc:
        raise ReviewError(f"Image path escapes dataset root: {relative}") from exc
    return path


def create_contact_sheet(item: dict[str, Any], dataset_root: Path, output: Path, panel_size: tuple[int, int] = (480, 480)) -> None:
    margin, caption_height = 14, 102
    canvas = Image.new("RGB", (panel_size[0] * 2 + margin * 3, panel_size[1] + caption_height + margin * 2), "#f2f3f5")
    draw = ImageDraw.Draw(canvas)
    for index, suffix in enumerate(("a", "b")):
        x = margin + index * (panel_size[0] + margin)
        source = _safe_image_path(dataset_root, item[f"relative_path_{suffix}"])
        with Image.open(source) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")
            image.thumbnail(panel_size, Image.Resampling.LANCZOS)
            canvas.paste(image, (x + (panel_size[0] - image.width) // 2, margin + (panel_size[1] - image.height) // 2))
        text = [f"{item[f'sample_id_{suffix}']}  |  {item[f'original_label_{suffix}']}  |  {item[f'split_{suffix}']}",
                f"SHA-256: {item[f'sha256_{suffix}']}", item[f'relative_path_{suffix}']]
        draw.multiline_text((x, panel_size[1] + margin), "\n".join(text), fill="#171717", spacing=4)
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output, format="PNG", optimize=True)


def _decision_history_path(output_dir: Path) -> Path:
    return output_dir / "decisions.jsonl"


def append_decision(output_dir: Path, item: dict[str, Any], decision: str, reason: str, reviewer: str) -> None:
    if decision not in DECISIONS.values():
        raise ReviewError(f"Unsupported decision: {decision}")
    if not reason.strip():
        raise ReviewError("A non-empty reason is required for every decision.")
    output_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "event_id": str(uuid.uuid4()), "reviewed_at_utc": datetime.now(timezone.utc).isoformat(),
        "reviewer": reviewer, "decision": decision, "reason": reason.strip(),
        "sample_id_a": item["sample_id_a"], "sample_id_b": item["sample_id_b"],
        "relative_path_a": item["relative_path_a"], "relative_path_b": item["relative_path_b"],
        "label_a": item["original_label_a"], "label_b": item["original_label_b"],
        "split_a": item["split_a"], "split_b": item["split_b"],
        "sha256_a": item["sha256_a"], "sha256_b": item["sha256_b"],
        "hamming_distance": item["hamming_distance"], "exact_pixel_match": bool(item.get("exact_pixel_match")),
        "duplicate_component_id": item.get("duplicate_component_id"),
        "label_conflict_candidate": bool(item.get("label_conflict")), "cross_split_candidate": bool(item.get("cross_split")),
    }
    with _decision_history_path(output_dir).open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(record, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _write_review_page(items: list[dict[str, Any]], dataset_root: Path, session_dir: Path, diagnostics: dict[str, Any]) -> Path:
    cards = []
    for index, item in enumerate(items, 1):
        sheet = session_dir / "contact-sheets" / f"pair-{index:04d}.png"
        create_contact_sheet(item, dataset_root, sheet)
        rel_sheet = sheet.relative_to(session_dir).as_posix()
        details = " | ".join([
            f"A {item['sample_id_a']} ({item['original_label_a']}, {item['split_a']}) SHA-256 {item['sha256_a']}",
            f"B {item['sample_id_b']} ({item['original_label_b']}, {item['split_b']}) SHA-256 {item['sha256_b']}",
            f"dHash distance {item['hamming_distance']}/64; conflict={item['label_conflict']}; cross-split={item['cross_split']}",
            f"Paths: {item['relative_path_a']} ↔ {item['relative_path_b']}",
        ])
        cards.append(f"<section><h2>Candidate {index}</h2><img src='{html.escape(rel_sheet)}'><p>{html.escape(details)}</p></section>")
    diag = html.escape(json.dumps(diagnostics, indent=2))
    page = "<!doctype html><meta charset='utf-8'><title>Dataset candidate review</title><style>body{font:15px sans-serif;max-width:1100px;margin:2em auto}section{border-bottom:1px solid #aaa;padding:1em 0}img{width:min(100%,1000px);height:auto}pre{background:#eee;padding:1em}</style>"
    page += "<h1>Candidate review</h1><p>Visual comparison only; this page does not change labels, files, exclusions, or split assignments.</p><h2>Component diagnostics</h2><pre>" + diag + "</pre>" + "".join(cards)
    target = session_dir / "review.html"
    target.write_text(page, encoding="utf-8")
    return target


def run_review(report_dir: Path, dataset_root: Path, output_dir: Path, limit: int | None = None, component_id: str | None = None, interactive: bool = False, reviewer: str = "unspecified", open_browser: bool = False) -> dict[str, Any]:
    report_dir, dataset_root = report_dir.resolve(strict=True), dataset_root.resolve(strict=True)
    output_dir = output_dir.resolve(strict=False)
    repo_root = Path(__file__).resolve().parents[2]
    if output_dir == repo_root or repo_root in output_dir.parents:
        raise ReviewError("Review outputs must remain outside the Git repository.")
    if output_dir == dataset_root or dataset_root in output_dir.parents or output_dir in dataset_root.parents:
        raise ReviewError("Review output and dataset source directories must not contain one another.")
    items, diagnostics = load_candidates(report_dir, component_id)
    if limit is not None:
        if limit < 1:
            raise ReviewError("--limit must be positive.")
        items = items[:limit]
    if not items:
        raise ReviewError("No candidate pairs selected for review.")
    output_dir.mkdir(parents=True, exist_ok=True)
    session_dir = output_dir / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8])
    session_dir.mkdir()
    page = _write_review_page(items, dataset_root, session_dir, diagnostics)
    if open_browser:
        webbrowser.open(page.as_uri())
    if interactive:
        for index, item in enumerate(items, 1):
            print(f"[{index}/{len(items)}] {item['sample_id_a']} ↔ {item['sample_id_b']} | distance={item['hamming_distance']} | conflict={item['label_conflict']} | cross-split={item['cross_split']}")
            print(f"  {item['relative_path_a']} [{item['original_label_a']}/{item['split_a']}]  vs  {item['relative_path_b']} [{item['original_label_b']}/{item['split_b']}]")
            key = input("Decision [i identical / t transformed / d distinct / u uncertain / s skip / q quit]: ").strip().lower()
            if key == "q":
                break
            if key == "s" or not key:
                continue
            if key not in DECISIONS:
                print("Unknown choice; candidate left undecided.")
                continue
            reason = input("Reason (required): ").strip()
            if not reason:
                print("Empty reason; candidate left undecided.")
                continue
            append_decision(output_dir, item, DECISIONS[key], reason, reviewer)
    return {"session_dir": str(session_dir), "review_page": str(page), "candidate_count": len(items), "decision_history": str(_decision_history_path(output_dir)), **diagnostics}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", required=True, type=Path)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path, help="External directory for append-only decisions and session contact sheets")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--component-id", help="Default: largest connected component")
    parser.add_argument("--interactive", action="store_true", help="Prompt for decisions and reasons")
    parser.add_argument("--reviewer", default="unspecified")
    parser.add_argument("--open-browser", action="store_true")
    args = parser.parse_args(argv)
    try:
        result = run_review(args.report_dir, args.dataset_root, args.output_dir, args.limit, args.component_id, args.interactive, args.reviewer, args.open_browser)
    except (ReviewError, OSError, KeyError, ValueError) as exc:
        print(f"REVIEW_ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
