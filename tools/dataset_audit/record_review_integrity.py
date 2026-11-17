#!/usr/bin/env python3
"""Write a versioned integrity report without changing a review package."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path


TOOL_VERSION = "0.2.0"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def current_git_commit(repo: Path) -> str | None:
    try:
        result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True, text=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip() or None


def create_report(review_package: Path, output_dir: Path, repo: Path | None = None) -> dict:
    package = review_package.resolve(strict=True)
    output = output_dir.resolve(strict=False)
    if output.exists():
        raise FileExistsError(f"Integrity report output already exists: {output}")
    inputs = {
        "decisions.jsonl": package / "decisions.jsonl",
        "review-priority.csv": package / "review-priority.csv",
    }
    for name, path in inputs.items():
        if not path.is_file():
            raise FileNotFoundError(f"Required review input not found: {path}")
    report = {
        "report_schema_version": 1,
        "tool_version": TOOL_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "review_package_path": str(package),
        "git_commit": current_git_commit(repo.resolve(strict=True)) if repo else None,
        "inputs": {name: {"path": str(path), "sha256": sha256_file(path), "size_bytes": path.stat().st_size} for name, path in inputs.items()},
    }
    output.mkdir(parents=True, exist_ok=False)
    (output / "integrity-report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    report_hash = sha256_file(output / "integrity-report.json")
    (output / "checksums.sha256").write_text(f"{report_hash}  integrity-report.json\n", encoding="utf-8")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-package", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="New, non-existing versioned report directory")
    parser.add_argument("--repo", type=Path, help="Repository root used to record the current Git commit")
    args = parser.parse_args(argv)
    report = create_report(args.review_package, args.output_dir, args.repo)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
