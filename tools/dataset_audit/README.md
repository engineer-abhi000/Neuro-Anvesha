# NeuroAnvesha dataset audit

This is a read-only, CPU-only Python audit utility. It inventories image files, decodes image metadata, hashes file bytes and canonical RGB pixels, identifies exact and perceptual duplicate candidates, reports cross-split candidates and label conflicts, and emits a reproducible manifest plus a provisional group-aware split proposal. It does not alter source files or train models.

## Runtime

- Python 3.10 or newer
- Pillow 12.1.0 (`requirements.txt` is pinned)
- NumPy (used by automated residual-pair SSIM/NCC measurement)
- Standard library otherwise

When the pinned Pillow version is not already present, install dependencies in a dedicated virtual environment before running. No network access is needed for the audit itself.

## Run

From the repository root in PowerShell:

```powershell
$env:NEUROANVESHA_DATA_ROOT = '<external dataset directory>'
$env:NEUROANVESHA_AUDIT_ROOT = '<external audit output parent directory>'
python -m venv .venv-audit
.\.venv-audit\Scripts\python.exe -m pip install -r tools\dataset_audit\requirements.txt
\.venv-audit\Scripts\python.exe tools\dataset_audit\audit_images.py `
  --root $env:NEUROANVESHA_DATA_ROOT `
  --output-dir "$env:NEUROANVESHA_AUDIT_ROOT\audit-run-REPLACE-ME"
```

Replace `REPLACE-ME` with a unique name for a new external output directory; the tool refuses an existing directory and refuses output under the repository or inside/around the source tree. It does not copy source images. The input root is recursively enumerated without following symlinks.

## Outputs

The output directory contains `manifest.csv`, `counts.json`, exact duplicate groups, perceptual candidate pairs, cross-split candidates, label-conflict candidates, decode and extension mismatch reports, unrecognized files, a provisional split assignment, split checks, configuration, a summary, and SHA-256 checksums for generated reports. The configuration and summary record the Kaggle Version 2 source URL and the stated CC BY 4.0 license while explicitly marking upstream rights unresolved and unapproved. Filenames and relative paths are present in the external report; protect that directory accordingly.

The manifest records both original folders and canonical labels (`pituitary` → `pituitary_tumor`, `notumor` → `no_tumor`), raw-file SHA-256, EXIF-transposed RGB pixel SHA-256, decoded format, mode, channel count, dimensions, bytes, and a stable path-derived sample ID. Dataset archive checksum is recorded as unavailable when only an extracted directory exists; a deterministic image-file tree digest is included instead.

Perceptual screening uses 64-bit dHash over grayscale images. For each image it selects the minimum hash across its eight rotations/reflections, then uses a default Hamming radius of 5. These are candidates for visual review, not proof of identical content. The provisional split generator groups exact raw-file SHA-256 matches, exact decoded-pixel matches, exact transformed-pixel matches from the mirror report, and human-confirmed duplicate pairs. Perceptual candidates are never automatically joined into confirmed groups. Unresolved approximate-pair endpoints and all members of their confirmed groups are ineligible for the test partition; the generator reports affected groups/classes and any class that cannot be represented in test rather than relaxing this rule. A fixed seed controls deterministic assignment. The assignment is explicitly not frozen or approved. Patient-level independence remains unverified without reliable patient groups.

## Human review decisions and provisional split generation

The review tool appends one JSON object per line to `decisions.jsonl`. The required schema is:

```json
{"event_id":"<unique event id>","reviewed_at_utc":"2026-11-02T10:00:00+00:00","reviewer":"Reviewer Name","sample_id_a":"<sample id>","sample_id_b":"<sample id>","decision_category":"visually_similar_distinct","reason":"Concise evidence for the decision."}
```

Supported `decision_category` values are `confirmed_identical`, `confirmed_transformed_copy`, `visually_similar_distinct`, and `uncertain_manual_review`. IDs are treated as an unordered pair. Every event must have a unique event ID, a timezone-bearing ISO-8601 timestamp, non-empty reviewer and reason, two distinct IDs present in the audit manifest, and a pair present in `review-priority.csv`. The queue and manifest are authoritative for paths and raw-file SHA-256. Optional JSON fields `relative_path_a`, `relative_path_b`, `sha256_a`, and `sha256_b` are accepted only as assertions and must match the manifest; do not use them as a replacement for the trusted queue/manifest join.

The generator rejects malformed JSON, missing/empty fields, unknown categories or IDs, unqueued pairs, duplicate event IDs/records, metadata mismatches, and conflicting definitive decisions. Repeated concordant decisions are allowed. As in `resolve_decisions`, an uncertain event plus one consistent definitive category is a secondary adjudication; two different definitive categories are a conflict and stop generation.

Decision semantics:

- `confirmed_identical` and `confirmed_transformed_copy` add a confirmed relationship. Their connected component is assigned as one group; cross-label components retain the existing quarantine behavior.
- `visually_similar_distinct` adds no group edge and removes only that exact pair from the unresolved approximate-pair report. Other pairs involving either sample remain independently reportable.
- `uncertain_manual_review` adds no group edge and remains unresolved in the residual report and summary.
- Unreviewed approximate pairs remain unresolved. They are never promoted to confirmed groups based on dHash alone.

Example (choose an output path that does not already exist):

```powershell
python tools\dataset_audit\generate_provisional_split.py `
  --audit-dir E:\BEProject\audit-run-<version> `
  --mirror-dir E:\BEProject\mirror-run-<version> `
  --decisions-file E:\BEProject\review-run-<version>\decisions.jsonl `
  --review-queue E:\BEProject\review-run-<version>\review-priority.csv `
  --output-dir E:\BEProject\split-proposal-<new-version> `
  --seed 20261111 `
  --expected-review-queue-sha256 7ae0fbb096d59cb2120a23006d055454ea7c844d79bb5aa35e2600b6da6aff17
```

`--review-queue` may be omitted when `review-priority.csv` is beside the decision file. When a decision file is supplied, `--expected-review-queue-sha256` is required and must match the trusted provenance summary; a mismatch or missing expected digest stops generation. Never copy the expected value from the legacy sidecar when it disagrees with the trusted November 3 summary. The output retains all unresolved approximate candidates in `residual-approximate-risk.csv`, including candidate disposition, partition crossing, and test-ineligibility fields; `residual-approximate-crossings.csv` is the crossing subset. The summary records the actual queue digest, unresolved-pair count, test-ineligible samples/groups/classes, and test-class infeasibility. Original source partition is retained in each proposed-manifest row. The output remains `PROVISIONAL_NOT_FROZEN`; patient-level independence remains `UNVERIFIED`.

### Explicit quarantine for unresolved label conflicts

For a conservative split proposal, pass a separate CSV with required columns `sample_id,quarantine_reason` and optional `source_pair_ids`. This records a temporary exclusion without asserting that the pair is duplicate, distinct, or mislabeled. If any listed sample belongs to a confirmed duplicate component, the generator excludes the entire component so confirmed groups remain intact. The output retains the quarantine file, marks each excluded sample in `proposed-manifest.csv`, and records explicit and group-expanded quarantine counts and all input hashes. It does not alter human decisions or resolve approximate pairs.

```csv
sample_id,quarantine_reason,source_pair_ids
<sample-id>,unadjudicated_cross_label_visual_candidate,PAIR-00001;PAIR-00002
```

Add `--quarantine-file E:\BEProject\review-package\quarantine.csv` to the split command above. Optionally add `--review-evidence-dir E:\BEProject\review-package` to retain the focused review CSV and summary and fingerprint its checksum manifest. Only include rows that are deliberately held out pending review; an empty/unknown ID or reason is rejected. The resulting status remains `PROVISIONAL_NOT_FROZEN`.

## Versioned review-package integrity reports

Do not repair or overwrite an existing review package's checksum file after decisions have been appended. Preserve the original package, then create an integrity report in a new, non-existing versioned directory. The report records the input paths, sizes and SHA-256 hashes for `decisions.jsonl` and `review-priority.csv`, a UTC timestamp, report schema/tool versions, and (when `--repo` is supplied) the repository Git commit. It includes its own checksum manifest.

```powershell
python tools\dataset_audit\record_review_integrity.py `
  --review-package E:\BEProject\review-run-<version> `
  --output-dir E:\BEProject\review-integrity-<new-version> `
  --repo E:\NeuroAnvesha
```

Never reuse an existing report directory. Keep each report alongside the review package version it fingerprints. The report fingerprints inputs; it does not make stale package checksums valid, validate reviewer judgments, or change split status.

## Tests

Run the standard-library test suite without installing test dependencies:

```powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
python -m unittest discover -s tools\dataset_audit\tests -v
```
