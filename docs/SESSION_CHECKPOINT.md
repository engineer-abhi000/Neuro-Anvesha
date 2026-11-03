# NeuroAnvesha session checkpoint

## Current restart state — 2026-11-02 (Asia/Calcutta)

**Workspace:** repository root
**Active phase:** Phase 0 repository stabilization. Dataset review and Objective 1 real-data experiments remain gated; the acquisition-readiness notes below are historical.

### Latest dataset-review task (2026-11-01)

Prepared and verified the residual approximate-pair visual-review package at `$env:NEUROANVESHA_REVIEW_ROOT`. The package is external to Git and contains:

- `review-priority.csv`: 4,162 unique canonical pairs selected from 7,855 raw residual rows / 7,855 unique source pairs.
- `contact-sheets\`: 521 sheets, up to eight candidate pairs per sheet.
- `decisions.jsonl`: empty at package creation. A read-only status check on 2026-11-02 found one `visually_similar_distinct` decision and 4,161 pending pairs; decision logging remains append-only and requires a category, reviewer, and non-empty reason.
- `README.md`: package summary and consistent-review instructions.
- `checksums.sha256`: checksums for generated package files.

Priority membership counts (categories may overlap): test dHash distance 0 = 1,545; different labels involving Test = 94; test dHash distance 1–2 = 1,211; touches a confirmed duplicate group = 2,193; same-label sample = 90. Same-label sample coverage is 30 each for Train–Validation, Train–Test, and Validation–Test.

Package verification completed on 2026-11-01: all 2,159 unique selected source images existed, decoded, and matched recorded SHA-256 values; every contact-sheet image panel was pixel-checked against its selected source image; 521/521 sheets verified; queue pair uniqueness, summary counts, empty decision log, and package checksums verified. The test record separately documents that the complete dataset-audit suite passed 16 tests on 2026-10-31, with non-failing `ResourceWarning`s in two synthetic split tests. `git diff --check` passed during that verification.

### Current code changes in the workspace

- Updated `tools/dataset_audit/review_residual_pairs.py` to canonicalize reversed pairs, deduplicate before counting, reject conflicting repeated-pair metadata, report raw and unique counts, and use fixed `train`, `validation`, `test` ordering for deterministic same-label samples. The decision CLI accepts only output-dir plus decision fields when appending.
- Updated `tools/dataset_audit/tests/test_review_residual_pairs.py` with duplicate/reversed-row, metadata-conflict, deterministic order/count, partition-name, contact-sheet, and decision-log tests.
- The shared `ai-service/` code now contains the FastAPI health/model-status foundation, manifest data pipeline, three torchvision classifiers, synthetic-tested train/validation engine, M5.1 runner, M6.1 benchmark/comparison, and the M6.2 Colab staging script. Its 42 synthetic tests passed in the current audit; no real MRI training or Spring-to-Python inference integration is established. M6.2 staging has not been verified in Colab.
- Earlier Phase 1 documentation updates remain in `docs/dataset-card.md`, `docs/experiment-protocol.md`, `docs/dataset-audit-plan.md`, and `docs/nickparvar-v2-acquisition-plan.md`.
- Dataset audit, mirror audit, visual review, and provisional split tools/tests are under `tools/dataset_audit/`.
- No Git commit or push was made. Current worktree contains uncommitted documentation and `tools/` changes; inspect `git status --short` before further edits.

### Important data and approval status

- Source images: `$env:NEUROANVESHA_DATA_ROOT`; leave unchanged.
- Base audit: `$env:NEUROANVESHA_AUDIT_ROOT\audit-final-20261030`.
- Mirror audit: `$env:NEUROANVESHA_AUDIT_ROOT\audit-mirror-final-20261030`.
- Provisional split proposal: `$env:NEUROANVESHA_AUDIT_ROOT\split-proposal-final-20261030`; **PROVISIONAL_NOT_FROZEN**.
- Earlier residual review output paths `review-residual-20261030` and `review-residual-20261031` must be left untouched. The 20261031 output is the earlier incomplete package; use only the `review-residual-20261101` package under `$env:NEUROANVESHA_REVIEW_ROOT` as the verified package.
- Human review is incomplete: the latest checked status has 1 `visually_similar_distinct` decision and 4,161 pending pairs. Similarity candidates remain unconfirmed unless adjudicated as duplicates by reviewers. Do not relabel, exclude, merge approximate candidates, or freeze another split based on unreviewed matches.
- Patient-level independence remains **unverified**. Rights for upstream components remain unresolved. No real MRI model training, connected model inference, Docker action, or PostgreSQL operation is established. Synthetic AI-service tests have run; no database changes were made during this Phase 0 audit.

### Resume commands

```powershell
Set-Location (git rev-parse --show-toplevel)
Get-Content -Encoding UTF8 'docs\SESSION_CHECKPOINT.md'
python -m unittest discover -s tools\dataset_audit\tests -v
Import-Csv "$env:NEUROANVESHA_REVIEW_ROOT\review-priority.csv" | Select-Object -First 10
Get-Content "$env:NEUROANVESHA_REVIEW_ROOT\README.md"
```

Append a human decision (replace IDs/reason/reviewer with the reviewed candidate and evidence):

```powershell
python tools\dataset_audit\review_residual_pairs.py `
  --output-dir $env:NEUROANVESHA_REVIEW_ROOT `
  --record SAMPLE_ID_A SAMPLE_ID_B `
  --decision uncertain_manual_review `
  --reason "Explain the visual evidence or uncertainty" `
  --reviewer "Your Name"
```

Allowed decision categories: `confirmed_identical`, `confirmed_transformed_copy`, `visually_similar_distinct`, `uncertain_manual_review`. Each invocation appends to the log; do not edit prior events. Next work should begin with the human review. Wait for the project owner's approval before changing exclusions, labels, or split design, and do not train a model before explicit approval.

## Historical context (superseded)

The 2026-10-29 checkpoint described dataset acquisition readiness before the externally staged Version 2 folder and audit tools were available. Its acquisition-only status, paths, and proposed tooling were superseded by the current restart state at the top of this file. Candidate research and unresolved rights questions remain summarized in `docs/dataset-card.md`.

The acquisition commands retained in `docs/nickparvar-v2-acquisition-plan.md` are historical examples only. Do not use them for the already-staged dataset. Current audit and review instructions are in `tools/dataset_audit/README.md`.

## GitHub-readiness review (2026-11-02)

Repository ignore rules and documentation were reviewed for publication. Dataset images, generated manifests/reports, contact sheets, review decisions, split proposals, model checkpoints, and credentials remain outside Git. The latest dataset-audit run discovered 25 tests: 1 passed and 24 test methods errored while Windows denied access to temporary fixture directories; cleanup also received access denied. The AI-service synthetic suite passed 42 tests. See `docs/PROJECT_PROGRESS_TRACKER.md` for the dated test record.
