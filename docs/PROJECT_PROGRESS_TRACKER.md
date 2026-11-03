# NeuroAnvesha Project Progress Tracker

**Last updated:** 2026-11-03 (Asia/Calcutta)
**Repository:** repository root
**Project phase:** Unified Phase 1 dataset readiness and Objective 1/2 experiment preparation; real-data experiments remain gated

## Status legend

- `NOT_STARTED` — work has not begun.
- `IN_PROGRESS` — work is underway and incomplete.
- `COMPLETED` — the stated milestone is complete, with evidence recorded.
- `BLOCKED` — progress requires a named decision or external input.
- `PROVISIONAL` — an artifact or decision exists but is awaiting review or approval.

`READY_WITH_CAVEATS` means prerequisites support beginning a preparation task, while retaining limitations and without implying broader approval. `SUPERSEDED` marks a historical blocker clarified by later evidence.

## 1. Project overview and current implementation scope

NeuroAnvesha is a five-objective brain MRI research project with a React/Vite frontend, Spring Boot REST/JDBC backend, PostgreSQL/Flyway schema, and a separate FastAPI/PyTorch AI service. The AI service contains the M1-M6.1 software pipeline: manifest validation and preprocessing, three torchvision classifiers, synthetic-tested training/validation, checkpointing, and benchmark comparison. The M6.2 Colab staging script is present but has not been verified in Colab. No real MRI training, validated performance result, or Python inference integration with Spring Boot is established. Dataset review and research-use gates remain open.

The working dataset is an externally staged 7,200-image tree. The owner confirms Kaggle acquisition and supplies the exact Masoud Nickparvar *Brain Tumor MRI Dataset* listing URL, with screenshots identifying Version 2 and CC BY 4.0. Its screenshot size (167.85 MB) matches the local ZIP's 167,848,957-byte uncompressed member total, and the 7,200-file split/class counts align. This strongly supports the association but does not cryptographically bind the ZIP hash to that Kaggle release. The ZIP/extraction were byte-matched in M5.2A. Uploader authority over every source image and upstream component rights remain unresolved; research-use rights are not marked approved. See `docs/M5.2A-archive-provenance-assessment.md` and `docs/M5.2B-acquisition-provenance-investigation.md`.

## 2. Objectives

| Objective | Scope | Status | Evidence / gate |
|---|---|---|---|
| Objective 1 — lightweight brain tumor classification | Four-class MRI classification using candidate lightweight models, reproducible training, and evaluation. | `IN_PROGRESS` / research use `BLOCKED` | Loader, preprocessing, MobileNetV3-Small, EfficientNet-B0, ResNet18, trainer, and benchmark code are present and synthetically tested. No real-data training or validated result; rights, human duplicate review, patient independence, and split approval remain open. |
| Objective 2 — model optimization | Transfer learning, fine-tuning, augmentation, hyperparameter optimization, and controlled performance/efficiency comparisons. | `IN_PROGRESS` (preparation only) / experiments `NOT_STARTED` | Pretrained model constructors, optional horizontal flip, optimizers/schedulers, and reproducibility metadata exist. The experiment runner rejects pretrained weights; layer freezing/unfreezing and automated HPO are absent. No optimization experiments or results. Requires an approved Objective 1 baseline. |
| Objective 3 — explainability | Grad-CAM or a suitable method to visualize prediction-relevant regions. | `NOT_STARTED` | No implementation or validated explanation found. |
| Objective 4 — tumor segmentation | U-Net or suitable method for localization, segmentation, and measurement. | `NOT_STARTED` | No segmentation implementation or annotation pipeline found. |
| Objective 5 — longitudinal MRI monitoring | Compare multiple scans over time and quantify tumor-size or other defined changes. | `NOT_STARTED` | No longitudinal data workflow or measurement implementation found. |

## 3. Completed milestones

| Milestone | Status | Result / evidence |
|---|---|---|
| Dataset setup and local inspection | `COMPLETED` | Dataset is available outside Git through `$env:NEUROANVESHA_DATA_ROOT`; extracted `Training`/`Testing` tree inspected read-only. |
| M5.2A local ZIP fingerprint and extraction correspondence | `COMPLETED` | Observed ZIP SHA-256: `882817250048C78EF7A759CF23E540D7B581F2327B16663C9D3DB12F5D2FFDB4`; all 7,200 members match the external extraction by path, size, and per-file SHA-256. No embedded source/version/license metadata was present. This does not authenticate the ZIP as a Kaggle release. See `docs/M5.2A-archive-provenance-assessment.md`. |
| M5.2C Kaggle Version 2 evidence reconciliation | `COMPLETED` | Owner confirms Kaggle download and supplies `https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset?select=Testing`; screenshots identify owner Masoud Nickparvar, title, Version 2 (167.85 MB), 7,200 files, class/folder structure, 400 Testing files per class (1,600 total), and CC BY 4.0. The local uncompressed member total is 167,848,957 bytes (167.85 decimal MB); local counts are 1,400 Training and 400 Testing per class (5,600/1,600 total). Association is strongly supported, not cryptographically proven. Upstream rights remain unresolved. See M5.2B report. |
| M5.3 provisional real-dataset manifest | `PROVISIONAL` | External manifest: `%USERPROFILE%\.neuroanvesha\datasets\nickparvar_kaggle_v2_candidate_manifest_v1.csv`; SHA-256 `c3eb5b723fd7a1ff459febbfc4320d9b6e5e5c937c50afebfced3287c0410720`; generated 2026-11-02 04:57:59 UTC. Schema 1; dataset ID `nickparvar_kaggle_v2_candidate`; 7,200 rows. Reuses seed-20261030 70/15/15 proposal: 5,040/1,080/1,080, balanced 1,260/270/270 per class; confirmed groups are kept together, approximate candidates were not used as confirmed links; source Training/Testing retained as `source_partition`. Technical validation passed, but human review, patient independence, source-hash-to-Kaggle-release binding, and upstream rights remain unresolved. Not approved for final evaluation. |
| Image integrity audit | `COMPLETED` | 7,200 images; 7,196 JPEG payloads and 4 PNG payloads with `.jpg` suffixes; 0 decode errors; mixed modes and dimensions. Report: `$env:NEUROANVESHA_AUDIT_ROOT\audit-final-20261030`. |
| Exact and approximate duplicate audits | `COMPLETED` | Raw SHA-256: 153 groups, 187 extra copies, no raw-hash group crossing supplied splits. Decoded-pixel audit: 277 groups, 111 crossing supplied splits. dHash: 19,351 approximate candidate pairs, not confirmed duplicates. Mirror audit tested horizontal, vertical, and both-axis flips: 4 exact transformed pairs, separately from approximate candidates. Reports are under `$env:NEUROANVESHA_AUDIT_ROOT`. |
| Dataset card and experiment protocol | `COMPLETED` | Updated with local inspection/audit findings, status, limitations, and no-training gate: `docs/dataset-card.md`, `docs/experiment-protocol.md`. |
| Provisional split generation | `PROVISIONAL` | A group-aware 70/15/15 proposal exists under `$env:NEUROANVESHA_AUDIT_ROOT\split-proposal-final-20261030`; it is explicitly `PROVISIONAL_NOT_FROZEN`. |
| Residual leakage-risk assessment | `COMPLETED` | Assessed 7,855 approximate cross-partition pairs; residual approximate matches remain unresolved. Assessment is recorded in the project history and proposal reports. |
| Human-review package generation and verification (2026-11-01) | `COMPLETED` | Package under `$env:NEUROANVESHA_REVIEW_ROOT`; 4,162 unique queue pairs and 521 contact sheets, external to Git. Images/contact-sheet panels and checksums were verified. `decisions.jsonl` was empty at package creation. This milestone means package preparation is complete; human review is not. |
| M1-M4 AI service foundation, data pipeline, architectures, and trainer | `COMPLETED` (software milestone) | `ai-service/app/`, `ml/data/`, `ml/preprocessing/`, `ml/models/`, `ml/training/`, `ml/evaluation/`, and synthetic tests. At the original M1-M4 verification, 42/42 tests passed; the Objective 1 sprint added focused coverage and the latest full suite ran 47/47 (see test record). No real MRI training or performance evidence. |
| M5.1 readiness and experiment runner | `COMPLETED` (software milestone) | `ml/data/readiness.py` and `ml/training/run_experiment.py` provide technical readiness reporting and train/validation or training-only smoke execution. Technical validity does not establish rights, patient independence, or human adjudication. |
| M6.1 benchmark and comparison | `COMPLETED` (software milestone) | `ml/training/benchmark.py` and `ml/evaluation/compare.py` compare validation histories; smoke and invalid metrics are excluded by regression-tested logic. No real-data benchmark has run. |
| M6.2 Colab dataset staging | `IN_PROGRESS` | `ai-service/tools/stage_colab_dataset.py` is present and validates paths, file hashes, counts, preserved manifest fields, and existing M2 readiness when run. It has not been executed in Colab and has no dedicated tests. |
| Unified Phase 1 readiness and Objective 1/2 demo preparation | `COMPLETED` (documentation/preparation only) | Added the readiness assessment, Objective 1/2 implementation status, and demonstration guide. Current read-only manifest digest/counts and external human-review status recorded. No real training, split approval, or Colab staging run. Dataset-audit test retry remains blocked by Windows temporary-directory ACL behavior. |
| Objective 1 completion sprint | `COMPLETED` (software and synthetic demonstration only) | Added execution/model/dataset/checkpoint/timing metadata, fixed comparison parameter-count extraction, added CPU synthetic inference profiling, excluded marked synthetic histories from research comparison by default, and added three-architecture synthetic train/validation/checkpoint-restore/comparison tooling. AI-service suite: 47/47 passed. Synthetic outputs are external and explicitly non-research. |

## 4. Dataset statistics and limitations

| Property | Audited result |
|---|---:|
| Total | 7,200 images |
| Supplied Training / Testing | 5,600 / 1,600 |
| Per class in supplied split | 1,400 Training and 400 Testing for each of glioma, meningioma, pituitary, and no tumor |
| Decoded formats | 7,196 JPEG; 4 PNG files carrying `.jpg` extensions |
| Modes | L: 3,067; RGB: 4,129; RGBA: 3; P: 1 |
| Dimensions | 447 distinct width/height pairs; width 150–1,375, height 167–1,446; 5,014 are 512×512 |
| Unreadable images | 0 |
| Raw SHA-256 duplicate groups | 153 groups / 187 extra copies; 0 raw-hash groups cross supplied splits |
| Exact decoded-pixel groups | 277; 111 groups cross supplied splits |
| dHash candidates | 19,351; approximate similarity does not prove duplication |
| Flip audit | 4 exact transformed pixel pairs (vertical or both-axis); no exact horizontal-flip pair. Approximate flip candidates are separate and unconfirmed. |

**Limitations:** Patient identifiers/grouping are unavailable in the local folder, so patient-level independence is `UNVERIFIED`. Source/patient provenance cannot be inferred from filenames. Upstream data rights remain unresolved. The supplied split is not assumed leakage-free. Perceptual candidates and visual resemblance are screening evidence only; do not automatically merge, relabel, or exclude samples.

## 5. Provisional split statistics

**Overall status: `PROVISIONAL` — `PROVISIONAL_NOT_FROZEN`.** The split is not approved for final evaluation or reporting. It uses confirmed decoded-pixel/exact-transformed groups only; no human decisions were available when generated. Conflicting confirmed-label groups would be quarantined, but the current proposal reports zero such groups.

| Class | Train | Validation | Test |
|---|---:|---:|---:|
| Glioma | 1,260 | 270 | 270 |
| Meningioma | 1,260 | 270 | 270 |
| No tumor | 1,260 | 270 | 270 |
| Pituitary tumor | 1,260 | 270 | 270 |
| **Total** | **5,040** | **1,080** | **1,080** |

Confirmed groups have zero proposed cross-split crossings. There are **7,855 residual approximate cross-partition pairs**; these were not used as confirmed grouping links and remain a leakage risk. Patient-level independence remains `UNVERIFIED`.

## 5a. Human review status update (2026-11-02)

A read-only `review_residual_pairs.py --status` check of the external review package found 1 recorded `visually_similar_distinct` decision and 4,161 pending pairs out of 4,162. No confirmed duplicate or transformed-copy decisions, secondary adjudications, disagreements, uncertain decisions, orphaned events, or corrupt records were reported. The remaining queue is not complete; this single decision does not approve or change the provisional split.

## 6. Human-review package

**Location:** `$env:NEUROANVESHA_REVIEW_ROOT` (outside the public Git repository).

Contents include `review-priority.csv`, 521 PNG contact sheets, `decisions.jsonl` (empty at creation), `README.md` review instructions, and `checksums.sha256`. The queue contains 4,162 unique canonical pairs selected from 7,855 raw rows. Priority memberships overlap: test distance 0 = 1,545; different-label candidates involving Test = 94; test distance 1–2 = 1,211; pairs touching a confirmed duplicate group = 2,193; same-label sample = 90 (30 per cross-partition combination). Reviewers should use the contact-sheet path in the CSV and append decisions with a reason; no decision is inferred by the tool.

## 7. Pending human review and completion criteria

**Status: `IN_PROGRESS`** (package ready; review not yet performed).

1. Review prioritized test-involving and different-label candidates first, then pairs touching confirmed groups, then the balanced same-label sample.
2. For each pair, record exactly one provisional category and a concise visual reason: `confirmed_identical`, `confirmed_transformed_copy`, `visually_similar_distinct`, or `uncertain_manual_review`.
3. Preserve the append-only decision history. Do not edit source labels, source images, or the existing proposal while reviewing.
4. Have a second reviewer adjudicate uncertain and different-label cases.
5. Consider review complete only when the intended queue has recorded decisions, unresolved cases are explicitly identified, conflicting-label duplicate groups are reviewed, and the review log is validated and backed up. Record reviewer(s), date, queue coverage, unresolved count, and evidence in the progress log.

## 8. Next milestones after dataset adjudication

| Next milestone | Status | Completion gate |
|---|---|---|
| Adjudicate decisions and reconcile confirmed groups | `NOT_STARTED` | Human decisions validated; uncertain and label-conflict cases documented; no automated inference from dHash. |
| Reassess split design | `BLOCKED` | Requires completed adjudication and project-owner review. Generate only a new **provisional** proposal after approval; do not freeze without explicit approval. |
| Resolve dataset rights/provenance and patient limitations | `IN_PROGRESS` | Document upstream rights evidence and any patient/source mapping evidence; retain `UNVERIFIED` where unsupported. |
| M2 preprocessing/data-loader implementation | `COMPLETED` (software); real-data use `BLOCKED` | `ai-service/ml/data/` and `ml/preprocessing/` implement schema validation, checksums, split loaders, deterministic evaluation preprocessing, and train-transform separation. Synthetic tests pass; patient grouping and human review are not inferred. |
| Objective 1 real-data baseline training and evaluation | `BLOCKED` | Runner/trainer/benchmark code exists, but real-data training is not established. Requires rights review, human adjudication, patient-independence assessment, and approved protocol/split. No performance claim. |
| Objective 2 controlled model optimization | `NOT_STARTED` | Requires an approved and evaluated Objective 1 baseline and a predeclared optimization plan. |
| Inference/application integration and deployment (later objectives) | `NOT_STARTED` | Define scope after Objective 2 decisions; keep separate from current dataset engineering. |

## 9. Dated progress log

| Date | Status | Milestone / evidence |
|---|---|---|
| 2026-11-02 | `COMPLETED` | Phase 0 documentation reconciliation updated requirements, architecture, experiment protocol, session checkpoint, backend README, and this tracker to distinguish implemented AI/application software from unverified runtime integration and unperformed real-data experiments. Scoped ignore rules were added for the existing local synthetic upload-test directory, backend upload staging, and generated-report directory. |
| 2026-10-30 | `COMPLETED` | Dataset audit and mirror-transform investigation completed; reports external to Git. |
| 2026-10-30 | `PROVISIONAL` | Group-aware 70/15/15 proposal generated; residual approximate overlap documented; split not frozen. |
| 2026-11-01 | `COMPLETED` | Residual review package regenerated under `$env:NEUROANVESHA_REVIEW_ROOT`; package checksums and contact sheets verified. The test record below preserves the 2026-10-31 result. |
| 2026-11-01 | `IN_PROGRESS` | Tracker established. Human visual review remains pending; decision log is empty. |
| 2026-11-02 | `COMPLETED` | GitHub-readiness documentation and ignore rules reviewed; machine-specific paths and stale acquisition-era checkpoint details removed. Dataset artifacts remain external. |
| 2026-11-02 | `COMPLETED` | M5.2A inspected the locally supplied ZIP without extraction, recorded its fingerprint and contents, and verified byte-for-byte correspondence with the staged extraction. Exact publisher/version, license and upstream rights remain unresolved; the archive last-access timestamp changed automatically during reads and was not reset. |
| 2026-11-02 | `COMPLETED` | M5.2B/C incorporated the owner's Kaggle acquisition confirmation and Version 2 screenshots. Exact listing URL, displayed owner/title, Version 2 size/count/splits/classes, and CC BY 4.0 display are recorded. Local member size/counts strongly match but do not cryptographically prove archive-to-release identity; uploader authority and upstream rights remain open. |
| 2026-11-02 | `PROVISIONAL` | M5.3 generated and independently checked a versioned external manifest against all 7,200 source files and the existing split proposal. M2 readiness validation passed with zero missing, corrupt, checksum-failing, duplicate-ID, or exact path/hash cross-split records. The proposal remains `PROVISIONAL_NOT_FROZEN`; 7,855 approximate cross-proposal-partition pairs and the 4,162-pair human queue remain unadjudicated; patient independence and rights remain unresolved. Manifest details are in `docs/dataset-card.md` and `docs/experiment-protocol.md`. |

## 10. Future decisions, blockers, tests, and evidence

Append a dated entry at the end of each milestone. Keep decisions separate from observations and link or name the evidence artifact. Never rewrite an earlier decision; add a superseding entry with the reason.

### Decision record

| Date | Decision / owner | Status | Evidence and rationale |
|---|---|---|---|
| 2026-11-02 | Phase 0 implementation-status reconciliation | `COMPLETED` | Current source confirms Spring REST/JDBC endpoints, Flyway V1, FastAPI status routes, M1-M6.1 AI software, and an unverified M6.2 Colab script. No real model training, inference-provider integration, or patient-data authorization is established. |
| 2026-11-01 | Human review and split approval | `PROVISIONAL` | At that point no human decisions were recorded; proposal remained `PROVISIONAL_NOT_FROZEN`. Subsequent read-only status on 2026-11-02 found one `visually_similar_distinct` decision and 4,161 pairs pending; the proposal remains provisional and unchanged. |
| 2026-11-02 | Unified Phase 1 readiness and Objective 1/2 demo preparation | `COMPLETED` (documentation/preparation only) | Read-only manifest metadata/hash and external review status checked. Four Phase 1 deliverables created; historical protocol and dataset-card review status reconciled. No real dataset training or Colab execution. |
| 2026-11-02 | GitHub-readiness corrections | `COMPLETED` | Portable paths and scoped artifact-ignore rules applied. No data, reports, database, or credentials were changed. |
| 2026-11-02 | M5.2A archive correspondence | `COMPLETED` | Archive and extracted directory match exactly by member path, size, and SHA-256. Treat source/version and license as unverified until an acquisition record or authoritative version-pinned provenance is available. Assessment: `docs/M5.2A-archive-provenance-assessment.md`. |
| 2026-11-02 | M5.2C Kaggle Version 2 evidence | `COMPLETED` | Owner attestation, supplied Version 2 screenshot, exact listing URL, CC BY 4.0 display, and matching local uncompressed size/split/class counts strongly support the association. The evidence does not cryptographically bind SHA-256 to Kaggle's release or clear upstream rights. Assessment: `docs/M5.2B-acquisition-provenance-investigation.md`. |
| 2026-11-02 | M5.3 manifest preparation | `PROVISIONAL` | Manifest schema 1 at `%USERPROFILE%\.neuroanvesha\datasets\nickparvar_kaggle_v2_candidate_manifest_v1.csv`, SHA-256 `c3eb5b723fd7a1ff459febbfc4320d9b6e5e5c937c50afebfced3287c0410720`. Assignment source: existing `split-proposal-final-20261030`, seed 20261030, 70/15/15, `PROVISIONAL_NOT_FROZEN`. All 7,200 paths/hashes validated; do not treat the manifest or test partition as final research approval. |

### Blockers and open questions

| Date | Blocker / question | Status | Owner / resolution evidence |
|---|---|---|---|
| 2026-11-01 | Patient-level independence cannot be established from available local metadata. | `BLOCKED` | No validated patient groups; disclose limitation unless reliable evidence is obtained. |
| 2026-11-01 | Rights for upstream components of the composite remain unresolved. | `BLOCKED` | Kaggle page license statement does not by itself resolve every upstream rights question. |
| 2026-11-02 | Exact source/version and license for the local 7,200-image ZIP are not established by its contents. | `SUPERSEDED` | Historical M5.2A blocker, clarified by M5.2C owner confirmation and version screenshot. The archive itself still has no embedded identifiers. |
| 2026-11-02 | Cryptographic link from the local archive hash to the screenshot-identified Kaggle Version 2 remains absent. | `IN_PROGRESS` | Owner confirmation and matching size/count/structure strongly support the association, but no Kaggle-side checksum or download receipt binds this SHA-256 to the release. |
| 2026-11-02 | Uploader authority and upstream component rights | `BLOCKED` | Kaggle screenshot displays CC BY 4.0, but does not establish that all underlying contributors authorized the uploader to license every included image. Obtain source/component rights evidence before claiming full clearance. |

### Test and verification record

| Date | Command / check | Result | Notes |
|---|---|---|---|
| 2026-11-02 | `ai-service/.venv/Scripts/python.exe -B -m unittest discover -s ai-service/tests -v` | `COMPLETED` — 42 passed, 0 failures | Synthetic-only AI-service suite; no external MRI dataset accessed. |
| 2026-11-03 | `ai-service/.venv/Scripts/python.exe -B -m unittest discover -s ai-service/tests -v` (Objective 1 sprint) | `COMPLETED` — 47 passed, 0 failed, 0 skipped | Added checks for validation gradient/mode isolation, undefined class scores/order, run metadata, synthetic comparison exclusion, parameter counts, and inference profiling. No real dataset accessed. |
| 2026-11-02 | `ai-service/.venv/Scripts/python.exe -B -m unittest discover -s tools/dataset_audit/tests -v` | `BLOCKED` — 25 tests run; 1 passed, 24 test methods errored (26 error reports including subtests) | `PermissionError: [WinError 5]` creating child fixtures under Python temporary directories on Windows; cleanup also received access denied. No permission changes or manual cleanup performed. |
| 2026-11-02 | Dedicated-temp retry: dataset-audit suite with `TEMP` and `TMP` pointed at a unique repository-local probe directory | `BLOCKED` — 25 tests run; 1 passed, 24 test methods errored (26 error reports including subtests) | A direct write/read/delete probe succeeded on the temp root, but Python-created child temporary directories denied fixture creation and cleanup with `WinError 5`. The unique test temp root and its test-created children could not be safely cleaned; they were left untouched. This indicates the issue persists beyond the prior default TEMP path and requires an environment-level fix; no ACL changes were attempted. |
| 2026-11-02 | Backend/frontend verification | `NOT_RUN` | Backend test methods were inspected but not run because the opt-in PostgreSQL integration test writes to a configured database; no frontend test script is defined. |
| 2026-10-31 | `python -m unittest discover -s tools\dataset_audit\tests -v` | `COMPLETED` — 16 tests passed | Existing ResourceWarnings in two synthetic split tests were non-failing. |
| 2026-11-01 | `python -m unittest discover -s tools\dataset_audit\tests -v` | `BLOCKED` — 16 tests discovered; 1 passed, 15 errored during setup (17 error reports including subtests) | Temp-directory creation succeeded, but access to child files was denied by the Windows sandbox. No fixture-dependent assertions completed. |
| 2026-10-31 | Review-package verification | `COMPLETED` | 4,162 unique pairs; 521 contact sheets; 2,159 unique source images decoded and hash-checked; all contact-sheet panels pixel-checked; package checksums verified. |

### Readiness decision

| Date | Preparation task | Status | Conditions |
|---|---|---|---|
| 2026-11-02 | Begin external dataset manifest preparation | `COMPLETED` | The manifest was generated outside Git and passed independent source/proposal comparison plus M2 technical readiness validation. Its artifact remains provisional; there is no split freeze, training approval, or data-use clearance. |

### Instructions for future Codex sessions

At the end of every milestone, update this tracker in the same workspace change: update the “Last updated” date, status tables, milestone evidence, progress log, decisions/blockers, and test record. Verify every number against the named source report, distinguish raw rows from unique pairs and approximate candidates from confirmed duplicates, retain `PROVISIONAL` until explicit approval, and run `git diff --check`. Do not silently rewrite prior decisions or claim patient independence, approved rights, model training, or evaluation without evidence.
