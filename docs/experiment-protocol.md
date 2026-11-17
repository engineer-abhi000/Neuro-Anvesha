# Experiment protocol

## Purpose

Define a repeatable record for model evaluation and comparison. The repository now contains Spring Boot experiment persistence, Python dataset-audit tools, and an AI service with a manifest-backed loader, three classifier architectures, a train/validation engine, and experiment/benchmark utilities. These are software implementations; the project has not trained on the real MRI dataset or produced research performance results. Dataset status and unresolved readiness decisions are recorded in [dataset-card.md](dataset-card.md) and [PROJECT_PROGRESS_TRACKER.md](PROJECT_PROGRESS_TRACKER.md).

## Objective 1 evaluation direction

The research lead's direction is **image-level, duplicate-group-aware evaluation**. This establishes the intended evaluation unit and limitation; it does not approve a specific split, inclusion/exclusion list, or real-data run. The Kaggle source folders, current 70/15/15 manifest, and November 3 proposal remain unapproved for baseline use until the selected strategy and resulting manifest are reviewed.

Use this limitation statement in reports and publications:

> Evaluation is conducted at the image level using duplicate-group-aware partitioning. Patient-level independence could not be verified because complete validated patient identifiers were unavailable. Consequently, results must not be interpreted as evidence of patient-independent generalization.

### Duplicate-group partition policy

1. Preserve every original file, source path, source partition, source label, canonical label, raw SHA-256, and decode/integrity record. Exclusions, if approved, affect the experiment manifest only; they do not delete or rewrite source data.
2. Treat identical raw SHA-256 and identical canonical decoded-pixel hashes as confirmed image duplicates. Treat exact pixel matches under the documented rotation/reflection audit as confirmed transformed copies. Every member of a confirmed group must stay in exactly one of train, validation, or test.
3. Add a near-duplicate relationship only after documented human review confirms the same image or a transformed/re-encoded copy. Preserve reviewer, timestamp, pair IDs, decision, and reason. `visually_similar_distinct` resolves only that pair; uncertain pairs remain unresolved.
4. Do not promote dHash, SSIM, NCC, embedding, or connected-component similarity to confirmed identity on a numeric threshold alone. Approximate candidates remain separate from confirmed groups.
5. Resolve residual candidates conservatively before final evaluation: prioritize cross-label candidates and any candidates spanning the proposed test boundary. For a candidate still unresolved at the approval cutoff, use a predeclared disposition—co-locate its endpoints in one partition where feasible or hold implicated endpoints out of test pending review. Record all such holds and their class/source impact. Do not invent labels or silently drop records.
6. If grouping constraints make target ratios or exact class balance infeasible, retain group integrity, report actual counts and per-class/source imbalance, and obtain approval. Never split a confirmed group to improve balance.
7. Use patient/source identities as grouping keys only when mapping and provenance have been validated for the exact image bytes. Unmapped images remain `unknown`; no patient IDs are inferred from filenames or visual similarity.

### Split strategy comparison for research-lead decision

| Strategy | Advantages | Disadvantages and research implications |
|---|---|---|
| **A. Preserve Kaggle Testing where technically defensible** | Retains a recognizable source-folder holdout and supports a qualified reproduction-style comparison. Original `source_partition` remains directly interpretable. | The supplied folders have 111 local exact decoded-pixel groups crossing Training/Testing and 7,464 dHash candidates crossing them. External 2026 work reports substantial copy and patient overlap. To keep confirmed groups within test, exact/confirmed Training-side members that match Testing must be removed from train/validation or otherwise dispositioned. The Training set shrinks and class/source balance can change. Residual approximate or patient overlap can remain. This tests the Kaggle folder split after a declared cleanup; it is not patient-independent and may no longer be a literal evaluation of the untouched folders. |
| **B. Create a new duplicate-group-aware image-level split from all approved images** | Allows grouping across both source folders before assignment, supports class/source balancing subject to group constraints, and avoids treating the Kaggle folder boundary as a clean holdout. The original partition can remain provenance metadata or a stratification/reporting field. | Departs from the published Kaggle split, reduces direct comparability, and may produce imperfect class/source balance. Group integrity only covers confirmed duplicate/transformed relations and validated source links. Unresolved approximate candidates remain a risk unless reviewed or conservatively held. It still does not establish patient independence. |

**Recommendation for approval:** prefer **Strategy B** for the primary controlled baseline because the original Kaggle boundary has local exact-content crossings and an external published leakage warning. Use confirmed exact/transformed groups plus human-confirmed near-duplicate groups, preserve `source_partition`, stratify by class and source where feasible, and handle unresolved candidates by the policy above. This is a recommendation, not an automatic selection. Strategy B is not ready to implement as a final assignment until the lead approves the 25 pending cross-label endpoints, residual-candidate cutoff/disposition, and class/source balance tradeoffs. The existing November 3 proposal may inform review but is not itself approved.

## Dataset limitations statement

The project must report that patient-level independence is unverified. The local derivative has no validated patient IDs for all images. Published external Figshare-based mapping is a partial-recovery lead, not a locally verified patient map. Missing patient IDs do not by themselves stop the approved image-level evaluation; they prohibit patient-independent claims. Keep this exact statement with each Objective 1 results table, report, and presentation:

> Evaluation is conducted at the image level using duplicate-group-aware partitioning. Patient-level independence could not be verified because complete validated patient identifiers were unavailable. Consequently, results must not be interpreted as evidence of patient-independent generalization.

## Dataset status and unresolved items

- The owner confirms Kaggle acquisition and supplies evidence identifying Masoud Nickparvar's *Brain Tumor MRI Dataset*, Version 2. The local extracted tree is byte-for-byte matched to archive SHA-256 `882817250048C78EF7A759CF23E540D7B581F2327B16663C9D3DB12F5D2FFDB4`. Source/version association is strongly supported by the owner evidence and matching counts/structure, but not cryptographically bound to that Kaggle release. The displayed license is CC BY 4.0; uploader authority and upstream component rights remain unresolved.
- The local inventory contains 7,200 images: 5,600 Training and 1,600 Testing, with 1,400/400 per each of four source labels. There are 7,196 JPEG payloads and four PNG payloads carrying `.jpg` extensions, mixed modes/dimensions, and 153 raw SHA-256 duplicate groups. No raw-SHA duplicate group crosses the supplied split. The completed audit found 277 exact decoded-pixel duplicate groups (111 cross-split) and 19,351 dHash candidate pairs (7,464 cross-split). Approximate pairs are candidates, not confirmed duplicates.
- M5.3 prepared an external CSV manifest at `%USERPROFILE%\.neuroanvesha\datasets\nickparvar_kaggle_v2_candidate_manifest_v1.csv` (schema 1; SHA-256 `c3eb5b723fd7a1ff459febbfc4320d9b6e5e5c937c50afebfced3287c0410720`). Dataset ID `nickparvar_kaggle_v2_candidate` and split assignments are provisional. It reuses the existing seed-20261030 70/15/15 proposal, which keeps confirmed duplicate groups together but does not treat approximate matches as confirmed: train 5,040 (1,260/class), validation 1,080 (270/class), test 1,080 (270/class). The original Kaggle partition is retained as `source_partition` metadata. The assignment is not frozen or approved for final evaluation.
- The human-review package has 4,162 unique candidate pairs. The effective human record is one `visually_similar_distinct` decision; the remaining queue is unresolved. November 3 residual-pair triage classified 0 candidate pairs as exact high-confidence duplicates, 1 pair as previously reviewed distinct, and 7,854 as needing review. A prioritized screen saw 19 near-identical-looking cross-label edges and 214 merely similar-looking edges at thumbnail scale; no pair in that screen was adjudicated. These findings do not mean all candidates are duplicates.
- The existing M5.3 manifest remains provisional. The November 3 alternative proposal assigns 7,175 images and leaves 25 endpoints pending review; it reports 7,791 residual approximate cross-proposal crossings. Neither assignment is approved. The local archive has no complete validated patient grouping. Patient independence is explicitly unverified and may remain a documented limitation under an approved image-level study.
- Synthetic-only training and benchmark tests have executed, but no real MRI training, real-data model comparison, model-inference endpoint/provider integration, or performance result is claimed. Real-data use remains gated on written data-use approval, an approved duplicate/exclusion policy, a selected and approved split strategy, and a new or designated M2-compatible manifest with successful readiness checks. Missing patient IDs alone are not an unconditional blocker if the lead approves the explicit image-level limitation.

## Prior candidate research

- The required canonical labels are `glioma`, `meningioma`, `pituitary_tumor`, and `no_tumor`.
- The prior comparison of literature-reported collections and a Figshare-plus-normal-source design remains background research. The selected working input is the locally staged Nickparvar v2 folder; this does not resolve upstream rights questions or approve training.
- The 7,023-image report describes a multi-source Kaggle collection. Its precise archive version is unresolved; a later version of the same Kaggle DOI has different counts and a published split-leakage warning.
- The 4,517-image report cites a Kaggle dataset whose current linked v2 lists 3,264 files. The paper-to-archive count/provenance discrepancy is unresolved.
- Figshare source records include patient IDs and fold metadata, but whether those can be mapped to all derivative images in either cited experiment is unresolved. Image-level source IDs, cross-candidate overlap, rights for exact versions, and leakage-safe split availability remain unresolved. Do not merge the candidates or assume independence.
- The dataset card contains the decision matrix; [author-inquiry-khan-2025.md](author-inquiry-khan-2025.md) is a draft only and has not been sent; [dataset-audit-plan.md](dataset-audit-plan.md) defines the pre-training audit. Complete those steps and obtain the project owner's dataset/version and rights decision before closing Phase 1.
- The version-specific [Nickparvar v2 acquisition and audit runbook](nickparvar-v2-acquisition-plan.md) now documents the externally staged folder and audit record. Acquisition commands are historical and are not needed for the current local audit.
- No real-dataset training, model comparison, or performance result is claimed by this readiness investigation. Software tests use synthetic fixtures only.

Before a real-data experiment is approved, review the provisional manifest and complete the applicable audit procedure in `dataset-card.md`; retain archive/version evidence, obtain data-use approval, reconcile counts, approve the duplicate/exclusion policy, select and approve one of the split strategies above, and validate the resulting M2-compatible manifest. Patient-group recovery should be investigated where authorized and feasible, but is not an unconditional prerequisite if the lead accepts the image-level limitation. The current manifest is not final and its test partition must not be used for model selection. The existing runner creates training and validation loaders only; its trainer selects checkpoints using validation and does not calculate test metrics. Manifest validation checks file existence, checksum, and decodability across all manifest rows before split-specific datasets are returned. Thus test files may be read for integrity checks, but are not passed as model batches to training or validation. Keep the approved test partition isolated from gradient updates, validation, early stopping, checkpoint selection, hyperparameter tuning, and architecture selection.

## Implemented baseline contract and measurement gaps

The current example configuration defines canonical label order `glioma`, `meningioma`, `pituitary_tumor`, `no_tumor`; 224×224 RGB inputs; normalization mean/std `[0.5, 0.5, 0.5]`; seed 42; batch size 16; 10 epochs; learning rate 0.001; Adam; StepLR (step size 3, gamma 0.1); and early stopping on validation macro F1 with patience 5. These are provisional software defaults, not approved or optimized research settings. The model example selects ResNet18 with random initialization. Pretrained initialization is false and the current experiment runner refuses pretrained weights.

The trainer reports cross-entropy train/validation loss, validation accuracy, per-class and macro precision/recall/F1, confusion matrix, and learning rate. Macro metrics are unweighted across all four configured classes; undefined class precision/recall values are zero. Validation macro F1 is the example checkpoint-selection metric. The train/validation benchmark utility compares compatible validation histories. A separate dataset-free profiler measures synthetic-input inference latency and throughput, parameter count, serialized state-dict size, device/platform, and CUDA peak allocated memory when applicable. It does not estimate CPU peak memory or energy. Its measurements depend on hardware, runtime, warm-up, batch size, and input dimensions; predeclare conditions and do not compare unlike devices as equivalent.

Training augmentation is separate from deterministic evaluation preprocessing. The only implemented augmentation is optional horizontal reflection, disabled in the example configuration because it reverses laterality. No other augmentation policy is established. Patient grouping is unavailable; the split is provisional and not patient-disjoint by evidence. These configuration and software facts describe implementation behavior, not research findings.

## Before a run

1. Assign an experiment ID and descriptive name.
2. Record the immutable dataset/version reference, inclusion criteria, preprocessing pipeline, and train/validation/test split strategy. Keep every confirmed duplicate group and human-confirmed near-duplicate group intact across partitions. State that patient-level independence is unverified unless complete validated patient groups are established.
3. Record model name/version, code or artifact revision, hyperparameters, random seeds, and execution environment.
4. Define the primary metric and any secondary metrics before evaluating. Document class labels, averaging method, thresholds, and handling of missing or excluded samples.
5. Confirm that access to the data and artifacts is authorized and that exported records do not expose direct identifiers.

## Run and record

- Record start/end timestamps, status, operator or service identity as permitted, and any warnings or failures.
- Preserve the exact configuration and dataset reference used; do not overwrite an earlier run when parameters change.
- Store aggregate metrics with their definitions and evaluation split. Include per-class results where useful and permitted.
- Record the model artifact/version identifier and link the experiment to classification runs only through stable IDs.
- Mark incomplete or failed runs explicitly; do not compare them as completed evaluations.

## Compare results

- Compare runs only when the dataset version, split, label mapping, and metric definitions are compatible, or clearly explain differences.
- Report uncertainty and sample counts where available. Avoid ranking models using metrics from different evaluation populations without qualification.
- Treat dashboard and model-performance numbers as summaries of backend-persisted experiment/evaluation records, not values recomputed by the browser.

## Reproducibility checklist

An experiment is reviewable when it has a stable ID, dataset reference and split, preprocessing description, model/version, configuration and seed, environment or code revision, metric definitions, results, and run status/timestamps. Store artifacts in the authorized backend or artifact store; the frontend should display references and summaries only.
