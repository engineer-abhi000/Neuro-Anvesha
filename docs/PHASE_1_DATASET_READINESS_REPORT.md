# Phase 1 Dataset Readiness Repor

**Assessment date:** 2026-11-02
**Scope:** Consolidated review of the existing dataset evidence, technical pipeline, review status, and conditions for Objective 1/2 experiments. No dataset image, manifest, split proposal, or review artifact was modified. No training was started.

## Readiness summary

| Area | Status | Evidence and limit |
|---|---|---|
| Local archive identity and extraction | **Partially verified** | The local archive SHA-256 is recorded as `882817250048C78EF7A759CF23E540D7B581F2327B16663C9D3DB12F5D2FFDB4`; the external extracted tree matched all 7,200 archive members by relative path, size, and SHA-256. The ZIP contains no source/version/license metadata. |
| Kaggle association | **Strongly supported, not cryptographically established** | Owner confirms download from Kaggle and supplied the Nickparvar listing URL and screenshots identifying Version 2, 7,200 files, the four folders/classes, and 1,600 Testing files. Local structure/counts match. No acquisition receipt binds the archive hash to that exact version. |
| Rights and license | **Partially evidenced; use clearance blocked** | The supplied Kaggle screenshot displays CC BY 4.0. The official deed is [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Uploader authority over every underlying image and rights for upstream Figshare, SARTAJ, and Br35H components remain unresolved. |
| Manifest technical integrity | **Previously validated; current metadata check passed** | External manifest exists at `%USERPROFILE%\.neuroanvesha\datasets
ickparvar_kaggle_v2_candidate_manifest_v1.csv`, schema 1, version `nickparvar_kaggle_v2_candidate`; current SHA-256 matches the recorded `c3eb5b723fd7a1ff459febbfc4320d9b6e5e5c937c50afebfced3287c0410720`. Current read-only CSV check found 7,200 rows, four classes at 1,800 each, and 5,040/1,080/1,080 train/validation/test rows. The prior M5.3 readiness report records all image paths and hashes valid, no decode failures, duplicate IDs, or exact path/hash cross-split leakage. Those image-level checks were not rerun in this assessment. |
| Split and test-set governance | **Provisional; requires human decision** | Assignment reuses the existing seed-20261030 group-aware 70/15/15 proposal. It remains `PROVISIONAL_NOT_FROZEN`; do not describe it as final or approved. The held-out test split is not available for model selection in the current runner. |
| Duplicate review | **Incomplete; requires human review** | The external queue has 4,162 unique pairs. Current read-only status reports 1 `visually_similar_distinct` decision and 4,161 pending. dHash pairs are approximate candidates, not confirmed duplicates. The split retains the existing queue; no candidates were automatically removed or reclassified. |
| Patient independence | **Unverified; evaluation limitation** | No patient identifiers/grouping are established for this local derivative. A random/image-level split cannot support a patient-independent generalization claim. Repeated images or slices from the same patient could cross partitions. |
| Dataset-audit test environment | **Blocked by Windows sandbox behavior** | A dedicated temp root passed a direct file write/read/delete probe. Python `TemporaryDirectory` children nevertheless denied fixture creation and cleanup with `PermissionError: [WinError 5]`. The suite ran 25 tests: 1 passed, 24 test methods errored (26 error reports including subtests). No ACL change was made. |

## Dataset identity and upstream-source evidence

The owner-provided evidence identifies the Kaggle listing as Masoud Nickparvar's *Brain Tumor MRI Dataset*, URL: [kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset). Supplied screenshots reportedly show Version 2 (167.85 MB), 7,200 files, `Training`/`Testing`, and the four source labels `glioma`, `meningioma`, `notumor`, `pituitary`. The archive member total and local source counts match those displayed values. This evidence strongly supports an association, but does not prove exact archive-to-release identity.

The project literature review also identifies Figshare (Cheng et al., version 8), the SARTAJ Bhuvaji Kaggle collection, and Br35H as upstream candidates/components mentioned in literature about related composite datasets. The local archive does not identify which files came from which upstream source, and matching folder counts cannot establish component provenance. Details and links are retained in [dataset-card.md](dataset-card.md) and [M5.2B acquisition investigation](M5.2B-acquisition-provenance-investigation.md). No provenance claim is upgraded solely from count matching.

## Inventory and manifes

The audited source inventory is 7,200 files: 5,600 in Kaggle `Training` and 1,600 in `Testing`, with 1,400/400 per class. The payload signatures comprise 7,196 JPEGs and four PNGs with `.jpg` suffixes; originals and paths are preserved. The four canonical labels are `glioma`, `meningioma`, `pituitary_tumor`, and `no_tumor`.

The manifest distribution is:

| Split | Glioma | Meningioma | No tumor | Pituitary tumor | Total |
|---|---:|---:|---:|---:|---:|
| Train | 1,260 | 1,260 | 1,260 | 1,260 | 5,040 |
| Validation | 270 | 270 | 270 | 270 | 1,080 |
| Test | 270 | 270 | 270 | 270 | 1,080 |
| **Total** | **1,800** | **1,800** | **1,800** | **1,800** | **7,200** |

This is the existing seed-20261030 proposal, not a newly generated or frozen split. The original `Training`/`Testing` source partition is preserved separately in the manifest. See the [dataset card](dataset-card.md) for audit findings and the [experiment protocol](experiment-protocol.md) for the experimental data boundary.

## Duplicate and leakage evidence

Existing reports record 153 raw SHA-256 duplicate groups (187 extra copies), none crossing the original Kaggle partitions; 277 exact decoded-pixel groups, 111 crossing original partitions; and 19,351 dHash candidate pairs, 7,464 crossing original partitions. The final proposal records 7,855 residual approximate cross-proposal-partition pairs. These approximate pairs are not confirmed duplicates. Four exact transformed flip pairs were identified separately. Human visual review remains required; neither approximate matches nor connected components are grounds for automatic deletion.

The current external human-review status is 1 of 4,162 pairs reviewed and 4,161 pending. The single decision is `visually_similar_distinct`; no confirmed duplicate/transformed-copy conclusion is recorded. The complete current status was read using the review tool's read-only status command on 2026-11-02.

## Experiment readiness decision

**Real-data training and research evaluation are not approved by this readiness report.** Before such use, the project owner/research team must resolve or formally document rights and source limitations, complete the intended duplicate adjudication or explicitly decide how unresolved queue items affect inclusion, assess patient grouping, and approve the split and protocol. The provisional test split must remain isolated from tuning and model selection. If patient grouping cannot be established, results must be explicitly limited to image-level evaluation and must not be described as patient-independent.

The current software can perform technical manifest checks and train/validation experiments, but it cannot make these governance decisions. Synthetic software tests are not research results. No performance metrics are available.

## Verification performed for this repor

- Read-only manifest metadata verification: 7,200 rows; schema 1; recorded SHA-256 matched; class and split counts matched the historical M5.3 report.
- Read-only external review status: 1 decision, 4,161 pending, no data edits.
- Dataset-audit test retry in a unique repository-local temp root: direct root write/read/delete probe passed; Python fixture subdirectories still failed with WinError 5; test-created inaccessible children were left untouched.
- No full AI-service suite was rerun during this report because temporary-directory ACL behavior makes further fixture creation unsafe; the tracker records the existing 2026-11-02 result of 42 synthetic tests passing.
- No dataset images were opened or rewritten for this assessment; no manifest, split, checkpoint, or model training was run.


