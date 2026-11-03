# Nickparvar Brain Tumor MRI Dataset v2: acquisition and audit readiness

**Status (2026-10-30):** Nickparvar Brain Tumor MRI Dataset Version 2 has been staged externally and is supplied through `$env:NEUROANVESHA_DATA_ROOT`. Dataset audit engineering is approved. The audit tool reads that folder without changing it and writes generated reports outside the repository. The acquisition commands below are historical reference only; do not use them to replace or overwrite the staged folder. This does not approve model training or resolve upstream rights questions.

## Repository and local readiness findings

- The project contains a Spring Boot backend, React/Vite frontend, documentation, and wireframe. The repository uses a separate CPU-compatible Python dataset audit tool under `tools/dataset_audit/`; no AI inference service or model checkpoint is part of this phase.
- The dataset is external to the repository and is intentionally not copied into Git.
- Historical acquisition prerequisites and commands below do not describe the current audit workflow. No credentials are required by the read-only audit tools.
- M5.2A located and fingerprinted the locally supplied ZIP and verified it byte-for-byte against the staged extraction. The observed local archive is 164,670,110 bytes with SHA-256 `882817250048C78EF7A759CF23E540D7B581F2327B16663C9D3DB12F5D2FFDB4`. This does not authenticate it as the official Kaggle v2 archive; the ZIP has no source/version metadata. See [M5.2A archive provenance assessment](M5.2A-archive-provenance-assessment.md).

## Dataset facts and evidence status

Official source: [Kaggle Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset/versions/2), version 2. The Kaggle page lists 7,200 JPEG images, four classes, and CC BY 4.0. It describes a balanced `Training`/`Testing` layout:

```text
Training/
  glioma/       1,400
  meningioma/   1,400
  pituitary/    1,400
  notumor/      1,400
Testing/
  glioma/         400
  meningioma/     400
  pituitary/      400
  notumor/        400
```

Canonical label mapping for this project: `glioma` -> `glioma`; `meningioma` -> `meningioma`; `pituitary` -> `pituitary_tumor`; `notumor` -> `no_tumor`. Preserve the original folder label in the audit manifest. Counts and paths above are source-page assertions; they are not a local archive audit.

Kaggle v2 describes duplicate removal and train/test overlap elimination. A September 2026 independent audit of a Kaggle v2 archive reports substantial exact/near-copy and patient overlap across those partitions. Treat this as conflicting evidence requiring local verification; do not claim the supplied split is leakage-safe. The dataset page does not supply patient IDs. A later audit reports recovering source/patient groupings through image matching to upstream sources, but those mappings are not guaranteed to be part of the downloaded archive. The composite provenance and upstream image rights remain a risk even though the Kaggle page lists CC BY 4.0. Review the dataset license, Kaggle terms, and source-specific rights before research use or redistribution.

Evidence links:

- [Official Kaggle dataset and v2 metadata](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)
- [Kaggle DOI 10.34740/KAGGLE/DSV/2645886](https://doi.org/10.34740/KAGGLE/DSV/2645886) — in this review the DOI landing page resolves to the v1 listing; it does not identify the local 7,200-image ZIP as v2. The exact archive source/version still requires a version-pinned download record.
- [Independent v2 audit (2026)](https://www.mdpi.com/2075-4418/16/21/3485)
- [Official Kaggle CLI versioned-download syntax](https://github.com/Kaggle/kaggle-cli/blob/main/docs/datasets.md)

## Historical acquisition procedure (not for the current staged data)

These PowerShell commands are a proposed runbook, not executed commands. They keep the archive and extracted data separate and use a new version-pinned directory. First verify that the target paths do not exist and that the owner has approved the license/terms. Do not use `--unzip`, which removes the downloaded ZIP according to Kaggle CLI documentation.

```powershell
$DatasetRoot = Join-Path $env:NEUROANVESHA_DATA_PARENT 'nickparvar-v2'
$ArchiveDir = Join-Path $DatasetRoot 'archive'
$ExtractDir = Join-Path $DatasetRoot 'extracted'
$AuditDir = Join-Path $DatasetRoot 'audit'

if (Test-Path -LiteralPath $DatasetRoot) { throw "Target already exists; choose a new empty versioned path." }
New-Item -ItemType Directory -Path $ArchiveDir -Force:$false | Out-Null
kaggle datasets download masoudnickparvar/brain-tumor-mri-dataset/2 --path $ArchiveDir
Get-ChildItem -LiteralPath $ArchiveDir -File
Get-FileHash -LiteralPath (Join-Path $ArchiveDir 'brain-tumor-mri-dataset.zip') -Algorithm SHA256
New-Item -ItemType Directory -Path $ExtractDir -Force:$false | Out-Null
Expand-Archive -LiteralPath (Join-Path $ArchiveDir 'brain-tumor-mri-dataset.zip') -DestinationPath $ExtractDir
```

If the CLI chooses another archive filename, inspect the directory listing and use that observed path; do not guess or overwrite. Record command output (excluding all credential material), CLI version, Kaggle page/version capture date, archive file name, archive size, and SHA-256 in the audit metadata. Keep the downloaded ZIP immutable. If authentication fails, stop and have the user configure Kaggle credentials locally using Kaggle's official secure setup; never request, display, or store credentials in the repository.

## Current audit implementation

The CPU-compatible audit and review tools are implemented under `tools/dataset_audit/`, with their pinned Pillow dependency and tests. See [the tool README](../tools/dataset_audit/README.md) for the current command and output behavior. The audit records raw-file SHA-256 and decoded-pixel hashes, exact groups, approximate dHash candidates, and a provisional split. Approximate candidates require human review; patient independence remains unverified. Generated manifests and review artifacts must remain outside the repository.

The following command was a historical proposal for the earlier in-repository acquisition design. It is superseded and is not a current runnable command:

```powershell
py -3 tools/dataset_audit/audit_images.py --root <EXTRACTED_DATASET_DIR> --output-dir <EXTERNAL_AUDIT_DIR>
```

Expected outputs:

- `manifest.csv`: one row per image with stable opaque sample ID; relative path; original/canonical label; partition; file bytes/hash; decode status; width/height/channels/mode/format; decoded pixel hash; perceptual hash; duplicate group; audit flags.
- `counts.json`: observed counts by original class, canonical class, and partition; expected vs observed; missing/unexpected labels and count deltas.
- `exact-duplicate-groups.csv` and `near-duplicate-pairs.csv`: member IDs, hash/method, distance/similarity, split/label crossing, review disposition.
- `audit-summary.json` and `audit-summary.md`: archive identity/checksum, tool/config versions, unreadable files, totals, duplicate and cross-split counts, limitations and gate status.
- `split-check.json`: whether exact/near duplicate groups cross supplied splits. A clear duplicate check is not proof of patient independence.

Manifest and output directories may expose filenames that contain identifiers. Keep the full manifest restricted; use opaque sample IDs and redact paths in general reports. Do not put patient identifiers or Kaggle credentials in committed files or logs.

## Split strategy

First preserve and audit the supplied v2 partitions exactly as obtained. The published 5,600/1,600 training/testing folders are not automatically accepted as scientific splits. Exact and near-duplicate groups must not cross the final evaluation boundary. Where reliable patient IDs can be mapped from documented upstream data, assign all slices from a patient to a single partition and verify zero patient-group crossings. If identities cannot be validated, describe a duplicate-group-separated split as such only; explicitly mark patient independence **unverified**. Keep a separate final test partition untouched during model selection. Any source-held-out evaluation should be defined separately and cannot be inferred from these folders.

## Local archive fingerprint (M5.2A)

The observed local ZIP is 164,670,110 bytes (157.04 MiB); its 7,200 members total 167,848,957 uncompressed bytes (160.07 MiB). The archive and extracted tree match by member path, size, and per-file SHA-256 (zero missing, additional, size-mismatch, or hash-mismatch files). The ZIP contains only image files and no README, source URL, version, DOI, citation, or license metadata. This fingerprint establishes which local bytes were inspected, but not that the file came from Kaggle or represents its v2 release. See the linked M5.2A assessment for timestamps, counts, and the read-side last-access update.

The earlier runbook's **at least 2 GiB** figure remains a historical planning allowance for an archive, extracted copy, temporary files, manifests/contact sheets, and safety margin; it was not a measurement of this archive or a current capacity check. An independent mirror's approximately 168 MB figure remains a separate external estimate, not the observed compressed ZIP size.

## Approval gates and unresolved risks

Before acquisition: user approval to acquire this candidate, confirmation that CC BY 4.0 and upstream terms permit the project's intended use, and confirmation that the selected destination is new and has adequate space.

Before training: successful archive checksum/inventory; all 7,200 images accounted for or every difference explained; correct four canonical classes; all unreadable/ambiguous files resolved; exact/near duplicates and cross-split overlap reviewed; upstream source overlap assessed where reference data/metadata are available; split assignment frozen and checked; explicit patient-ID coverage/limitations recorded; citation and license attribution retained; project owner approval of provenance, inclusion/exclusion rules, and split protocol.

The current evidence does not establish patient-independent evaluation. The conflict between Kaggle's v2 split claim and the published audit is an unresolved material risk, not a result from a local audit. Dataset acquisition remains pending approval.
