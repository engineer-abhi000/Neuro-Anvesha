# Nickparvar Brain Tumor MRI Dataset v2: acquisition and audit readiness

**Status (2026-10-29):** plan only. No dataset has been downloaded, acquired, or approved for scientific experiments. Do not execute the acquisition commands below until the project owner explicitly approves acquisition and the intended use rights have been reviewed.

## Repository and local readiness findings

- The project contains a Spring Boot backend, React/Vite frontend, documentation, and wireframe. The repository file inventory contains no Python/PyTorch/FastAPI service, notebook, Python dependency manifest, AI audit script, model checkpoint, or local MRI collection.
- No `data/`, `dataset/`, or `datasets/` directory is present in the workspace.
- Drive E: had **60.48 GiB available of 97.66 GiB** when checked on 2026-10-28; recheck before acquisition.
- Kaggle CLI is not installed; Python package `kaggle` is not installed. Kaggle-related environment variables checked (`KAGGLE_API_TOKEN`, `KAGGLE_USERNAME`, `KAGGLE_KEY`) were absent, and `%USERPROFILE%\.kaggle\kaggle.json` was not present. No credential values were read or printed. Kaggle authentication therefore could not be verified and is not currently ready.
- The exact Kaggle v2 archive byte size/checksum is not available from the accessible official page. A secondary mirror reports about 168 MB for its copy; this is an estimate only, not an authoritative Kaggle archive size.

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
- [Kaggle DOI 10.34740/KAGGLE/DSV/2645886](https://doi.org/10.34740/KAGGLE/DSV/2645886) — DOI is version-independent; always record the explicit version number and archive checksum.
- [Independent v2 audit (2026)](https://www.mdpi.com/2075-4418/16/21/3485)
- [Official Kaggle CLI versioned-download syntax](https://github.com/Kaggle/kaggle-cli/blob/main/docs/datasets.md)

## Acquisition procedure (after explicit approval only)

These PowerShell commands are a proposed runbook, not executed commands. They keep the archive and extracted data separate and use a new version-pinned directory. First verify that the target paths do not exist and that the owner has approved the license/terms. Do not use `--unzip`, which removes the downloaded ZIP according to Kaggle CLI documentation.

```powershell
$DatasetRoot = 'E:\NeuroAnvesha\data\raw\nickparvar-v2'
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

## Audit script design and proposed command

No script exists yet. After approval, implement a standalone script at `tools/dataset_audit/audit_images.py`, with pinned runtime/dependencies recorded in a dedicated `requirements-audit.txt` or lock file. Do not add those files or install dependencies until implementation is approved. The script should:

1. Traverse the extracted tree in sorted relative-path order, accept only configured image extensions, and flag unexpected paths/files.
2. Count images by the exact top-level partition and original class directory; compare to expected counts above without automatically fixing discrepancies.
3. Decode each image with pinned Pillow or equivalent. Record unreadable/corrupt files and dimensions, pixel mode, format, and file size.
4. Compute raw-file SHA-256 and a decoded-pixel SHA-256 with declared EXIF orientation, color/channel order, dtype, shape and byte serialization.
5. Generate perceptual hashes using a pinned algorithm/config. Flag potential near-duplicates for review; do not auto-delete. Record pairs/groups and whether they cross `Training`/`Testing`, labels, or source paths. Optionally compare versions of the image under documented flips/rotations to expose transformed copies.
6. Compare outputs to an independently supplied, rights-cleared upstream reference manifest/data, if one is lawfully available, to assess source overlap and possible patient grouping. Do not infer a patient ID from filename or appearance alone.
7. Emit machine-readable outputs described below and a human-readable summary. Return non-zero for unreadable files, unknown labels, unexpected counts, or split-crossing duplicate groups unless explicitly run in report-only mode; never silently convert a failed audit to pass.

Proposed future command (will not work until the script is implemented):

```powershell
py -3 tools/dataset_audit/audit_images.py `
  --root 'E:\NeuroAnvesha\data\raw\nickparvar-v2\extracted' `
  --dataset-id 'nickparvar-brain-tumor-mri-v2' `
  --expected-splits Training Testing `
  --expected-labels glioma meningioma pituitary notumor `
  --output-dir 'E:\NeuroAnvesha\data\raw\nickparvar-v2\audit' `
  --config 'tools/dataset_audit/nickparvar-v2-audit.yaml'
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

## Storage estimate

An independent mirror reports approximately 168 MB for the extracted 7,200-image collection; the official v2 ZIP size is unresolved. Reserve **at least 2 GiB** for one archive, one extracted copy, temporary extraction/audit files, manifests/contact sheets, and safety margin. This is a planning allowance, not a verified archive size. Current E: free space was 60.48 GiB, so capacity appears sufficient under this allowance, subject to rechecking immediately before acquisition and considering any other filesystems used for temp storage.

## Approval gates and unresolved risks

Before acquisition: user approval to acquire this candidate, confirmation that CC BY 4.0 and upstream terms permit the project's intended use, and confirmation that the selected destination is new and has adequate space.

Before training: successful archive checksum/inventory; all 7,200 images accounted for or every difference explained; correct four canonical classes; all unreadable/ambiguous files resolved; exact/near duplicates and cross-split overlap reviewed; upstream source overlap assessed where reference data/metadata are available; split assignment frozen and checked; explicit patient-ID coverage/limitations recorded; citation and license attribution retained; project owner approval of provenance, inclusion/exclusion rules, and split protocol.

The current evidence does not establish patient-independent evaluation. The conflict between Kaggle's v2 split claim and the published audit is an unresolved material risk, not a result from a local audit. Dataset acquisition remains pending approval.
