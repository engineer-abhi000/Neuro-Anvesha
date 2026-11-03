# NeuroAnvesha dataset audit

This is a read-only, CPU-only Python audit utility. It inventories image files, decodes image metadata, hashes file bytes and canonical RGB pixels, identifies exact and perceptual duplicate candidates, reports cross-split candidates and label conflicts, and emits a reproducible manifest plus a provisional group-aware split proposal. It does not alter source files or train models.

## Runtime

- Python 3.10 or newer
- Pillow 12.1.0 (`requirements.txt` is pinned)
- Standard library only otherwise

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

Perceptual screening uses 64-bit dHash over grayscale images. For each image it selects the minimum hash across its eight rotations/reflections, then uses a default Hamming radius of 5. These are candidates for visual review, not proof of identical content. The provisional 70/15/15 split groups connected components of exact byte matches, exact decoded-pixel matches, and all perceptual candidates; a fixed seed controls deterministic tie ordering. The assignment is explicitly not frozen or approved. Patient-level independence remains unverified without reliable patient groups.

## Tests

Run the standard-library test suite without installing test dependencies:

```powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
python -m unittest discover -s tools\dataset_audit\tests -v
```
