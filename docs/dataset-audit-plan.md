# Dataset audit implementation plan

**Status (2026-10-30):** dataset audit engineering is authorized for the staged Nickparvar Version 2 directory supplied through `$env:NEUROANVESHA_DATA_ROOT`. Run the audit read-only and write reports to a new directory outside the repository. The source archive file/checksum is unavailable; record a deterministic image-file tree SHA-256. Do not train, freeze the proposed split, or claim patient-level independence. A final split requires owner review of the audit outputs.

## 1. Inputs and immutable capture

For each archive, create a read-only source directory and a separate generated audit directory. Never edit, rename, normalize in place, or delete files in the source archive. For this staged folder, capture:

- Candidate option (A, B, or C), dataset title, source URL/DOI, source and release version, access date, stated archive size and reported counts.
- License/terms URL and saved text or a dated rights review, attribution requirements, and the project authorization for intended use.
- Original archive filename, byte length, SHA-256, acquisition method, and extraction tool/version. For option C, record each component archive separately.
- Exact software/runtime versions, audit script revision, command line, configuration, OS, timestamp, and random seed used for proposed splits.

Record unresolved archive identity, provenance, and rights as blockers. The approved technical inventory/audit may document those limitations; stop before research use, redistribution, or training until the relevant rights and provenance decisions are resolved.

## 2. Manifest schema

Produce UTF-8 `manifest.csv` with one row per source image. Keep the source facts and derived audit fields separate. Use empty/`unknown` values for absent metadata; never synthesize patient or source IDs from filenames.

| Field | Required meaning |
|---|---|
| `sample_id` | Stable opaque ID derived from candidate ID plus normalized relative path; not a person identifier. |
| `candidate_id`, `dataset_title`, `dataset_doi`, `dataset_version`, `archive_sha256` | Exact collection/release identity and archive checksum. |
| `relative_path`, `original_filename`, `file_extension` | Original relative location and filename in a restricted audit manifest; paths/names can contain identifiers. Publish only opaque `sample_id` values in general reports. |
| `source_dataset`, `source_version`, `source_record`, `source_sample_id` | Upstream identity only when documented or validated by matching; otherwise `unknown`. |
| `original_label`, `canonical_label`, `label_mapping_rule` | Original folder/metadata label and mapping to `glioma`, `meningioma`, `pituitary_tumor`, or `no_tumor`; retain ambiguity explicitly. |
| `original_split`, `split_source` | Supplied split exactly as received and evidence for its origin; null if none. |
| `patient_group_id`, `patient_id_source`, `patient_mapping_confidence` | Pseudonymized group only where a valid patient ID and mapping are available; no direct identifier in the general manifest. |
| `file_bytes`, `file_sha256`, `decode_status`, `width`, `height`, `channels`, `bit_depth`, `format`, `orientation_metadata` | File integrity and decoder-observed properties. |
| `decoded_pixel_sha256` | Hash of a precisely defined decoded-pixel canonical byte representation. |
| `phash`, `near_duplicate_group_id` | Perceptual hash and adjudicated near-duplicate component, if any. |
| `audit_status`, `exclusion_reason`, `review_record_id` | Inclusion/quarantine decision and traceable review record. |

Keep additional relational outputs rather than packing lists into CSV columns:

- `duplicate_pairs.csv`: image IDs, match type, similarity/hash distance, thresholds/config version, reviewer decision, rationale.
- `source_matches.csv`: image IDs, candidate/source IDs, match method, confidence category (`confirmed`, `likely`, `unresolved`), reviewer decision.
- `split_assignments.csv`: sample ID, patient group, duplicate component, source group, split, assignment seed/config version.
- `audit-config.yaml`: canonical decode settings, allowed formats, perceptual hash settings/threshold, split ratios/seed, label mapping, software versions.
- `audit-summary.md`: expected vs observed counts, file errors, label conflicts, duplicate and overlap summaries, patient-ID coverage, split checks, limitations, and approval blockers.

For patient IDs, store only a pseudonymous stable token in general outputs. If a keyed HMAC is used, keep its key in a restricted secret store and outside the data/artifact directory; document the method without including the key. Do not export source patient IDs.

## 3. Deterministic audit sequence

### A. Inventory, integrity, and class counts

1. Enumerate all regular files in sorted relative-path order; record directories, file count, size, extension, and per-file SHA-256. Flag symlinks, unexpected files, unsupported formats, and archive extraction errors.
2. Decode each candidate image using a pinned decoder. Record corrupt/unreadable images, dimensions, channels, bit depth, format, orientation metadata, and any non-image files separately. Do not silently convert, repair, or discard failures.
3. Count files by original class and supplied split; map into the four canonical labels under a versioned explicit mapping. Report unknown labels, conflicting labels, missing classes, and duplicate paths. Show side-by-side counts for paper-reported values, source listing values, and audited local archive contents.
4. Hash decoded pixels using one documented representation: apply EXIF orientation consistently, convert to a declared channel order, preserve or explicitly standardize bit depth, and hash a byte stream prefixed with width, height, channel count, and dtype. Keep this separate from raw-file SHA-256.

### B. Exact and near duplicates

1. Group exact byte duplicates by `file_sha256`; group exact decoded-image duplicates by `decoded_pixel_sha256`. Report matches across classes, source datasets, candidate collections, and supplied split boundaries.
2. Generate a pinned perceptual hash for decoded images with settings recorded in `audit-config.yaml`. Use a declared Hamming-distance cutoff only to flag review candidates; do not auto-delete or automatically relabel images. Include a fixed resize/canonicalization method.
3. For flagged pairs, compute an additional pixel similarity measure under documented alignment rules where useful, create a contact sheet for authorized reviewers, and log each adjudication. Include transformed/cropped variants only if the transform search is specified in advance and its parameters are retained.
4. Store pairwise findings and connected duplicate components. A near-duplicate match is evidence for review, not proof of shared patient identity.

### C. Source overlap and provenance

1. Compare each candidate against every available upstream source archive and against the other candidate using exact and near-duplicate matching. For option C, compare the proposed normal source against Figshare and any other selected collection.
2. Report documented metadata matches separately from image-derived matches. Mark each match confirmed/likely/unresolved with method and reviewer evidence. Do not infer source membership solely from class or filename pattern.
3. Build a cross-candidate overlap report before considering any pooling. Until this audit is complete, treat overlap and independence as unknown.

### D. Patient grouping and split integrity

1. Validate patient/group identifiers against the source data dictionary or source maintainer documentation. Check missingness, duplicate IDs, ID scope, and whether the same ID consistently refers to one person within/between sources. Pseudonymize before general audit outputs.
2. Preserve supplied split assignments and their provenance unchanged. Test for sample duplicates, duplicate components, and verified patient groups crossing supplied train/validation/test boundaries. Report conflicts and group coverage.
3. For a proposed new split, create indivisible groups from verified patient IDs plus confirmed exact/near-duplicate components. Where source leakage is a concern, include source groups in the grouping constraints or define and report a source-held-out evaluation separately.
4. Assign groups—not images—to train, validation, and test using a documented algorithm, fixed seed, and predeclared ratios. Stratify by canonical label/source where group sizes permit. Verify no group or duplicate component crosses partitions, preserve class counts, and report any infeasible stratification rather than splitting groups to force balance.
5. If patient identifiers are unavailable or cannot be mapped for a material portion, mark patient-independent evaluation **unverified**. Duplicate-group separation alone does not establish patient-level separation. Do not make patient-independent claims.

### E. Freeze and review

1. Review all unreadable files, unknown labels, label conflicts, duplicates, and provenance matches. Every exclusion or relabeling requires a logged reason and reviewer; preserve the original row and value.
2. Freeze the manifest, pair/match reports, split assignment, code revision, and audit configuration. Calculate checksums for every output and include them in the summary.
3. Have a second reviewer verify counts, rights evidence, unresolved questions, duplicate adjudications, and split checks. No training approval until the dataset owner accepts the documented limitations and split protocol.

## 4. Minimum audit outputs and approval evidence

The audit run is reproducible when another authorized operator can use the pinned archive and recorded environment/configuration to regenerate the same inventory, manifest identifiers, checksums, count reports, duplicate/source-match candidates, and split assignment.

Before approving training, retain:

- Exact archive/version identity, checksum, source URLs, acquisition date, license/permission evidence, and required attribution.
- Paper/source/observed class-count reconciliation and documented label mapping for all four required labels.
- File-integrity and decode report with every failure dispositioned.
- Exact/near-duplicate report, cross-source and cross-candidate overlap findings, and adjudication log.
- Patient-ID source and coverage; if unavailable, explicit acknowledgment that patient-independent evaluation cannot be claimed.
- Original split inventory, leakage findings, and a frozen group-safe split with verified no-crossing checks—or a documented limitation and separately approved evaluation design.
- Signed dataset/version choice and approval of rights, provenance, inclusion/exclusion policy, and split protocol by the project owner/research lead.

An unresolved license, unidentified archive, unreconciled label/provenance conflict, or unreviewed split leakage blocks approval. The decision to tolerate a lack of patient identifiers must be explicit and must not be represented as patient-level validation.
