# Experiment protocol

## Purpose

Define a repeatable record for model evaluation and comparison. The Spring backend has experiment persistence; Objective 1/2 dataset-audit, training, and evaluation execution tooling is not established by this protocol. Dataset candidates and unresolved readiness decisions are recorded in [dataset-card.md](dataset-card.md).

## Verified dataset decisions and unresolved items

- The required canonical labels are `glioma`, `meningioma`, `pituitary_tumor`, and `no_tumor`.
- Two literature-reported collections and one Figshare-plus-normal-source design are compared as candidate options only. None is acquired locally or approved for training; neither paper-linked archive is established as the exact version used in its cited experiment, and the normal source for the Figshare design has not been selected.
- The 7,023-image report describes a multi-source Kaggle collection. Its precise archive version is unresolved; a later version of the same Kaggle DOI has different counts and a published split-leakage warning.
- The 4,517-image report cites a Kaggle dataset whose current linked v2 lists 3,264 files. The paper-to-archive count/provenance discrepancy is unresolved.
- Figshare source records include patient IDs and fold metadata, but whether those can be mapped to all derivative images in either cited experiment is unresolved. Image-level source IDs, cross-candidate overlap, rights for exact versions, and leakage-safe split availability remain unresolved. Do not merge the candidates or assume independence.
- The dataset card contains the decision matrix; [author-inquiry-khan-2025.md](author-inquiry-khan-2025.md) is a draft only and has not been sent; [dataset-audit-plan.md](dataset-audit-plan.md) defines the pre-training audit. Complete those steps and obtain the project owner's dataset/version and rights decision before closing Phase 1.
- The version-specific [Nickparvar v2 acquisition and audit runbook](nickparvar-v2-acquisition-plan.md) is also a plan only; no data has been acquired and Kaggle access is not configured in this environment.
- No training, model comparison, or performance result is authorized or claimed by this readiness investigation.

Before an experiment is approved, complete the manifest and audit procedure in `dataset-card.md`; pin the data archive/version, verify usage rights, reconcile counts, audit duplicates/source overlap, establish patient groups where possible, and freeze leakage-safe splits. If patient grouping cannot be established, state that limitation and do not describe the evaluation as patient-independent.

## Before a run

1. Assign an experiment ID and descriptive name.
2. Record the immutable dataset/version reference, inclusion criteria, preprocessing pipeline, and train/validation/test split strategy. Keep patient-level grouping intact to prevent leakage across splits.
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
