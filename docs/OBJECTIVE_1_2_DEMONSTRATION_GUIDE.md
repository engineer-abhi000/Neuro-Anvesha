# Objective 1 and 2 Demonstration Guide

**Prepared:** 2026-11-03
**Purpose:** Demonstrate implemented software and experiment preparation truthfully. This guide does not authorize real-data training or the full benchmark.

## Before the demo

Use the existing isolated environment. No package installation is required when `.venv` is healthy.

```powershell
Set-Location E:\NeuroAnvesha\ai-service
.\.venv\Scripts\Activate.ps1
python --version
```

The current Windows dataset-audit suite has a temporary-directory permission blocker. Do not rerun it in the demo until a safe environment-level fix is established. The AI-service synthetic suite passed 47 tests on 2026-11-03; no real MRI data was accessed.

## Suggested 10-minute sequence

### 1. Show service health and honest model readiness

Terminal 1:

```powershell
Set-Location E:\NeuroAnvesha\ai-service
.\.venv\Scripts\Activate.ps1
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Terminal 2:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod http://127.0.0.1:8000/api/v1/model/status
```

Explain that health is available but there are no approved model weights, predictions, or inference endpoint.

### 2. Show model architecture contract and synthetic tests

From `E:\NeuroAnvesha\ai-service`:

```powershell
python -B -m unittest tests.test_models tests.test_device tests.test_config tests.test_api -v
```

These are synthetic code tests. Do not present their assertions as MRI performance results. If the current Windows sandbox produces a temporary-directory error, stop rather than alter permissions.

For a complete one-epoch synthetic train/validation demonstration across all three architectures, run from `E:\NeuroAnvesha\ai-service`:

```powershell
python tools\run_synthetic_objective1_demo.py
```

It creates generated fixture images in the test fixture's existing flat-file location and removes only those unique fixture files on exit. Checkpoints, histories, restored states, and comparison JSON are written directly to the existing `%TEMP%` directory with a unique `objective1-synthetic-...` prefix. Histories are marked `research_performance_claims: false` and the comparison utility excludes them from research rankings by default. The script opts in only for its separate, clearly labelled synthetic comparison.

### 3. Show the existing configuration

Open `configs/objective1.example.toml`. Point out four canonical classes, 224×224 input, random seed, provisional optimizer/scheduler/early-stopping values, `pretrained = false`, and optional augmentation disabled. State these are starting settings, not finalized protocol choices.

### 4. Show data pipeline and readiness evidence

The external manifest is not in Git. A read-only readiness command, when approved for demonstration, is:

```powershell
$env:NEUROANVESHA_DATASET_MANIFEST = Join-Path $env:USERPROFILE '.neuroanvesha\datasets\nickparvar_kaggle_v2_candidate_manifest_v1.csv'
python -m ml.data.readiness
```

This reads image files to verify integrity and decodeability. It is not a split approval. Current recorded evidence is 7,200 rows, 1,800/class, 5,040/1,080/1,080 split rows; technical validation does not establish rights, patient independence, or completion of human duplicate review. Show the [dataset readiness report](PHASE_1_DATASET_READINESS_REPORT.md) rather than opening MRI images or exposing sample-level records.

### 5. Explain Objective 1 execution boundary

Show `ml/training/run_experiment.py`, `trainer.py`, `benchmark.py`, and `evaluation/compare.py`. Explain that the production path supplies train and validation loaders only; validation selects checkpoints; the provisional test split is not used for tuning/model selection. Benchmark output paths are required to be outside the repository. The training benchmark compares validation metrics; do not execute the full benchmark during this demonstration.

To demonstrate model-only synthetic inference profiling for each model, use a distinct external output filename:

```powershell
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
python -m ml.evaluation.benchmark_model --model mobilenet_v3_small --device cpu --warmup-iterations 5 --measurement-iterations 30 --output "$env:TEMP\obj1-profile-$stamp-mobilenet.json"
python -m ml.evaluation.benchmark_model --model efficientnet_b0 --device cpu --warmup-iterations 5 --measurement-iterations 30 --output "$env:TEMP\obj1-profile-$stamp-efficientnet.json"
python -m ml.evaluation.benchmark_model --model resnet18 --device cpu --warmup-iterations 5 --measurement-iterations 30 --output "$env:TEMP\obj1-profile-$stamp-resnet18.json"
```

These profiles use randomly initialized models and zero tensors. They measure the local CPU/runtime only; do not compare them with Colab GPU figures as if they shared hardware conditions. Retain the device, input shape, batch size, warm-up, and iteration fields with every measurement.

### 6. Explain Objective 2 honestly

Show [Objective 2 status](OBJECTIVE_2_IMPLEMENTATION_STATUS.md). Pretrained model constructors, Adam/SGD, schedulers, optional horizontal flip, and seed/config capture exist. However, the experiment runner rejects pretrained weights, layer freeze/unfreeze controls and automated HPO are absent, and no optimization result exists. This demonstrates implementation preparation, not completed transfer learning.

## Colab staging-only procedure

The existing [staging script](../ai-service/tools/stage_colab_dataset.py) is designed to mount Drive and accept an archive plus original manifest already placed under `MyDrive/NeuroAnvesha/incoming/`. No Colab runtime was available to verify staging in this assessment. Staging extracts/re-hashes all 7,200 files, copies the original manifest, writes a Linux-path manifest, runs existing readiness validation, and stores results in Drive. It does not train models.

In a Colab notebook, first choose a runtime explicitly, then:

```python
from google.colab import drive
drive.mount('/content/drive')
```

Upload the exact ZIP and the unchanged external manifest to:

```tex
/content/drive/MyDrive/NeuroAnvesha/incoming/archive.zip
/content/drive/MyDrive/NeuroAnvesha/incoming/nickparvar_kaggle_v2_candidate_manifest_v1.csv
```

Obtain the same project revision in `/content/NeuroAnvesha` using the project owner's repository URL and install the repository's pinned Colab-compatible ML dependencies in that Colab runtime. Then run staging only:

```bash
cd /content/NeuroAnvesha/ai-service
python tools/stage_colab_dataset.py
```

Expected Drive outputs are under `/content/drive/MyDrive/NeuroAnvesha/datasets/`: extracted `archive/`, unchanged `nickparvar_kaggle_v2_candidate_manifest_v1_original.csv`, rewritten `nickparvar_kaggle_v2_candidate_manifest_v1_colab.csv`, and its readiness JSON. The script refuses to overwrite existing outputs. If it fails after creating any output, it may leave partial files; inspect the Drive directory manually and do not rerun into that destination until the owner has determined how to proceed. Staging has not been executed in Colab, and no training command is provided here.

## Claims to make and avoid

**Accurate:** “The three Objective 1 model implementations and shared synthetic-tested training/validation pipeline are present. The manifest is technically validated in the prior audit and remains provisional. Objective 2 preparation features are partial.”

**Do not claim:** real model training, winning model, accuracy/F1, successful transfer learning, patient-independent evaluation, completed duplicate review, cleared upstream rights, or a Colab staging run.

See [Phase 1 readiness](PHASE_1_DATASET_READINESS_REPORT.md), [Objective 1 status](OBJECTIVE_1_IMPLEMENTATION_STATUS.md), and [Objective 2 status](OBJECTIVE_2_IMPLEMENTATION_STATUS.md) for details.