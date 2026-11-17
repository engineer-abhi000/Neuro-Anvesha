# Google Colab Objective 1 Training Guide

**Purpose:** Run the existing shared Objective 1 training code in a Colab runtime after data-use approval, duplicate/split decisions, and the experiment protocol are authorized. This guide does not change model, preprocessing, split, or evaluation methodology.

**Readiness status:** The code uses portable Python paths and detects CUDA at runtime, so it is structurally suitable for Colab. Training has only been validated synthetically in the current project; no Colab execution or real-data training is established by this inspection. Do not begin real training until dataset readiness and split/protocol authorization are recorded.

## Existing entry points and behavior

- Single model: `python -m ml.training.run_experiment` with `--model`, `--config`, `--manifest`, `--run-id`, and `--output-directory`.
- Three-model runner: `python -m ml.training.benchmark` with `--models`, `--config`, `--manifest`, `--output-directory`, and optional benchmark overrides. It uses the same config, seed, manifest, train/validation behavior, and training engine for each architecture.
- Dataset readiness: `python -m ml.data.readiness --manifest <csv>`. This is a read-only technical validator; it checks schema, paths, checksums, image decoding, labels/splits, and leakage. A pass does not authorize the split or establish patient independence.
- Evaluation comparison: `python -m ml.evaluation.compare <history-json> ... --json`. Pass only the exact history files from the runs intended for that comparison; `--history-dir` can collect unrelated older runs too.
- Synthetic software tests: `python -B -m unittest discover -s tests -v`. These use synthetic data. The separate runner flag `--training-only-smoke-test` is not a synthetic-data test: it requires a manifest and trains only on a capped subset of its training partition, without validation metrics or test-set model selection.

The runner never constructs a test loader. For a full run, training updates use `train`; validation is used for per-epoch metrics, early stopping, and best-checkpoint selection. The test partition is excluded from training and selection. Strict manifest validation still checks every referenced image and checksum before loaders are returned.

Initial example configuration values are in `configs/objective1.example.toml`: four classes, RGB 224×224, seed 42, 10 epochs, batch size 16, learning rate 0.001, Adam, configured scheduler/early stopping, `device = "auto"`, and `pretrained = false`. These are provisional example settings, not final research protocol values. Preserve the approved protocol rather than tuning them ad hoc in Colab.

## Dependencies and Colab runtime

`requirements.txt` contains the small FastAPI service dependencies and is not needed to execute the training CLI. `requirements-dev.txt` adds the test dependency. `requirements-ml.txt` pins Pillow and **CPU-only** PyTorch/torchvision for local setup; do not install this file into a Colab GPU runtime. Colab's installed PyTorch and torchvision must be treated as a pair and checked in the active runtime. TorchVision 0.29.2's official release notes state compatibility with PyTorch 2.14 and later; PyTorch's release compatibility matrix lists Python support for its release. See the [TorchVision 0.29.2 release](https://github.com/pytorch/vision/releases/tag/v0.29.2) and [PyTorch release compatibility matrix](https://github.com/pytorch/pytorch/blob/main/RELEASE.md).

In Colab, select **Runtime → Change runtime type → GPU**. Then inspect the actual runtime before installing anything:

```python
import sys
import torch
import torchvision
from ml.device import detect_device

print("Python:", sys.version)
print("PyTorch:", torch.__version__)
print("torchvision:", torchvision.__version__)
print("CUDA available:", torch.cuda.is_available())
print("Selected device:", detect_device("auto"))
if not torch.cuda.is_available():
    raise RuntimeError("This runtime has no available CUDA device; select a GPU runtime before real training.")
print("GPU:", torch.cuda.get_device_name(0))
print("GPU total memory (GiB):", round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2))
```

Do not force CUDA in code or assume Colab actually assigned a GPU. If importing PyTorch/torchvision fails or their builds are incompatible, stop and select a supported Colab runtime/package pair; do not blindly upgrade the runtime. Python 3.11+ is required by the use of `tomllib`; the repository's local venv uses Python 3.13.12.

The only additional training dependency beyond the Colab PyTorch/torchvision installation is Pillow. Check first and install only if absent:

```python
import importlib.util
print("Pillow installed:", importlib.util.find_spec("PIL") is not None)
```

```python
%pip install Pillow==12.1.0
```

Restart the runtime only if Colab requests it. Do not run `pip install -r requirements-ml.txt` in a GPU runtime because those are CPU wheels. The code does not require CUDA-specific branches: `ml.device.detect_device("auto")` uses CUDA only when PyTorch confirms availability and otherwise falls back to CPU.

## Obtain the shared project code

Use the authorized repository URL and approved revision. Do not create a Colab-only copy of model/training code.

```python
%cd /content
!git clone <authorized-repository-url> NeuroAnvesha
%cd /content/NeuroAnvesha/ai-service
```

If the same repository revision is already in the runtime, inspect its commit and working tree rather than cloning over an existing directory.

## Dataset and manifest

The loader consumes the external version 1 CSV manifest, not a fixed directory convention. Required columns are:

`manifest_schema_version,dataset_version,sample_id,image_path,canonical_label,split,file_sha256`

Each `image_path` must resolve in the Colab runtime. Absolute Linux paths are supported. Relative paths resolve relative to the manifest file's directory. A Windows path such as `E:\...` cannot resolve in Colab; use the already-provided Colab-compatible manifest whose image paths point to the staged Linux files. Do not regenerate or alter labels, hashes, or split assignments for this guide.

The existing staging utility is `tools/stage_colab_dataset.py`. It mounts Drive (unless `--no-mount`), reads the original ZIP and manifest from `MyDrive/NeuroAnvesha/incoming`, and writes into `MyDrive/NeuroAnvesha/datasets/`. It refuses to overwrite its existing output paths. Because this training-preparation task does not access/copy data, only run that utility in a separately authorized dataset-staging operation and only after checking that its target paths do not already exist.

Expected staged layout from that utility:

```text
/content/drive/MyDrive/NeuroAnvesha/
  datasets/
    archive/                                      # extracted image tree
    nickparvar_kaggle_v2_candidate_manifest_v1_original.csv
    nickparvar_kaggle_v2_candidate_manifest_v1_colab.csv
    nickparvar_kaggle_v2_candidate_manifest_v1_colab_readiness.json
  runs/objective1/                                # checkpoints and histories
```

The image subdirectory layout is retained from the archive (`Training/<source-class>/...` and `Testing/<source-class>/...`); the manifest determines the research train/validation/test assignments. The source directory names must not be used to silently regenerate the approved split.

Mount Drive and set paths only after confirming the already staged manifest/report and split are authorized for the run:

```python
from google.colab import drive
import os
from pathlib import Path

drive.mount("/content/drive")
DATA_ROOT = Path("/content/drive/MyDrive/NeuroAnvesha/datasets")
MANIFEST = DATA_ROOT / "nickparvar_kaggle_v2_candidate_manifest_v1_colab.csv"
OUTPUT_DIR = Path("/content/drive/MyDrive/NeuroAnvesha/runs/objective1")
if not MANIFEST.is_file():
    raise FileNotFoundError(f"Authorized Colab manifest is not present: {MANIFEST}")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
os.environ["NEUROANVESHA_DATASET_MANIFEST"] = str(MANIFEST)
os.environ["NEUROANVESHA_CHECKPOINT_DIR"] = str(OUTPUT_DIR)
```

Run the read-only readiness check and inspect its full JSON result before training:

```python
!python -m ml.data.readiness --manifest "$NEUROANVESHA_DATASET_MANIFEST"
```

Stop if the command fails, paths/checksums fail, dataset version/hash differs from the approved record, or the split remains unauthorized. `ready_for_technical_use` is not research approval and does not prove patient-level independence or complete duplicate adjudication.

## Training commands

All commands below use the existing TOML, manifest assignments, seed, and common Objective 1 training engine. The runner overrides only the selected architecture from `--model`; `pretrained=false`, so it does not download torchvision weights. Each command runs the configured 10-epoch train/validation experiment. Use unique run identifiers; do not reuse IDs because best/latest/history files with the same ID are replaced on later runs.

Generate a unique tag once for a comparable three-model set:

```python
from datetime import datetime, timezone
RUN_TAG = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
```

Run these one at a time or sequentially in one Colab cell:

```python
!python -m ml.training.run_experiment --model mobilenet_v3_small --config configs/objective1.example.toml --manifest "$NEUROANVESHA_DATASET_MANIFEST" --run-id "obj1-mobilenet-v3-small-$RUN_TAG" --output-directory "$NEUROANVESHA_CHECKPOINT_DIR"
```

```python
!python -m ml.training.run_experiment --model efficientnet_b0 --config configs/objective1.example.toml --manifest "$NEUROANVESHA_DATASET_MANIFEST" --run-id "obj1-efficientnet-b0-$RUN_TAG" --output-directory "$NEUROANVESHA_CHECKPOINT_DIR"
```

```python
!python -m ml.training.run_experiment --model resnet18 --config configs/objective1.example.toml --manifest "$NEUROANVESHA_DATASET_MANIFEST" --run-id "obj1-resnet18-$RUN_TAG" --output-directory "$NEUROANVESHA_CHECKPOINT_DIR"
```

Each completed full run writes `<run-id>-best.pt`, `<run-id>-latest.pt`, and `<run-id>-history.json` in the configured external directory. Best checkpoint selection and early stopping use the configured validation metric, currently macro F1; the test partition is not loaded by the experiment runner. The training engine records seed, device, config, software versions, validation history, and checkpoint paths. The initial seed/configuration still require research-lead approval.

## Compare and restore artifacts

After all three runs complete successfully, compare only their matching histories:

```python
OUT = os.environ["NEUROANVESHA_CHECKPOINT_DIR"]
history_files = [
    f"{OUT}/obj1-mobilenet-v3-small-{RUN_TAG}-history.json",
    f"{OUT}/obj1-efficientnet-b0-{RUN_TAG}-history.json",
    f"{OUT}/obj1-resnet18-{RUN_TAG}-history.json",
]
```

```python
!python -m ml.evaluation.compare \
  "$NEUROANVESHA_CHECKPOINT_DIR/obj1-mobilenet-v3-small-$RUN_TAG-history.json" \
  "$NEUROANVESHA_CHECKPOINT_DIR/obj1-efficientnet-b0-$RUN_TAG-history.json" \
  "$NEUROANVESHA_CHECKPOINT_DIR/obj1-resnet18-$RUN_TAG-history.json" \
  --json
```

The comparison ranks eligible runs using validation macro F1 and validation loss as a tiebreaker. It does not evaluate the held-out test split. Do not interpret validation comparison as final test performance. The existing `restore_checkpoint()` can restore model state and optional optimizer/scheduler state from a trusted checkpoint, but the repository does not yet define a production inference artifact loader; do not use this as a deployed prediction service.

Drive is used here as the durable output destination, so histories and checkpoints persist beyond the runtime. Drive-backed I/O may be slower than local Colab storage. Avoid moving outputs into the repository. Confirm all expected files and nonzero sizes before ending the session; do not overwrite previous runs.

## Memory and performance expectations

Configured input is 224×224 RGB with batch size 16 and full-precision model training. The three candidate models are lightweight compared with large vision models, but peak memory depends on the selected Colab GPU, framework build, activation tensors, and other runtime allocations. No Colab peak-memory measurement exists. Treat 8 GiB as a planning floor and 12 GiB or more as preferable headroom for batch 16; this is not a guarantee. Before the full run, inspect the actual GPU memory and leave headroom. If CUDA out-of-memory occurs, stop and record the failure; changing batch size, precision, workers, or architecture settings changes the experiment conditions and requires approval/documentation rather than a silent adjustment.

Potential bottlenecks include mounting/reading 7,200 images from Drive, strict per-image SHA-256 and decode validation, `num_workers=0` in the initial config, checkpoint writes to Drive every epoch, and the slower of the three architectures/runtime GPUs. Keep the same approved settings across architectures for comparison.

## Troubleshooting

- **CUDA unavailable:** confirm Colab GPU runtime selection and inspect `torch.cuda.is_available()`. Do not force a CUDA device when unavailable.
- **Torch/torchvision import or ABI error:** record both versions and runtime Python, then use a compatible Colab-provided pair. Do not install local CPU-only wheels or blindly upgrade.
- **Pillow missing:** install only the pinned Pillow dependency shown above.
- **Manifest path missing/checksum mismatch:** verify the Linux manifest points to the staged image tree and stop; do not rewrite paths or hashes during an authorized research run.
- **Manifest technical pass but approval absent:** do not train. Technical checks do not authorize data use or the split.
- **OOM:** stop and preserve the log. Do not alter batch size, input size, precision, model, or data workers without protocol approval.
- **Drive write/checkpoint failure:** stop; do not assume a checkpoint exists. Check output files and run IDs before any retry to avoid replacing artifacts.
- **Run interruption:** check whether `latest`/history exists and verify it is complete before deciding whether to resume. The current CLI has no resume-from-checkpoint option; a fresh run needs a new unique ID and is not a continuation.
- **Comparison includes unrelated histories:** pass the three exact history paths rather than `--history-dir`.

## First authorized real-data run

After dataset provenance/use approval, duplicate/split readiness approval, and protocol approval are documented, and after the runtime GPU, staged manifest, and output directory have been verified, the recommended first full run is:

```python
!python -m ml.training.run_experiment --model mobilenet_v3_small --config configs/objective1.example.toml --manifest "$NEUROANVESHA_DATASET_MANIFEST" --run-id "obj1-mobilenet-v3-small-$RUN_TAG" --output-directory "$NEUROANVESHA_CHECKPOINT_DIR"
```

This command is a launch recommendation only. It has not been run in Colab and does not assert that the provisional manifest/split is authorized or that any research result exists.
