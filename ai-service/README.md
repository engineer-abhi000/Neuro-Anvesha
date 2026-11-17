# NeuroAnvesha AI Service

The local three-model demo uses `NEUROANVESHA_MODEL_REGISTRY` pointing to
`configs/demo-serving.json`. Each configured artifact is SHA-256 pinned and
validated by the normal restricted loader. Requests dispatch by the existing
`X-Model-Version-Id` UUID; unknown versions fail without fallback. Model status
includes a `models` list with each loaded identity. Run the repository's
`start-dev.ps1` for the verified local configuration. Details and real CPU
measurements are in `../docs/OBJECTIVE_1_THREE_MODEL_DEMO_AND_CPU_BENCHMARK.md`.

Objective 1 M1–M4 establish a shared Python service, data pipeline, torchvision architectures, and a configurable train/validation engine. This is one codebase for local Windows development and later Google Colab GPU work. Colab is an execution environment, not a separate implementation.

## Architecture

- `app/`: FastAPI application, HTTP routes, response schemas, and service functions.
- `ml/`: shared device detection, configuration loading, and package areas for data, preprocessing, models, training, and evaluation.
- `configs/objective1.example.toml`: initial experiment settings. These are starting values, not a finalized experimental protocol.
- `tests/`: synthetic tests. They do not load the external MRI dataset.
- `requirements.txt`: small service dependencies.
- `requirements-ml.txt`: Pillow, CPU-only PyTorch, and the matching CPU-only torchvision build used by the data and model pipelines. These large ML dependencies are separate from the small API environment.
- Checkpoints and history default to `~/.neuroanvesha/checkpoints`, outside the repository. `NEUROANVESHA_CHECKPOINT_DIR` can select another explicit output directory.

The service has `GET /health`, `GET /api/v1/model/status`, and `POST /api/v1/predictions`. It starts without a checkpoint and reports inference unavailable; prediction requests then return HTTP 503. It never constructs random weights as a fallback. When a compatible trusted checkpoint is configured, the service validates and loads it at startup, then performs deterministic JPEG/PNG inference.

## Inference foundation (B1 and B2.1)

The inference loader is separate from API routing and reuses the model factory, device selection, and deterministic `EvaluationTransform`. Supported checkpoint architectures are `mobilenet_v3_small`, `efficientnet_b0`, and `resnet18`. The loader accepts the existing full-training checkpoint format only when its format version, architecture, canonical class order, four-class RGB dimensions, normalization, validation metadata, model state dictionary, and `model_version_id` are compatible. The required `model_version_id` is the UUID from the matching Spring `model_versions.id` registry row. Training-only smoke checkpoints and metadata marked synthetic are rejected. Loading uses `torch.load(..., weights_only=True)` and strict state-dictionary matching. Only configure a trusted checkpoint; `restore_checkpoint()` for training restoration remains a separate trusted-artifact utility.

Configure the current process before starting Uvicorn:

```powershell
$env:NEUROANVESHA_MODEL_CHECKPOINT = '<absolute path to a trusted full train/validation checkpoint>'
$env:NEUROANVESHA_MODEL_CHECKPOINT_SHA256 = '<optional expected SHA-256>'
$env:NEUROANVESHA_MODEL_DEVICE = 'auto' # auto | cpu | cuda
```

The checkpoint path must be explicit and external to the request. SHA-256 verification is enforced when the optional expected hash is supplied. Without a configured checkpoint—or if it fails validation—health remains available, model status reports inference unavailable, and prediction returns 503 without exposing local paths or loader internals. No real trained checkpoint is included in the repository.

`POST /api/v1/predictions` accepts raw image bytes with `Content-Type: image/jpeg` or `image/png` and requires `X-Model-Version-Id` containing the expected registry UUID. FastAPI compares it to the validated UUID in checkpoint metadata; mismatch returns HTTP 409. A successful response includes `predictedClass`, `confidence`, `classScores` (four canonical classes), `modelName`, and `modelVersionId`. Missing/malformed headers are rejected by request validation. Empty, undecodable, oversized, unsupported-format, and DICOM payloads are rejected. The existing preprocessing performs EXIF orientation, RGB conversion, resize, and the checkpoint's configured normalization. DICOM decoding/windowing is not implemented.

The existing Spring provider sends the selected registry UUID and validates the returned UUID before its worker persists a prediction. The shared identifier is the existing `model_versions.id`; the public Spring analysis request/polling contract remains unchanged. Checkpoints produced by the current training code do not yet contain this registry binding, so they must remain unavailable until a controlled deployment packaging step records the correct UUID. Do not add or guess an identifier after training without verifying which registered model row represents that exact artifact.

## Local Windows setup

Python 3.13.12 is installed and the existing `ai-service/.venv` is an isolated environment based on it. Activate it from this directory:

```powershell
Set-Location ai-service
.\.venv\Scripts\Activate.ps1
python --version
```

For a fresh checkout where `.venv` does not exist, create it with the Python launcher (this does not modify the global Python installation):

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the small API and test dependencies only into this environment:

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
python -m pip install -r requirements-ml.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

The service requirements pin FastAPI, Pydantic, Uvicorn, and HTTPX2. The ML requirements pin Pillow plus CPU PyTorch and torchvision wheels. The official PyTorch CPU wheel index is added as an extra package index for the `+cpu` builds. This does not install CUDA or torchaudio. Tests use Python's standard-library `unittest`; no separate test runner is required. Do not install into Conda base.

## Run and test

```powershell
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

In another terminal, check `http://127.0.0.1:8000/health` and `http://127.0.0.1:8000/api/v1/model/status`.

Run the synthetic unit tests without bytecode writes:

```powershell
python -B -m unittest discover -s tests -v
```

These tests do not read the real dataset. Synthetic images and manifests use uniquely named temporary files in the already-existing `tests/` directory and remove only files created by the test fixture. This avoids new temporary directories, which the current Windows sandbox does not permit writing into.

## Configuration

Edit or copy `configs/objective1.example.toml` for an experiment. `NEUROANVESHA_DATASET_MANIFEST` overrides the optional `dataset.manifest_path` setting. The service does not require or open a manifest at startup.

Initial settings include the canonical classes `glioma`, `meningioma`, `pituitary_tumor`, and `no_tumor`; 224×224 input dimensions; seed 42; batch size 16; 10 epochs; learning rate 0.001; normalization mean/std of 0.5 per RGB channel; zero loader workers; and `device = "auto"`. Treat all of these as placeholders for planning and smoke tests, not approved protocol values.

`ml.device.detect_device()` optionally inspects PyTorch. It selects CUDA only when `torch.cuda.is_available()` reports true; otherwise it selects CPU. Intel Iris Xe is not treated as CUDA. The selection is configurable as `auto`, `cpu`, or `cuda`; an unavailable requested CUDA device falls back to CPU and reports why.

## Classification architectures (M3)

The model factory uses the standard torchvision implementations for `mobilenet_v3_small` (MobileNetV3-Small), `efficientnet_b0` (EfficientNet-B0), and `resnet18` (ResNet-18). It replaces each architecture's final classifier with a four-class linear head. The shared tensor contract is `[batch, channels, height, width]` input and raw logits shaped `[batch, 4]`; the default configuration expects `[batch, 3, 224, 224]`. The model input height and width use `experiment.image_height` and `experiment.image_width`, keeping the model and M2 preprocessing dimensions aligned.

Choose the default architecture and weights in `[model]` of `configs/objective1.example.toml`. For example:

```toml
[model]
architecture = "resnet18" # mobilenet_v3_small | efficientnet_b0 | resnet18
num_classes = 4
input_channels = 3
pretrained = false
```

Python usage:

```python
from ml.config import load_config
from ml.models.factory import create_configured_model
from ml.models.metadata import get_model_metadata

config = load_config()
model = create_configured_model(config)
metadata = get_model_metadata(model, config.model.architecture, config)
```

`pretrained = false` uses random initialization and is the setting used by all default smoke tests; constructing those models does not download weights. Setting it to `true` explicitly opts into the corresponding torchvision default weights, which may download on first use. No weights are bundled or checkpoints generated. Standard pretrained weights require three input channels; the factory rejects a non-RGB channel count when pretrained weights are requested. Non-pretrained architectures can be constructed with the configured channel count.

Run all local API, data, and architecture tests with `python -B -m unittest discover -s tests -v`. In Colab, use the same test command after checking that the runtime's torchvision is compatible with its PyTorch; do not install the Windows CPU-only wheels into a GPU runtime. Architecture tests use tiny synthetic tensors, CPU execution, evaluation mode, and no pretrained downloads.

## Reproducible training and validation (M4)

The shared `ml.training.trainer.fit(model, train_loader, validation_loader, config)` function supports all three factory models. It performs the forward pass, cross-entropy loss, backpropagation and optimizer step, followed by a no-gradient validation pass. It accepts only training and validation loaders; test data is not used for early stopping or best-checkpoint selection. Build the validation loader with `create_dataloader(config, "validation")` so M2's deterministic evaluation preprocessing is used.

Initial `[training]` settings in the example TOML are provisional baselines: Adam, weight decay `0.0001`, momentum `0.9` (used by SGD), StepLR every three epochs with gamma `0.1`, and early stopping on macro F1 with patience five. The engine also supports SGD, no scheduler, and ReduceLROnPlateau. `experiment.learning_rate` and `experiment.epochs` continue to control the initial learning rate and maximum epochs. These are reproducibility starting points, not claims of optimality or a finalized protocol. Objective 2 may compare and tune them under a predeclared experiment plan.

Each epoch records sample-weighted training and validation loss, validation accuracy, precision, recall, F1, per-class scores, the confusion matrix, and the learning rate used during that epoch. Precision, recall and F1 are macro averages: an unweighted mean across all configured classes; undefined per-class scores are zero. The confusion matrix uses true classes as rows and predicted classes as columns. Best-checkpoint selection and early stopping use the configured validation metric and direction; test metrics cannot influence either.

The trainer seeds Python, NumPy when available, PyTorch, and CUDA RNGs, and requests deterministic PyTorch algorithms where supported. Reproducibility is strongest on the same software/hardware stack; bitwise-identical results are not guaranteed across devices, drivers, library builds, or operations without deterministic implementations. Device choice reuses `ml.device.detect_device`, selecting CUDA only when PyTorch reports it available and otherwise using CPU.

Every run writes best and latest checkpoints plus a JSON history file under a unique run ID. Checkpoints include model, optimizer and scheduler state, epoch, seed, model identifier, configuration, device information, software versions, and validation history. Set `NEUROANVESHA_CHECKPOINT_DIR` to an external writable location if the home-directory default is unsuitable. Checkpoint files are ignored by Git; keep them outside the repository. Restore only checkpoint files from a trusted source.

The same call pattern works in Colab after configuring its external manifest and checkpoint directory and using the runtime's compatible PyTorch/torchvision stack:

```python
from ml.config import load_config
from ml.data.loader import create_dataloader
from ml.models.factory import create_configured_model
from ml.training.trainer import fit

config = load_config()
train_loader = create_dataloader(config, "train")
validation_loader = create_dataloader(config, "validation")
model = create_configured_model(config)
result = fit(model, train_loader, validation_loader, config)
```

M4 has only been tested with synthetic tensors. No real MRI training, split freeze, pretrained-weight download, or real checkpoint generation is part of this milestone.

## Experimental readiness and runner (M5.1)

Before an experiment, run the read-only technical readiness check against an explicitly configured external manifest:

```powershell
python -m ml.data.readiness --manifest $env:NEUROANVESHA_DATASET_MANIFEST
```

It reports schema/dataset versions, total records, class and split distributions, missing images, checksum failures, duplicate sample IDs, exact cross-split path/content leakage, undecodable images, and technical status. `ready_for_technical_use` means only that the versioned manifest and referenced images pass technical checks and contain all four labels and all three splits. The report explicitly leaves patient independence unassessed and human duplicate adjudication undone; it does not freeze or endorse any split.

Run one experiment through the shared entry point:

```powershell
if (-not $env:NEUROANVESHA_CHECKPOINT_DIR) {
  $env:NEUROANVESHA_CHECKPOINT_DIR = Join-Path $HOME ".neuroanvesha/checkpoints"
}
python -m ml.training.run_experiment `
  --model resnet18 `
  --config configs/objective1.example.toml `
  --manifest $env:NEUROANVESHA_DATASET_MANIFEST `
  --run-id objective1-resnet18-baseline-01 `
  --output-directory $env:NEUROANVESHA_CHECKPOINT_DIR
```

The runner accepts a model identifier, TOML path (or loaded `AppConfig` in Python), manifest path, run ID, and external output directory. It reuses M2's loader, M3's model factory, and M4's trainer/checkpoint manager. It never constructs a test loader. Checkpoint paths inside the repository are rejected, and `model.pretrained` must be false in M5.1.

For a clearly labelled **training-only smoke test**, append `--training-only-smoke-test`. This runs one epoch using at most the first eight records from the `train` split (`--smoke-test-max-training-records` changes the cap), computes no validation or test metrics, and saves a latest technical checkpoint plus history with `research_performance_claims = false`; it does not create a best checkpoint. M2's strict manifest validator still verifies every listed image and checksum before returning any split loader, so validation/test files may be read for integrity checks, but they are never batched into the smoke-test training loader or passed to the model. This smoke run is not a performance result and does not select a model using the provisional test split.

### Minimal Colab procedure

1. Clone or otherwise obtain this same repository revision in the Colab workspace, then change to `ai-service/` (replace the placeholder with the authorized repository URL):

   ```python
   !git clone <repository-url> NeuroAnvesha
   %cd /content/NeuroAnvesha/ai-service
   ```

2. Use Colab's installed PyTorch and torchvision pair. Check the versions and selected runtime device; do not install the local Windows CPU wheels into a Colab GPU runtime. Install Pillow only if it is missing.

   ```python
   import torch, torchvision
   from ml.device import detect_device
   print(torch.__version__, torchvision.__version__)
   print(detect_device("auto"))
   ```

3. Mount approved external storage and set `NEUROANVESHA_DATASET_MANIFEST` to its manifest path and `NEUROANVESHA_CHECKPOINT_DIR` to an external writable output directory.

   ```python
   from google.colab import drive
   import os
   drive.mount("/content/drive")
   os.environ["NEUROANVESHA_DATASET_MANIFEST"] = "/content/drive/MyDrive/<approved-data>/manifest.csv"
   os.environ["NEUROANVESHA_CHECKPOINT_DIR"] = "/content/drive/MyDrive/<approved-output>/checkpoints"
   ```
4. Run the readiness command, inspect its technical report and the unresolved patient/duplicate caveats, then run the experiment entry point. For the first real-data check, use the training-only smoke-test flag and review the output metadata before scheduling a validation-based experiment.

The same Python modules and commands are used locally and in Colab. Colab supplies the runtime device; the shared device utility selects CUDA only when PyTorch reports it available. No real manifest or training run was used to develop or test M5.1.

## External manifest and loader

The M2 CSV contract is versioned with `manifest_schema_version=1`. Every row contains `dataset_version`, `sample_id`, `image_path`, `canonical_label`, `split`, and `file_sha256`. Relative image paths resolve from the manifest's directory; absolute paths are also accepted. Keep the manifest and images outside Git and configure the manifest through `NEUROANVESHA_DATASET_MANIFEST`. The manifest is external to Git even when its path is configured in the TOML file.

Example schema (illustrative only; not generated from the MRI dataset):

```csv
manifest_schema_version,dataset_version,sample_id,image_path,canonical_label,split,file_sha256
1,synthetic-v1,sample-a,D:/external-data/sample-a.png,glioma,train,0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef
```

The loader rejects missing columns/values, unsupported versions, unknown labels/splits, repeated sample IDs, missing or unreadable files, checksum mismatches, and exact-image path/hash leakage across splits. It reports these conditions as errors rather than dropping rows. It does not infer patient identity; no patient-independent evaluation claim is supported by this pipeline alone.

`create_dataloader(config, split)` supports `train`, `validation`, and `test`, returning image tensors shaped `[batch, 3, height, width]` and integer class indices. Training shuffles; validation and test do not. The evaluation transform is deterministic. Training has a separate optional horizontal flip, disabled by default because flipping reverses laterality. Enable it only if the reviewed protocol confirms laterality is not relevant.

## Data and run reproducibility

Pin the manifest checksum and dataset version outside the repository, retain the manifest's image SHA-256 values, keep the source images immutable, and record the configuration, random seed, code revision, and PyTorch/Pillow versions for each run. Exact-hash split checks catch byte-identical content crossing train/validation/test, but do not establish patient independence or detect all transformed/cropped copies. The dataset card and audit reports continue to mark the candidate split provisional, duplicate review pending, upstream rights unresolved, and patient independence unverified.

## Google Colab strategy

Use the same repository and the same `ml/` code in Colab. Keep Colab's runtime-provided accelerator-compatible PyTorch; install Pillow if needed, and do not install the Windows CPU-only `requirements-ml.txt` in a GPU runtime. Keep notebook orchestration in Colab notebooks or commands, while shared loading, preprocessing, model, and training logic remains in this package. Do not add a Colab-only implementation. No model training is included in M2.

## Later Spring Boot integration

The existing Spring Boot API currently reports provider unavailability instead of inventing predictions. A later milestone can connect its analysis provider to this service over a versioned HTTP contract, with request validation, timeouts, and explicit unavailable/error states. M1 does not change the Spring Boot or React applications, database schema, or runtime configuration. Do not expose this development service publicly or send real patient data until authentication, authorization, and data-handling controls are designed.
