# Objective 1 Implementation Status

**As of:** 2026-11-03
**Objective:** Evaluate lightweight deep-learning models for four-class brain tumor MRI classification.

## Implemented

- Manifest schema validation, image/path/checksum/decode checks, canonical four-class labels, split-aware datasets, and configurable DataLoaders (`ai-service/ml/data/`).
- RGB conversion, EXIF orientation handling, resize, tensor conversion, normalization, and distinct training/evaluation transforms (`ai-service/ml/preprocessing/`). Evaluation preprocessing is deterministic. Horizontal reflection is optional and disabled by default because it reverses laterality.
- Torchvision MobileNetV3-Small, EfficientNet-B0, and ResNet18 implementations with a consistent four-logit output contract and central model factory (`ai-service/ml/models/`).
- Shared CPU/CUDA device selection, common cross-entropy train/validation engine, Adam/SGD, StepLR/ReduceLROnPlateau, validation-metric checkpointing, early stopping, macro/per-class metrics, confusion matrix, and reproducibility metadata.
- Single experiment runner and multi-model benchmark utility (`ai-service/ml/training/`). The runner constructs train and validation loaders only. The trainer uses validation for checkpoint selection. No test loader or test metric is used during training, tuning, or model selection. Manifest integrity validation can read all files, including test-file bytes, but those records do not enter train/validation model batches.
- Checkpoints and histories default outside Git under the user's NeuroAnvesha data directory; output paths inside the repository are rejected by the benchmark/checkpoint controls.
- Experiment histories/checkpoints capture run ID, manifest path and dataset version where available, used split names, parameter counts, checkpoint locations, start timestamp, and elapsed training/validation seconds. Comparison reads actual parameter counts from recorded model metadata.
- `ml/evaluation/inference_profile.py` and `benchmark_model.py` provide dataset-free profiling with warm-up, repeated batch latency, throughput, serialized state-dict size, device/platform information, and CUDA peak allocated memory only when CUDA is used. CPU peak memory is left unavailable rather than guessed. Measurements depend on hardware and test conditions.
- `tools/run_synthetic_objective1_demo.py` runs one CPU epoch for each architecture on generated four-class images, validates on a separate synthetic partition, restores the best checkpoint, and writes a clearly labelled synthetic-only comparison outside Git. Its histories are marked non-research; the comparison utility excludes them by default and requires an explicit opt-in for the separate synthetic summary.
- FastAPI health and model-status routes are available. Model status correctly reports that inference is unavailable until weights are configured.

## Verification and research status

The full AI-service synthetic suite ran on 2026-11-03: **47 passed, 0 failed, 0 skipped**. Focused coverage includes validation no-gradient mode, zero-division/class ordering, stored run metadata, synthetic-history exclusion, and synthetic inference profiling. No MRI data was used. The full dataset-audit suite remains blocked on Windows fixture-directory permissions; the latest retry ran 25 tests with 1 pass and 24 errored methods (26 error reports including subtests). See the [Phase 1 readiness report](PHASE_1_DATASET_READINESS_REPORT.md).

### Local CPU engineering profile (not research results)

Measured with random initialization, zero input tensors, 224×224 RGB, batch size 1, 5 warm-ups, and 30 timed forwards per model. These local CPU timings are a basic software measurement, not a stable hardware comparison or a clinical/model-performance result.

| Model | Parameters | Serialized state dict | Mean latency | Median latency | Throughput |
|---|---:|---:|---:|---:|---:|
| MobileNetV3-Small | 1,521,956 | 6,217,751 bytes | 7.11 ms | 5.91 ms | 140.58 images/s |
| EfficientNet-B0 | 4,012,672 | 16,343,535 bytes | 21.48 ms | 22.34 ms | 46.56 images/s |
| ResNet18 | 11,178,564 | 44,791,243 bytes | 20.48 ms | 20.42 ms | 48.83 images/s |

CPU peak-memory measurement is unavailable in this run. CUDA was not used. Do not compare these measurements directly with another computer, Colab GPU, or trained-model production deployment without matching and documenting conditions.

No real-data training, validated model comparison, test-set evaluation, or clinical performance claim has been produced. A local CPU microprofile and synthetic validation comparison were run only to verify the software workflow; they are not MRI research results. The configuration values in `ai-service/configs/objective1.example.toml` remain initial settings, not approved protocol parameters.

## Remaining gates

- Obtain research/data-use clearance for the exact files, including upstream component rights and attribution requirements.
- Complete or formally disposition human duplicate review; current queue has 4,161 of 4,162 pairs pending.
- Record validated patient/source grouping coverage if available. Patient-level independence remains unverified and is not an unconditional prerequisite for the research lead's approved image-level, duplicate-group-aware evaluation; no patient-independent claim may be made.
- Review and approve the provisional split and predeclare the protocol, including computational-performance measurements if required.
- Resolve the Windows dataset-audit test environment before relying on a fresh full audit test run.
- Run approved experiments in an explicitly authorized environment, with the provisional test partition isolated until one-time evaluation.

## Demonstration claim

It is accurate to demonstrate that the Objective 1 **software pipeline is implemented and synthetically tested**. It is not accurate to claim that Objective 1 model evaluation or research experiments are complete.


