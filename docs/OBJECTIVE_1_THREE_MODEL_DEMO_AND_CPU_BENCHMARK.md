# Three-model Objective 1 demo and CPU benchmark

Verified locally on 2026-11-14. All three models are active and selectable at
http://127.0.0.1:5173/. No training, original checkpoint edits or reserved-test
image evaluation occurred. Original source SHA-256 values were rechecked after
serving and benchmarking.

## Serving and model identities

The existing frontend already selects an active registry UUID. Spring Boot sends
that UUID as `X-Model-Version-Id` to the same FastAPI provider URL. FastAPI now
dispatches to the exact loaded UUID in `configs/demo-serving.json`; unknown UUIDs
fail instead of falling back to a default model. Spring's existing validation
checks the returned UUID, architecture, ordered labels and probabilities before
persisting results. No backend or frontend routing contract was changed.

The catalog path is configured using `NEUROANVESHA_MODEL_REGISTRY`. Each entry is
loaded through the unchanged restricted checkpoint loader with its SHA-256 pin.
Catalog identity/architecture must match the loaded artifact; invalid or duplicate
identities make the catalog unavailable. `/api/v1/model/status` keeps the default
EfficientNet status fields and adds a `models` list with readiness and identity
for each loaded model. Single-checkpoint configuration remains supported.

| Model | Active registry UUID | Registry version | Selected training epoch |
|---|---|---|---:|
| MobileNetV3-Small | ff693d39-2b06-46ef-8bfa-e39e643446ce | obj1-mnv3s-real-20261113-v3-serving-v1 | 7 |
| EfficientNet-B0 | f57ecac7-39a3-4508-80ea-c291be455f4e | obj1-efficientnet-b0-real-20261113-resume-v2-serving-v1 | 10 |
| ResNet18 | dc48f2ff-dbd1-4a54-b6f4-e703c5ef342e | obj1-resnet18-real-20261114-resume-v3-serving-v1 | 4 |

MobileNet and ResNet were registered using the existing `POST /api/v1/models` API,
whose default status is active. The existing EfficientNet row was reused. All
serving copies preserve exact trained tensor weights, RGB preprocessing and the
canonical class order: glioma, meningioma, pituitary_tumor, no_tumor.

Original MobileNet checkpoint:
`%USERPROFILE%\.codex\visualizations\2026\11\01\01a1984c-71e0-7e01-a030-c40052b47ca4\neuroanvesha\obj1-mobilenetv3-real-baseline-20261113-v3\obj1-mnv3s-real-20261113-v3-best.pt`.
Original EfficientNet and ResNet checkpoints remain in their existing
`%USERPROFILE%\NeuroAnvesha-Experiments\objective1\<architecture>_baseline` directories.
MobileNet's new serving copy is in `mobilenet_v3_small_baseline\serving` under
that experiment root. Exact serving paths/hashes are in `ai-service/configs/demo-serving.json`.

| Original | SHA-256 (unchanged) |
|---|---|
| MobileNet | 6975276453962f0fc307cc3b8932491bd1b0d0a355df84d810ebc5030a53ddfb |
| EfficientNet | 34d0e1b33aefd6c2622ddd104bbe4ad427061e219e9e3299192a52a0b5e8ab22 |
| ResNet | 5902eb4327d14fdf003614fcce70481186626d2966a0da2ecf28d0eedbea889b |

## Same-image application verification

The verifier uploaded one image and submitted one job per model through Vite's
`/api/v1/studies` and `/api/v1/classifications` proxy, then polled each result.
Sample `0c3c75b041df64970bf7` has manifest label **glioma**, split **validation**,
SHA-256 `22de11b9145b5d2af3f15728c9fb2bb4840859850344c0ee6850dbd520c61236`.
The approved manifest hash and image hash were verified, and no reserved-test row
had this image hash. The upstream directory named Testing does not determine the
approved manifest split. Only the selected validation image was decoded/used.

| Model | Prediction | Confidence | Glioma probability | Meningioma probability | Pituitary probability | No-tumor probability |
|---|---|---:|---:|---:|---:|---:|
| MobileNetV3-Small | glioma | 0.995584 | 0.9955839514732361 | 0.0043698023073375225 | 0.000046216453483793885 | 0.00000006780869910016918 |
| EfficientNet-B0 | glioma | 0.9990722 | 0.9990721940994263 | 0.0007714968523941934 | 0.00015578065358567983 | 0.00000047588275720045203 |
| ResNet18 | glioma | 0.9991462 | 0.9991462230682373 | 0.0006304974085651338 | 0.0002194630797021091 | 0.000003675665084301727 |

All jobs used study `63ef1e92-0f53-4b17-b1ce-a1bd6b87c3c8` and succeeded:

- MobileNet: `8cbb7ff1-2c91-43bb-8b5c-e627360b0548`
- EfficientNet: `e9608981-6603-46ab-ba6d-8f23355cca3e`
- ResNet: `40570e06-a052-47c0-b75c-3edb0d6c9297`

The raw report contains the actual model UUID on each persisted job, all scores,
client request/polling time and server job time. These app timings are separate
from the benchmark below. This is a functional check on one validation example,
not a new accuracy evaluation. Browser click interactions were not automated.

## Model-only CPU benchmark

Used the existing `ml.evaluation.benchmark_model` / `profile_inference` implementation,
extended to accept validated serving weights, nearest-rank p95 and Windows host
peak memory. Each model ran in a fresh process, sequentially (EfficientNet,
ResNet, then MobileNet); the FastAPI process was stopped throughout benchmarking
and restored afterward. There were no simultaneous model benchmark workers.

Identical conditions: CPU, batch 1, FP32 synthetic zero input `[1,3,224,224]`,
evaluation/inference mode, 10 warmups, 100 measured forwards, 10 PyTorch intra-op
threads and 1 inter-op thread. PyTorch 2.15.0+cpu, Python 3.13.12, Windows 11,
Intel64 Family 6 Model 186 Stepping 3. No dataset input was used for benchmarking.

| Model | Median forward ms | p95 forward ms | Process peak working set MiB | Parameters |
|---|---:|---:|---:|---:|
| MobileNetV3-Small | 88.73 | 179.80 | 311.49 | 1,521,956 |
| EfficientNet-B0 | 189.14 | 458.68 | 354.87 | 4,012,672 |
| ResNet18 | 231.52 | 423.87 | 459.84 | 11,178,564 |

Latency uses `time.perf_counter()` around the model forward only; image decoding,
normalization, HTTP, app queueing, checkpoint loading, warmup and result polling
are excluded. Batch 1 means batch latency equals per-image latency. p95 is the
95th sorted observation of 100. Desktop scheduling, frequency and synthetic-input
behavior affect these measurements; they are not an end-to-end speed guarantee.

Peak memory uses Windows `GetProcessMemoryInfo().PeakWorkingSetSize`, divided by
1,048,576 for MiB. It is the fresh worker's lifetime peak resident working set,
including Python/PyTorch imports, checkpoint loading, state serialization, warmup
and inference. It is **not** incremental activation/model-only memory, Python
tracemalloc, GPU memory, or combined app-stack memory. Each process exits before
the next model is benchmarked.

Raw reports (preserved external to Git):
`%USERPROFILE%\NeuroAnvesha-Experiments\objective1\cpu-benchmark-20261114-v1\`
contains `mobilenet_v3_small.json`, `efficientnet_b0.json`, `resnet18.json`, and
`app-validation.json`.

## Repeat

Daily startup checks the full serving catalog and the three matching registry rows:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File E:\NeuroAnvesha\start-dev.ps1
```

To repeat CPU measurements, first stop the app FastAPI process using its normal
launcher so it cannot run inference concurrently. Then, from `ai-service`, run
the following sequential loop with a new output directory:

```powershell
Set-Location E:\NeuroAnvesha\ai-service
$reportRoot = Join-Path $env:USERPROFILE ('NeuroAnvesha-Experiments\objective1\cpu-benchmark-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
$catalog = Get-Content -Raw configs\demo-serving.json | ConvertFrom-Json
foreach ($entry in $catalog.models) {
    $path = [Environment]::ExpandEnvironmentVariables($entry.checkpoint)
    .\.venv\Scripts\python.exe -m ml.evaluation.benchmark_model --model $entry.architecture --checkpoint $path --device cpu --batch-size 1 --warmup-iterations 10 --measurement-iterations 100 --threads 10 --interop-threads 1 --output "$reportRoot\$($entry.architecture).json"
    if ($LASTEXITCODE -ne 0) { throw "Benchmark failed: $($entry.architecture)" }
}
```

Restart with `start-dev.ps1`, then optionally repeat the validation app flow
(creates one upload and one job per model):

```powershell
.\.venv\Scripts\python.exe -m tools.verify_demo_models --manifest 'E:\BEProject\m57-manifest-seed-20261111-v1\nickparvar_kaggle_v2_provisional_seed20261111_m57_v1.csv' --output "$reportRoot\app-validation.json"
```

## Checks

22 API, restricted-loader/inference, catalog-routing and profiling tests passed.
Tests cover exact-UUID dispatch, unknown-UUID rejection, mismatched catalog
identity failing closed, and p95 reporting. Three real application jobs succeeded,
and `start-dev.ps1 -NoBrowser` reused the healthy full catalog after restart.
Original hashes were unchanged. No remaining serving blocker.
