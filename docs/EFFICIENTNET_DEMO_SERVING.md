# EfficientNet-B0 demo serving — verified 2026-11-14

The daily startup script now serves all three Objective 1 models using
`ai-service/configs/demo-serving.json`. See
[the three-model verification and CPU benchmark](OBJECTIVE_1_THREE_MODEL_DEMO_AND_CPU_BENCHMARK.md).
The manual single-checkpoint commands below remain the original EfficientNet-only workflow.

The existing backend registration API (`POST /api/v1/models`) generated UUID
`f57ecac7-39a3-4508-80ea-c291be455f4e`. Its row is active in the existing
`neuroanvesha_demo_test` database. Registration defaults to active; this repository
has no separate activation endpoint. Reuse this row rather than registering again.

The trainer writes format-version-1 weights and validation metadata, but no registry
UUID, and PyTorch's version metadata includes a `TorchVersion` object. The exporter
uses a source-hash pin and a scoped TorchVersion allowlist only during packaging.
It checks the actual registry row, writes plain JSON-compatible metadata and tensor
weights, then verifies with the unchanged `load_configured_model()` using normal
`weights_only=True`. It checks every weight for equality and rechecks the source hash.
It excludes optimizer/scheduler state, history and local dataset paths.

## Artifacts

- Original: `%USERPROFILE%\NeuroAnvesha-Experiments\objective1\efficientnet_b0_baseline\obj1-efficientnet-b0-real-20261113-resume-v2-best.pt`
- Original SHA-256: `34d0e1b33aefd6c2622ddd104bbe4ad427061e219e9e3299192a52a0b5e8ab22`
- Serving copy: same baseline directory, `serving\obj1-efficientnet-b0-real-20261113-resume-v2-serving-v1.pt`
- Serving SHA-256: `df810631be9def78ff531d16473258e90b154597c1558ca7ddb8b8e3369b7fd0`
- Class order: `glioma`, `meningioma`, `pituitary_tumor`, `no_tumor` (indices 0–3).
- Preprocessing preserved: existing EvaluationTransform, EXIF orientation, RGB,
  bilinear resize to 224×224, divide pixels by 255, mean/std `[0.5,0.5,0.5]`.
- Registry preprocessing version: `objective1-exif-rgb-bilinear224-mean0.5-std0.5-v1`.

## Repeat the demo

Daily startup from any directory:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File E:\NeuroAnvesha\start-dev.ps1
```

The launcher checks the installed `postgresql-x64-17` Windows service and queries
the exact local demo database/user. It tries the process credential or current
repository configuration first and prompts securely only on authentication failure.
It starts a stopped PostgreSQL service only if Windows permits the action;
otherwise it explains the required service action. Passwords are never printed or
saved. FastAPI must report the verified UUID/hash, CPU, class order and dimensions.
Spring Boot must list the matching active registry row. Vite must serve the React
entry page and proxy the same model registry before the default browser opens.
Incompatible listeners are reported as port conflicts and never killed.

Each background service prints its exact stdout/stderr paths under
`backend\var\dev-startup\<timestamp>-<launcher-PID>\`. Failures name the service
and show its log tail; already-started services remain running for inspection.
Use `-NoBrowser` to skip opening the browser or `-TimeoutSeconds 300` for slow
startup. No installation, export, registration or database reset is performed.

Verified on 2026-11-14: cold start of FastAPI, Spring Boot and Vite passed and
invoked the default browser; subsequent runs reused all healthy services. An older
FastAPI status API was rejected as a conflict without termination. PostgreSQL was
already running, so the stopped-service/permission branch was not exercised.
The 19 API/inference regression tests passed. End-to-end proxy analysis
`ba25a5e9-2eee-4d31-a27d-db50857b4dc0` succeeded with the same glioma prediction.
Cold-start logs: `backend\var\dev-startup\20261114-201701-12292\`.

Services were left running on 8000, 8080 and 5173. Do not start a second process on
an occupied port. To start again after stopping the current services, run the
following in three separate PowerShell terminals.

FastAPI:

```powershell
Set-Location E:\NeuroAnvesha\ai-service
$env:NEUROANVESHA_MODEL_CHECKPOINT = Join-Path $env:USERPROFILE 'NeuroAnvesha-Experiments\objective1\efficientnet_b0_baseline\serving\obj1-efficientnet-b0-real-20261113-resume-v2-serving-v1.pt'
$env:NEUROANVESHA_MODEL_CHECKPOINT_SHA256 = 'df810631be9def78ff531d16473258e90b154597c1558ca7ddb8b8e3369b7fd0'
$env:NEUROANVESHA_MODEL_DEVICE = 'cpu'
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Backend (reuse existing local database credentials; no database reset):

```powershell
Set-Location E:\NeuroAnvesha\backend
$env:DATABASE_URL = 'jdbc:postgresql://localhost:5432/neuroanvesha_demo_test'
$env:DATABASE_USERNAME = 'neuro'
# Preserve the existing credential configuration or inject DATABASE_PASSWORD securely.
$env:AI_SERVICE_BASE_URL = 'http://127.0.0.1:8000'
$env:MRI_STORAGE_ROOT = 'E:\NeuroAnvesha\backend\var\mri'
$env:FRONTEND_ORIGIN = 'http://127.0.0.1:5173'
mvn.cmd -o spring-boot:run
```

Frontend:

```powershell
Set-Location E:\NeuroAnvesha\frontend
npm.cmd run dev -- --host 127.0.0.1 --port 5173 --strictPort
```

Open `http://127.0.0.1:5173/`. Select **EfficientNet-B0 Objective 1** for classification.
The approved validation demo image can be selected without opening any reserved test image:

```powershell
$manifest = 'E:\BEProject\m57-manifest-seed-20261111-v1\nickparvar_kaggle_v2_provisional_seed20261111_m57_v1.csv'
if ((Get-FileHash $manifest).Hash.ToLowerInvariant() -ne 'e508dcd8b329473073a63e276d0a000e9a0582b18571291a0c776fb4f04183ac') { throw 'Manifest changed' }
$rows = Import-Csv $manifest
$sample = $rows | Where-Object sample_id -eq '0c3c75b041df64970bf7'
if ($sample.split -ne 'validation') { throw 'Expected validation sample' }
if ($rows | Where-Object { $_.split -eq 'test' -and $_.file_sha256 -eq $sample.file_sha256 }) { throw 'Image also present in reserved test split' }
if ((Get-FileHash -LiteralPath $sample.image_path).Hash.ToLowerInvariant() -ne $sample.file_sha256) { throw 'Image changed' }
$sample.image_path
```

Repeat the application's analysis API flow through the frontend proxy, reusing the
already uploaded validation study (creates a new analysis record):

```powershell
Invoke-RestMethod http://127.0.0.1:8000/api/v1/model/status
Invoke-RestMethod http://127.0.0.1:5173/api/v1/models
$body = @{studyId='051af667-8e43-4c19-b628-78a19eaa6515';modelVersionId='f57ecac7-39a3-4508-80ea-c291be455f4e'} | ConvertTo-Json
$run = Invoke-RestMethod http://127.0.0.1:5173/api/v1/classifications -Method Post -ContentType application/json -Body $body
$deadline = (Get-Date).AddSeconds(65)
do {
    Start-Sleep -Milliseconds 500
    $run = Invoke-RestMethod "http://127.0.0.1:5173/api/v1/classifications/$($run.runId)"
} while ($run.status -in @('queued','running') -and (Get-Date) -lt $deadline)
$run | ConvertTo-Json -Depth 6
if ($run.status -ne 'succeeded') { throw 'Analysis did not succeed' }
```

## Export command used

This was executed once from `ai-service`. The exporter refuses to overwrite an
existing file. For another export choose a new serving path and first register a
matching new backend row, then use its returned UUID.

```powershell
.\.venv\Scripts\python.exe -m tools.export_serving_checkpoint --source 'C:\Users\Abhishek Chaudhari\NeuroAnvesha-Experiments\objective1\efficientnet_b0_baseline\obj1-efficientnet-b0-real-20261113-resume-v2-best.pt' --source-sha256 34d0e1b33aefd6c2622ddd104bbe4ad427061e219e9e3299192a52a0b5e8ab22 --output 'C:\Users\Abhishek Chaudhari\NeuroAnvesha-Experiments\objective1\efficientnet_b0_baseline\serving\obj1-efficientnet-b0-real-20261113-resume-v2-serving-v1.pt' --model-version-id f57ecac7-39a3-4508-80ea-c291be455f4e
```

## Verification evidence

- Normal loader and strict weight matching passed, source hash unchanged.
- FastAPI: `loaded=true`, `inference_available=true`, `efficientnet_b0`, CPU.
- Backend registry lists the UUID with `status=active`; Vite proxy lists it too.
- Upload used sample `0c3c75b041df64970bf7` from manifest **validation** (the
  upstream folder is named Testing; the approved manifest assignment is validation).
  Sample SHA-256: `22de11b9145b5d2af3f15728c9fb2bb4840859850344c0ee6850dbd520c61236`.
- Successful analysis `49034634-b063-488e-89fe-b3573e7c66f9` returned `glioma`,
  confidence `0.9990722`, ordered four-class scores and matching model UUID.
- Repeating classification and polling through the Vite proxy succeeded as run
  `fae290f4-a594-438a-be94-92e3c1ff0fc9` with the same prediction.
- Existing inference regression suite: `python -m unittest tests.test_inference -q`,
  17 tests passed. Serving loader and validation code were not changed.
- Initial analysis `29a8a21a-da00-45d6-8297-cde36652c12f` failed because the old
  backend provider was unconfigured. Backend restart with the URL resolved it.
- No retraining, original checkpoint edits, test-split evaluation or loader validation bypass.
- No remaining inference blocker. Browser interactions were not automated; the
  application's upload/classification/polling APIs and frontend proxy were checked.
