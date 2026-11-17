# NeuroAnvesha Frontend

React and Vite application. Run `npm install` then `npm run dev` from this directory.

The Dashboard reads `GET /dashboard/summary` through the shared API client. Set `VITE_API_BASE_URL` to the API root when it differs from `/api/v1`. The backend endpoint is described in `../docs/api-contract.md`; without a reachable API the page shows an error and does not display sample statistics.

## MRI analysis workflow

The MRI Analysis page uses the existing Spring API contract: multipart `POST /studies` with `file`, `modality`, and optional `scanDate`; `GET /models`; JSON `POST /classifications` with `{ "studyId", "modelVersionId" }`; and `GET /classifications/{runId}` for status and result. The Vite `/api` proxy targets `http://localhost:8080`, and the default API prefix is `/api/v1`.

Only model rows whose API `status` is exactly `active` are offered. This matches the backend analysis-creation query; the frontend does not infer eligibility from model name or architecture. If the model list fails, use its retry control. If there are no active models, analysis submission remains disabled.

This inference workflow accepts JPEG/JPG and PNG only. DICOM may be accepted for backend storage, but current inference does not decode it; the page rejects it before upload and explains this limit. Browser-reported MIME must match the extension when present, except `application/octet-stream` or an empty MIME, where a supported extension is allowed. The backend remains responsible for validating image content.

If scan upload succeeds but job creation fails, the page retains the returned scan ID and offers a job retry that reuses that scan instead of uploading the file again. Starting a new upload is an explicit separate action. Duplicate form submissions are suppressed while a request is in flight.

The classification-results page polls only the backend's `queued` and `running` states. `succeeded` and `failed` are terminal. Polls are serialized, stop after five minutes, and retry transient network/HTTP failures up to three times with 1/2/4-second backoff. A permanent application response stops automatic retries. Reconnect and timeout states do not convert an unknown outcome into a failed analysis; the user can manually refresh the status. Requests are aborted and stale responses ignored when the run ID changes or the page unmounts.

Successful result details are read only from the backend `result` object and require a valid predicted class, confidence in the 0–1 range, and class scores. Incomplete or malformed data is shown as unavailable; values are not filled in. Job failure messages use the backend's existing `ANALYSIS_UNSUPPORTED_INPUT`, `ANALYSIS_PROVIDER_UNAVAILABLE`, `ANALYSIS_MODEL_IDENTITY_MISMATCH`, and `ANALYSIS_FAILED` codes when present, while preserving the supplied server message. Dashboard analysis rows link to the existing results route only when `runId` is a UUID. MRI Analysis shows live job status after submission and provides a manual status refresh; the existing retry after upload failure continues to reuse the uploaded scan.

## Frontend checks

The project has no installed frontend test framework. The focused workflow tests use Node's built-in test runner and add no package dependencies:

```powershell
npm test
npm run build
```

These tests cover eligibility filtering, empty results, retryable model loading, file validation, duplicate-submit gating, upload-success/job-creation-failure recovery, result/error presentation logic, valid dashboard navigation targets, polling states, retries, manual refresh after retry exhaustion, timeout, cancellation, and serialized requests. They test workflow and presentation helpers rather than rendering React pages in a browser; manual UI verification remains useful after API services are running.
