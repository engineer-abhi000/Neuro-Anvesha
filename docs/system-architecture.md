# System architecture and implementation status

## Current repository state

The repository contains a React/Vite frontend, Spring Boot REST backend, PostgreSQL/Flyway schema, and a separate FastAPI/PyTorch AI service. Source presence and synthetic tests establish implementation evidence; they do not establish a production deployment, live database state, real-data training, or clinically validated behavior.

## Implemented components

- **Frontend** (`frontend/src/`): routed dashboard, MRI upload/analysis form, classification-run status/result view, model-performance view, and experiment list/comparison. Shared API transport lives in `services/api.js`; domain requests are in `researchService.js` and `dashboardService.js`; hooks handle dashboard and run-status loading. The UI has no patient-management or scan-detail route. It submits the upload and analysis request to the Spring API, but receives no real inference until a provider is configured.
- **Backend** (`backend/src/main/java/`): Spring Boot controllers and JDBC services for patients, scans/studies, asynchronous analysis jobs, models, experiments, and dashboard summaries. `MriStorageService` validates JPEG/PNG/DICOM signatures and stores bytes under the configured local storage root. `ApiExceptionHandler` returns normalized error envelopes, and `RequestIdFilter` assigns/returns request IDs. Data access is JDBC; no JPA entity/repository layer is present.
- **Database** (`backend/src/main/resources/db/migration/V1__initial_schema.sql`): Flyway V1 creates patient, scan, model-version, analysis-job, prediction, experiment, and metric tables with foreign keys, uniqueness/check constraints, and indexes. The code includes a PostgreSQL integration test guarded by `TEST_DATABASE_URL`; its execution and the live database state have not been established by this document.
- **AI service** (`ai-service/`): FastAPI exposes `GET /health` and `GET /api/v1/model/status`. Model status states inference is unavailable when weights are not configured. The `ml/` package contains the manifest/data pipeline, deterministic evaluation preprocessing, three torchvision model builders, training/validation engine, metrics, checkpoint utilities, experiment runner, benchmark and comparison utilities. Synthetic tests cover these modules. No prediction endpoint or Spring `AnalysisProvider` integration exists.
- **Dataset and audit tooling** (`tools/dataset_audit/`): inventory, duplicate-risk, provisional split, and human-review utilities operate separately from the app database. Real data, manifest, review decisions, and generated reports are intended to remain external to Git.

## Current request and data flow

1. The frontend posts an MRI file to `/api/v1/studies` (an alias for `/scans`).
2. The backend validates the file signature, writes it to controlled local storage, and stores scan metadata and a storage key in PostgreSQL.
3. The frontend may request a classification using the scan ID and a registered model-version ID.
4. The backend persists an asynchronous analysis job. Its default `UnconfiguredAnalysisProvider` raises `ANALYSIS_PROVIDER_UNAVAILABLE`; the worker records a failed status and does not create a prediction.
5. The frontend polls run status while it is queued/running and displays a result only for a successful API response.

No endpoint currently serves MRI bytes to the frontend, and no Python inference call is wired into this flow.

## Intended boundaries and remaining work

- Backend owns patient/scan metadata, storage references, analysis-job state, model registry entries, and persisted experiment/evaluation records.
- Frontend services call the Spring API; React state is ephemeral. It does not synthesize prediction values.
- The Python AI service owns data validation and the Objective 1 experiment pipeline. Future inference integration requires a defined model-loading/provider interface and safe handling of checkpoint references.
- Authentication and authorization are not implemented. Dashboard data is workspace/database-wide. Do not expose this development system with real patient data until access control, audit, retention, and secure-storage requirements are implemented and reviewed.
- Objectives 3–5 (explainability, segmentation, and longitudinal monitoring) remain research objectives, not current modules.

## Evidence and verification boundary

The AI-service synthetic suite has passed in the current local Python environment. Dataset-audit tests have a Windows temporary-directory access failure recorded in the project tracker. Backend MVC tests and the opt-in PostgreSQL integration test, frontend build, runtime integration, and deployment have not been verified by this architecture note. See `PROJECT_PROGRESS_TRACKER.md` for dated evidence and open gates.
