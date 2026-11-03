# NeuroAnvesha API

Spring Boot 3.5 / Java 17 REST API with PostgreSQL, Flyway migrations, and local file storage for MRI uploads.

## Start locally

Requirements: Java 17+, Maven 3.6+, and Docker Compose.

```powershell
docker compose -f compose.yaml up -d --wait
$env:JAVA_HOME = 'C:\Program Files\Java\jdk-17'
mvn spring-boot:run
```

The API base is `http://localhost:8080/api/v1`. The schema is created by Flyway on startup. The configured database credentials are for local development only. Set `DATABASE_URL`, `DATABASE_USERNAME`, `DATABASE_PASSWORD`, `MRI_STORAGE_ROOT`, and `FRONTEND_ORIGIN` for another environment.

## API surface

- `POST/GET /api/v1/patients`, `GET /api/v1/patients/{id}`
- `POST/GET /api/v1/scans`; `POST/GET /api/v1/studies` are aliases used by the current frontend
- `POST /api/v1/analyses`, `GET /api/v1/analyses/{id}`; `/classifications` is a frontend compatibility alias
- `POST/GET /api/v1/models`, `GET /api/v1/models/{id}/performance`
- `POST/GET /api/v1/experiments`, `GET /api/v1/experiments/{id}`
- `GET /api/v1/dashboard/summary`

Request and response fields are described in `../docs/api-contract.md`. Errors use `{ "error": { "code", "message", "requestId", "timestamp" } }` and never expose stack traces.

## MRI storage and inference boundary

MRI binary contents are stored under `MRI_STORAGE_ROOT`; PostgreSQL contains only an opaque generated storage key and metadata. Uploads are limited to 100 MB and checked for JPEG, PNG, or DICOM signatures. Do not mount this storage directory as a public web directory.

Analysis jobs persist status transitions and prediction records. The repository contains a shared Python AI service and model-building/training code, but no trained checkpoint or connected inference provider. Until an `AnalysisProvider` implementation is wired to a configured model-serving path, jobs finish with `ANALYSIS_PROVIDER_UNAVAILABLE`; the API deliberately does not fabricate predictions. Authentication and patient-level authorization are also not implemented yet, so this service is for local development only and must not be exposed with real patient data.

## Tests

Run the normal unit and MVC suite with `mvn test`. These tests do not establish database connectivity.

`PostgresPersistenceIntegrationTest` runs against a real PostgreSQL database only when `TEST_DATABASE_URL` is set. Provide `TEST_DATABASE_USERNAME` and `TEST_DATABASE_PASSWORD` as environment variables too. Point them at an empty, disposable database: the integration test starts the application, applies Flyway V1, and persists synthetic-only fixtures. It checks schema constraints, patient/model/experiment/metric persistence, MRI bytes and metadata, upload validation and size errors, analysis failure without a prediction, and dashboard aggregates. The test uses a 1 MiB multipart limit to exercise 413 behavior without a 100 MiB fixture.

Example PowerShell setup for an isolated local PostgreSQL database:

```powershell
docker compose -f compose.yaml up -d --wait
$env:TEST_DATABASE_URL = 'jdbc:postgresql://localhost:5432/neuroanvesha'
$env:TEST_DATABASE_USERNAME = Read-Host 'Disposable PostgreSQL username'
$securePassword = Read-Host 'Disposable PostgreSQL password' -AsSecureString
$env:TEST_DATABASE_PASSWORD = [Net.NetworkCredential]::new('', $securePassword).Password
mvn test
Remove-Item Env:TEST_DATABASE_URL, Env:TEST_DATABASE_USERNAME, Env:TEST_DATABASE_PASSWORD
```

Use a fresh database/volume for the first run if you need evidence that migration V1 applies to a clean database. Without `TEST_DATABASE_URL`, JUnit skips the PostgreSQL integration test; mocked MVC test results must not be described as database verification. No Testcontainers dependency is configured: these tests target an explicitly provisioned real PostgreSQL instance, which also works in environments without Docker.
