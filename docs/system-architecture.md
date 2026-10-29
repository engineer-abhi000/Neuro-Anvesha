# System architecture

## Current state

The repository provides a frontend directory scaffold. The architecture below defines intended boundaries for connecting a backend; it does not imply that the backend services are implemented.

## Application layers

- **Pages** (`frontend/src/pages/`): Dashboard, MRI analysis, classification results, model performance, and experiments. Compose page-specific views and route parameters.
- **Layouts** (`frontend/src/layouts/`): Shared application shell, navigation, and page frame.
- **Components** (`frontend/src/components/`): Reusable presentational elements such as status badges, metric cards, tables, and image controls.
- **Hooks** (`frontend/src/hooks/`): UI-facing query/mutation state (loading, data, errors, refresh, submit). Hooks call services and avoid embedding transport details in pages.
- **Services** (`frontend/src/services/`): HTTP/API boundary. `api.js` owns the shared request behavior (base URL, headers, JSON parsing, and normalized errors); domain service modules should own endpoint operations for studies, classifications, models, and experiments as those features are implemented.
- **Types** (`frontend/src/types/`): Shared schemas/types for studies, classification jobs/results, model metrics, experiments, and API errors. These define shapes, not data storage.
- **Backend** (to be implemented): Authentication/authorization, study metadata and image access, classification orchestration, model registry/metrics, and experiment records. Persistent data ownership belongs here, not in the browser UI.

## Service responsibilities and data ownership

| Service/boundary | Responsibility | Data it owns |
| --- | --- | --- |
| Frontend API client | Send requests, attach authorized context, parse responses, normalize transport errors | No durable domain data; only request configuration |
| Study service (planned) | List/read studies and request authorized image resources | Backend owns study metadata and image references/bytes |
| Classification service (planned) | Start a run and retrieve its status/result | Backend owns run lifecycle, model execution record, and immutable result |
| Model service (planned) | List model versions and retrieve evaluation summaries | Backend/model registry owns model metadata and published metrics |
| Experiment service (planned) | List/read experiment records and compare runs | Backend owns experiment configuration, dataset references, and reported metrics |
| Frontend hooks/cache | Keep server responses for the current UI session and coordinate refresh | Ephemeral cache only; backend remains source of truth |

## Classification result flow

1. The MRI Analysis page obtains a study through the study service and displays permitted metadata/image content.
2. The user chooses an available model version and requests classification. A hook calls the classification service with the opaque study ID and model version ID.
3. The API returns a run ID and status. The UI shows a pending/running state and checks status using the run ID (polling or a future push channel).
4. The backend validates access, resolves the study and model version, executes the model, and persists the run and result. The backend is authoritative for status and scores.
5. When complete, the service returns a result associated with that same run and study. The hook updates its session cache; the UI navigates to or renders Classification Results.
6. Results and dashboard summaries are fetched from the backend by stable IDs. The UI does not synthesize prediction values or treat cached values as newer than server state.

## Failure and security boundaries

The API client should distinguish HTTP/API errors from network failures and expose a safe, normalized message. The backend enforces permissions on every study, image, run, model, and experiment request. The frontend should avoid placing sensitive data in query strings and should clear user-scoped cache on sign-out.
