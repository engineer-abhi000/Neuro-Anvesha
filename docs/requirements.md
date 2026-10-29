# Product requirements

## Purpose

NeuroAnvesha is a frontend for reviewing brain MRI studies, running or viewing model classifications, comparing model performance, and tracking experiments. The current repository contains the frontend scaffold only; backend behavior described here is the intended contract, not a claim that an API already exists.

## User workflows

1. View a dashboard of recent studies, classification activity, and model summaries.
2. Select or upload an MRI study, inspect its metadata and available image series, and request classification.
3. Follow classification status and review the final label, confidence, and any class-level scores.
4. Inspect model-level evaluation metrics and compare experiments.
5. Open an experiment and review its dataset reference, model/version, configuration, metrics, and reproducibility metadata.

## Functional requirements

- Keep navigation and shared page framing in layout components; pages own route-specific presentation.
- Provide loading, empty, success, and actionable error states for every API-backed view.
- A classification must be tied to a study, model version, and unique result/run identifier.
- Distinguish a pending/running classification from a completed result. Never present a partial response as a final prediction.
- Display the predicted class and confidence with clear labels, and show when scores are unavailable. Do not infer a diagnosis from model output.
- Keep MRI image bytes and sensitive patient identifiers out of URLs, logs, and browser persistence by default. Use opaque study IDs and authorized API access.
- Make model performance and experiment views identify the dataset split and metric definitions used.
- Support keyboard navigation, readable contrast, and responsive layouts.

## Quality requirements

- Validate API responses at the service boundary and normalize errors for the UI.
- Keep UI components independent of transport details; pages call hooks/services rather than issuing ad hoc requests.
- Use explicit timestamps with timezone information and stable identifiers.
- Treat authorization, retention, audit logging, and clinical validation as backend/deployment responsibilities that must be settled before production use.

## Out of scope for this scaffold

The repository currently has no backend, authentication, image viewer, model runtime, or data store. Those are integration points to implement; mock data must be identified as mock and must not be described as a real classification.
