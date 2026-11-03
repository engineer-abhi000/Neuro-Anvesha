# Product requirements and implementation status

## Purpose

NeuroAnvesha is a research prototype for reviewing brain MRI studies, managing scan metadata, requesting classifications, comparing model results, and tracking experiments. This document states intended behavior and distinguishes it from current implementation. Current code evidence is summarized in `system-architecture.md`; API paths and payloads are described in `api-contract.md`.

## Research objectives

The project retains these five research objectives:

1. **Lightweight brain tumor classification:** evaluate MobileNetV3, EfficientNet-B0, and ResNet18 for four-class MRI classification (glioma, meningioma, pituitary tumor, no tumor).
2. **Model optimization:** improve selected classifiers through transfer learning, fine-tuning, data augmentation, and controlled hyperparameter experiments, comparing performance and computational efficiency.
3. **Explainability:** use Grad-CAM or a suitable method to visualize regions influencing predictions.
4. **Tumor segmentation:** use U-Net or another suitable approach to localize, segment, and measure tumor regions.
5. **Longitudinal MRI monitoring:** compare scans over time and quantify changes in tumor size or other defined measurements.

The Python service currently supplies Objective 1 software infrastructure only. No real-data training, validated model result, explainability, segmentation, or longitudinal result is established by that code.

## User workflows

1. View database-backed dashboard summaries and recent analyses.
2. Register patients through the API and upload an MRI scan through the frontend; inspect scan metadata through the API. Patient-management and scan-detail pages are not currently present in the frontend.
3. Request a classification for a scan and model version, then follow the persisted analysis-job status and view a result only if a configured provider succeeds.
4. View model versions and any backend-persisted verified performance metrics.
5. Review and compare experiment records, with demo/unverified records distinguished from verified records.

The Spring API currently has no configured Python inference provider. Its default provider fails analysis jobs with `ANALYSIS_PROVIDER_UNAVAILABLE` and does not create predictions. Therefore, the upload-to-classification workflow does not yet produce model results.

## Functional requirements

- Keep navigation and shared framing in layout components; pages own route-specific presentation.
- Provide loading, empty, success, and actionable error states for API-backed views.
- Tie each classification to a study, model version, and unique run identifier; distinguish pending/running from succeeded/failed.
- Display a prediction only when the API returns a successful result. Do not fabricate scores or present output as a clinical diagnosis.
- Keep MRI bytes and direct identifiers out of URLs and browser persistence by default. Use opaque study identifiers and authorized API access when authorization is implemented.
- Identify dataset split and metric definitions in any published model-performance view.
- Support keyboard navigation, readable contrast, and responsive layouts; these remain quality requirements requiring accessibility verification.

## Quality and safety requirements

- Validate and normalize API responses at service boundaries. Current frontend validation is strongest for dashboard summary fields; other service responses are not comprehensively schema-validated.
- Keep transport details in services/hooks rather than page components.
- Use stable identifiers and timezone-aware timestamps.
- Do not expose the development API with real patient data until authentication, authorization, retention, audit policy, and secure storage are implemented and reviewed.
- Treat dataset rights, duplicate adjudication, patient independence, and the provisional split as research gates. A technically valid manifest is not approval for scientific use.

## Implementation status boundary

React/Vite pages, Spring Boot REST/JDBC services, PostgreSQL migration V1, and a FastAPI health/model-status service are implemented in the repository. The Python dataset pipeline, three torchvision architectures, synthetic-tested training/validation engine, and experiment/benchmark utilities are also present. Their presence does not prove production deployment, database operation in the current environment, real-data training, or validated research performance. Planned inference integration, authentication, explainability, segmentation, and longitudinal monitoring must remain labeled as planned until implemented and tested.
