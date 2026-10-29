CREATE TABLE patients (
    id UUID PRIMARY KEY,
    patient_identifier VARCHAR(64) NOT NULL UNIQUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE model_versions (
    id UUID PRIMARY KEY,
    name VARCHAR(120) NOT NULL,
    version VARCHAR(80) NOT NULL,
    architecture VARCHAR(120) NOT NULL,
    checkpoint_reference VARCHAR(512) NOT NULL,
    preprocessing_version VARCHAR(120) NOT NULL,
    class_mapping JSONB NOT NULL,
    status VARCHAR(24) NOT NULL DEFAULT 'active',
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT uq_model_versions_name_version UNIQUE (name, version)
);

CREATE TABLE mri_scans (
    id UUID PRIMARY KEY,
    patient_id UUID REFERENCES patients(id) ON DELETE RESTRICT,
    original_filename VARCHAR(255) NOT NULL,
    modality VARCHAR(32) NOT NULL,
    scan_date DATE,
    mime_type VARCHAR(100) NOT NULL,
    storage_key VARCHAR(80) NOT NULL UNIQUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX ix_mri_scans_patient_created ON mri_scans(patient_id, created_at DESC);

CREATE TABLE analysis_jobs (
    id UUID PRIMARY KEY,
    scan_id UUID NOT NULL REFERENCES mri_scans(id) ON DELETE RESTRICT,
    model_version_id UUID NOT NULL REFERENCES model_versions(id) ON DELETE RESTRICT,
    status VARCHAR(24) NOT NULL CHECK (status IN ('queued','running','succeeded','failed')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    started_at TIMESTAMPTZ,
    completed_at TIMESTAMPTZ,
    error_code VARCHAR(64),
    error_message VARCHAR(500)
);
CREATE INDEX ix_analysis_jobs_created ON analysis_jobs(created_at DESC);

CREATE TABLE predictions (
    id UUID PRIMARY KEY,
    analysis_job_id UUID NOT NULL UNIQUE REFERENCES analysis_jobs(id) ON DELETE CASCADE,
    predicted_class VARCHAR(120) NOT NULL,
    confidence NUMERIC(8,7) NOT NULL CHECK (confidence >= 0 AND confidence <= 1),
    class_probabilities JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE experiments (
    id UUID PRIMARY KEY,
    name VARCHAR(180) NOT NULL,
    status VARCHAR(24) NOT NULL CHECK (status IN ('running','completed','failed')),
    model_version_id UUID REFERENCES model_versions(id) ON DELETE RESTRICT,
    dataset_reference VARCHAR(512) NOT NULL,
    result_type VARCHAR(24) NOT NULL CHECK (result_type IN ('demo','verified')),
    training_configuration JSONB NOT NULL DEFAULT '{}'::jsonb,
    hardware_details JSONB NOT NULL DEFAULT '{}'::jsonb,
    benchmark_details JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    completed_at TIMESTAMPTZ
);
CREATE INDEX ix_experiments_created ON experiments(created_at DESC);

CREATE TABLE experiment_metrics (
    id UUID PRIMARY KEY,
    experiment_id UUID NOT NULL REFERENCES experiments(id) ON DELETE CASCADE,
    metric_name VARCHAR(120) NOT NULL,
    metric_value NUMERIC(18,8) NOT NULL,
    metric_unit VARCHAR(32) NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT uq_experiment_metric UNIQUE (experiment_id, metric_name)
);
