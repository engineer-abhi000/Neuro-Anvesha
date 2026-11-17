import { useCallback, useEffect, useRef, useState } from 'react';
import { LoadState, Notice, PageHeader, Panel } from '../../components/common/UI.jsx';
import { validateMriFile } from '../../services/validation.js';
import { getModels, startClassification, uploadMri } from '../../services/researchService.js';
import { AnalysisJobCreationError, createInFlightGate, isEligibleModelSelection, loadEligibleModels, submitAnalysis } from '../../services/analysisWorkflow.js';
import { useClassification } from '../../hooks/useClassification.js';
import { analysisResultsPath, analysisStatusMessage, describeAnalysisFailure, isValidAnalysisRunId } from '../../services/analysisPresentation.js';

export default function MRIAnalysis() {
  const [file, setFile] = useState(null);
  const [modality, setModality] = useState('MRI');
  const [scanDate, setScanDate] = useState('');
  const [modelId, setModelId] = useState('');
  const [models, setModels] = useState([]);
  const [modelsLoading, setModelsLoading] = useState(true);
  const [modelLoadError, setModelLoadError] = useState('');
  const [submissionError, setSubmissionError] = useState('');
  const [step, setStep] = useState('idle');
  const [uploadedScanId, setUploadedScanId] = useState('');
  const [runId, setRunId] = useState('');
  const [dragging, setDragging] = useState(false);
  const [fileInputKey, setFileInputKey] = useState(0);
  const submissionGate = useRef(createInFlightGate());
  const validRunId = isValidAnalysisRunId(runId);
  const resultsPath = analysisResultsPath(runId);
  const classification = useClassification(validRunId ? runId : '');

  const loadModels = useCallback(async () => {
    setModelsLoading(true);
    setModelLoadError('');
    try {
      const eligible = await loadEligibleModels(getModels);
      setModels(eligible);
      setModelId((current) => eligible.some((model) => model.id === current) ? current : eligible[0]?.id || '');
    } catch (error) {
      setModels([]);
      setModelId('');
      setModelLoadError(error.message || 'Could not load available model versions.');
    } finally {
      setModelsLoading(false);
    }
  }, []);

  useEffect(() => { void loadModels(); }, [loadModels]);

  const onFile = (candidate) => {
    const validation = validateMriFile(candidate);
    setSubmissionError(validation);
    setFile(validation ? null : candidate || null);
  };

  const resetForNewUpload = () => {
    setFile(null);
    setFileInputKey((key) => key + 1);
    setUploadedScanId('');
    setRunId('');
    setSubmissionError('');
    setStep('idle');
  };

  const submit = (event) => {
    event.preventDefault();
    void submissionGate.current.run(async () => {
      if (!uploadedScanId) {
        const validation = validateMriFile(file);
        if (validation) { setSubmissionError(validation); return; }
      }
      if (!isEligibleModelSelection(models, modelId)) {
        setSubmissionError('Select an active model version before starting analysis.');
        return;
      }

      setSubmissionError('');
      setRunId('');
      setStep(uploadedScanId ? 'classifying' : 'uploading');
      try {
        const result = await submitAnalysis({
          file,
          uploadedScanId,
          details: { modality, scanDate },
          modelVersionId: modelId,
          upload: uploadMri,
          createJob: startClassification,
        });
        setUploadedScanId(result.scanId);
        setRunId(result.runId);
        setStep('submitted');
      } catch (error) {
        setStep('idle');
        if (error instanceof AnalysisJobCreationError) {
          setUploadedScanId(error.scanId);
          setSubmissionError(`The scan was uploaded, but analysis was not started. ${error.message} You can retry analysis for this uploaded scan without uploading it again.`);
        } else {
          setSubmissionError(error.message || 'The scan upload could not be completed.');
        }
      }
    });
  };

  const busy = step === 'uploading' || step === 'classifying';
  const selectedModelIsEligible = isEligibleModelSelection(models, modelId);
  const canSubmit = !busy && !modelsLoading && selectedModelIsEligible && (Boolean(uploadedScanId) || Boolean(file)) && !runId;

  return <section className="dashboard-page">
    <PageHeader eyebrow="IMAGE WORKFLOW" title="MRI Analysis" description="Upload a JPEG or PNG scan and submit it to an active model version." />
    {submissionError && <Notice tone="error">{submissionError}</Notice>}
    {runId && <Notice tone={classification.status === 'failed' || classification.status === 'error' ? 'error' : classification.status === 'succeeded' ? 'success' : 'info'}>Analysis {classification.status === 'succeeded' ? 'completed' : classification.status === 'failed' ? 'failed' : 'submitted'}. Run ID: <strong>{runId}</strong>. {resultsPath ? <a href={resultsPath}>View status and result</a> : 'The service returned an invalid run ID, so a results link is unavailable.'}</Notice>}
    {uploadedScanId && !runId && step === 'idle' && <Notice tone="info">Uploaded scan ID: <strong>{uploadedScanId}</strong>. Retrying analysis will reuse this scan.</Notice>}

    <div className="workflow-grid">
      <Panel title="Scan details" description="Inference accepts JPEG and PNG raster images. DICOM may be stored by the API, but is not supported for inference.">
        <form className="workflow-form" onSubmit={submit}>
          <label className={`dropzone${dragging ? ' dragging' : ''}`} onDragOver={(e) => { e.preventDefault(); setDragging(true); }} onDragLeave={() => setDragging(false)} onDrop={(e) => { e.preventDefault(); setDragging(false); if (!uploadedScanId && !busy) onFile(e.dataTransfer.files?.[0]); }}>
            <input key={fileInputKey} type="file" accept=".jpg,.jpeg,.png,image/jpeg,image/png" disabled={busy || Boolean(uploadedScanId) || Boolean(runId)} onChange={(e) => onFile(e.target.files?.[0])} />
            <span className="drop-icon" aria-hidden="true">⇧</span>
            <strong>{file ? file.name : uploadedScanId ? 'Scan uploaded' : 'Drop a JPEG or PNG MRI scan here'}</strong>
            <span>{file ? `${(file.size / (1024 * 1024)).toFixed(1)} MB · Ready to upload` : uploadedScanId ? 'This scan will be reused for analysis retry.' : 'or choose a .jpg, .jpeg, or .png file'}</span>
            <span className="button button-secondary">Browse files</span>
          </label>
          <div className="form-grid">
            <label>Modality<select value={modality} onChange={(e) => setModality(e.target.value)} disabled={busy || Boolean(runId)}><option value="MRI">MRI</option><option value="T1">T1-weighted</option><option value="T2">T2-weighted</option><option value="FLAIR">FLAIR</option></select></label>
            <label>Scan date <input type="date" value={scanDate} onChange={(e) => setScanDate(e.target.value)} disabled={busy || Boolean(uploadedScanId) || Boolean(runId)} /></label>
            <label className="form-wide">Active model version
              {modelsLoading ? <span className="inline-loading">Loading active models…</span> : modelLoadError ? <span className="inline-loading">Model list unavailable.</span> : models.length === 0 ? <span className="inline-loading">No active model versions are available.</span> : <select value={modelId} onChange={(e) => setModelId(e.target.value)} disabled={busy || Boolean(runId)}>
                <option value="">Select an active model</option>
                {models.map((model) => <option key={model.id} value={model.id}>{model.name} · {model.version}</option>)}
              </select>}
            </label>
          </div>
          {modelLoadError && <Notice tone="error">{modelLoadError} <button className="text-button" type="button" onClick={() => void loadModels()} disabled={modelsLoading}>Retry model list</button></Notice>}
          {!modelsLoading && !modelLoadError && models.length === 0 && <Notice tone="info">No active model versions are eligible for analysis. Try reloading the list after an active version is configured. <button className="text-button" type="button" onClick={() => void loadModels()} disabled={modelsLoading}>Reload models</button></Notice>}
          <button className="button button-primary" type="submit" disabled={!canSubmit}>
            {step === 'uploading' ? 'Uploading scan…' : step === 'classifying' ? 'Starting analysis…' : uploadedScanId && !runId ? 'Retry analysis for uploaded scan' : runId ? 'Analysis submitted' : 'Upload and analyze'}
          </button>
          {(uploadedScanId || runId) && !busy && <button className="button button-secondary" type="button" onClick={resetForNewUpload}>Start a new upload</button>}
        </form>
      </Panel>
      <Panel title="Analysis status" description="The analysis job is processed asynchronously by the configured API.">
        {busy ? <LoadState label={step === 'uploading' ? 'Uploading MRI scan…' : 'Creating analysis job…'} /> : runId ? <div className="status-summary">
          <span className="status-large" aria-hidden="true">{classification.status === 'succeeded' ? '✓' : classification.status === 'failed' || classification.status === 'error' ? '!' : '◷'}</span>
          <h3>{classification.status === 'queued' || classification.status === 'running' ? analysisStatusMessage(classification.data?.status || classification.status) : classification.status === 'succeeded' ? 'Analysis completed' : classification.status === 'failed' ? describeAnalysisFailure(classification.data?.error).title : classification.status === 'reconnecting' ? 'Temporarily reconnecting' : classification.status === 'timed_out' ? 'Status check timed out' : classification.status === 'error' ? 'Status unavailable' : 'Checking analysis status'}</h3>
          <p>Run <code>{runId}</code>{classification.data?.status ? ` · Job status: ${classification.data.status}` : ''}</p>
          {classification.status === 'failed' && <Notice tone="error">{describeAnalysisFailure(classification.data?.error).message}{describeAnalysisFailure(classification.data?.error).code && <> (Code: {describeAnalysisFailure(classification.data?.error).code})</>}</Notice>}
          {['reconnecting', 'timed_out', 'error'].includes(classification.status) && <Notice tone={classification.status === 'reconnecting' ? 'info' : 'error'}>{classification.status === 'reconnecting' ? 'A temporary network interruption occurred. The analysis job has not been marked failed.' : classification.status === 'timed_out' ? 'Status checking timed out. The job may still be processing.' : `The analysis outcome is unknown. ${classification.error || ''}`} <button className="text-button" type="button" onClick={classification.refresh}>Check status again</button></Notice>}
          {classification.status === 'queued' || classification.status === 'running' ? <p>Status updates automatically while the job is active. <button className="text-button" type="button" onClick={classification.refresh}>Refresh status</button></p> : null}
          {resultsPath && <a className="button button-secondary" href={resultsPath}>Open result view</a>}
        </div> : uploadedScanId ? <div className="status-summary"><span className="status-large">!</span><h3>Scan uploaded; analysis not started</h3><p>Retry analysis for scan <code>{uploadedScanId}</code>. The file will not be uploaded again.</p></div> : <div className="status-summary muted-summary"><span className="status-large">◌</span><h3>Ready when you are</h3><p>Select a JPEG or PNG image and an active model version to start analysis.</p></div>}
        <div className="secure-note">ⓘ Upload only data you are authorized to use. DICOM inference is not supported by the current model service.</div>
      </Panel>
    </div>
  </section>;
}
