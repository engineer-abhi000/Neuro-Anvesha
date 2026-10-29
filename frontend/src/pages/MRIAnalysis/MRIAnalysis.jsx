import { useEffect, useState } from 'react';
import { LoadState, Notice, PageHeader, Panel } from '../../components/common/UI.jsx';
import { validateMriFile } from '../../services/validation.js';
import { getModels, startClassification, uploadMri } from '../../services/researchService.js';

export default function MRIAnalysis() {
  const [file, setFile] = useState(null);
  const [modality, setModality] = useState('MRI');
  const [scanDate, setScanDate] = useState('');
  const [modelId, setModelId] = useState('');
  const [models, setModels] = useState([]);
  const [modelsLoading, setModelsLoading] = useState(true);
  const [error, setError] = useState('');
  const [step, setStep] = useState('idle');
  const [runId, setRunId] = useState('');
  const [dragging, setDragging] = useState(false);
  useEffect(() => { getModels().then((data) => { const items = data?.items || []; setModels(items); setModelId(items[0]?.id || ''); }).catch((err) => setError(err.message)).finally(() => setModelsLoading(false)); }, []);
  const onFile = (candidate) => { setError(validateMriFile(candidate)); setFile(candidate || null); };
  const submit = async (event) => {
    event.preventDefault();
    const validation = validateMriFile(file);
    if (validation) { setError(validation); return; }
    if (!modelId) { setError('No model version is available. Try again when a model has been configured.'); return; }
    setError(''); setRunId('');
    try {
      setStep('uploading');
      const study = await uploadMri(file, { modality, scanDate });
      if (!study?.id) throw new Error('The upload finished but the service did not return a study ID.');
      setStep('classifying');
      const classification = await startClassification({ studyId: study.id, modelVersionId: modelId });
      if (!classification?.runId) throw new Error('The study was uploaded, but the service did not return a classification run ID.');
      setRunId(classification.runId); setStep('submitted');
    } catch (err) { setError(err.message || 'Could not start MRI analysis.'); setStep('idle'); }
  };
  return <section className="dashboard-page">
    <PageHeader eyebrow="IMAGE WORKFLOW" title="MRI Analysis" description="Upload a scan and submit it to an available model version." />
    {error && <Notice tone="error">{error}</Notice>}
    {runId && <Notice tone="success">Classification submitted. Run ID: <strong>{runId}</strong>. <a href={`/classification-results?runId=${encodeURIComponent(runId)}`}>View status and result</a>.</Notice>}
    <div className="workflow-grid">
      <Panel title="Scan details" description="Files are sent to the configured API for processing.">
        <form className="workflow-form" onSubmit={submit}>
          <label className={`dropzone${dragging ? ' dragging' : ''}`} onDragOver={(e) => { e.preventDefault(); setDragging(true); }} onDragLeave={() => setDragging(false)} onDrop={(e) => { e.preventDefault(); setDragging(false); onFile(e.dataTransfer.files?.[0]); }}>
            <input type="file" accept=".dcm,.dicom,.jpg,.jpeg,.png,image/jpeg,image/png,application/dicom" onChange={(e) => onFile(e.target.files?.[0])} />
            <span className="drop-icon" aria-hidden="true">⇧</span><strong>{file ? file.name : 'Drop an MRI scan here'}</strong><span>{file ? `${(file.size / (1024 * 1024)).toFixed(1)} MB · Ready to upload` : 'or choose a DICOM, JPG, or PNG file'}</span><span className="button button-secondary">Browse files</span>
          </label>
          <div className="form-grid">
            <label>Modality<select value={modality} onChange={(e) => setModality(e.target.value)}><option value="MRI">MRI</option><option value="T1">T1-weighted</option><option value="T2">T2-weighted</option><option value="FLAIR">FLAIR</option></select></label>
            <label>Scan date <input type="date" value={scanDate} onChange={(e) => setScanDate(e.target.value)} /></label>
            <label className="form-wide">Model version {modelsLoading ? <span className="inline-loading">Loading models…</span> : <select value={modelId} onChange={(e) => setModelId(e.target.value)} disabled={!models.length}><option value="">{models.length ? 'Select a model' : 'No available models'}</option>{models.map((model) => <option key={model.id} value={model.id}>{model.name} · {model.version}</option>)}</select>}</label>
          </div>
          <button className="button button-primary" type="submit" disabled={step === 'uploading' || step === 'classifying' || modelsLoading || !models.length}>{step === 'uploading' ? 'Uploading scan…' : step === 'classifying' ? 'Starting classification…' : 'Upload and analyze'}</button>
        </form>
      </Panel>
      <Panel title="Analysis status" description="Your run status is retrieved from the classification service.">
        {step === 'uploading' || step === 'classifying' ? <LoadState label={step === 'uploading' ? 'Uploading MRI securely…' : 'Submitting classification…'} /> : runId ? <div className="status-summary"><span className="status-large">◷</span><h3>Run queued</h3><p>Run <code>{runId}</code> is now available for status tracking.</p><a className="button button-secondary" href={`/classification-results?runId=${encodeURIComponent(runId)}`}>Open result view</a></div> : <div className="status-summary muted-summary"><span className="status-large">◌</span><h3>Ready when you are</h3><p>Upload a scan to create a classification run. The result will appear here once the API accepts it.</p></div>}
        <div className="secure-note">ⓘ Files and metadata are sent only to the configured service. Avoid uploading data you are not authorized to use.</div>
      </Panel>
    </div>
  </section>;
}
