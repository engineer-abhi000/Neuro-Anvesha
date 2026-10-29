import { useEffect, useState } from 'react';
import { DataTable } from '../../components/common/DataTable.jsx';
import { EmptyState, LoadState, Notice, PageHeader, Panel } from '../../components/common/UI.jsx';
import { getModelPerformance, getModels } from '../../services/researchService.js';

export default function ModelPerformance() {
  const [models, setModels] = useState([]); const [modelId, setModelId] = useState('');
  const [performance, setPerformance] = useState(null); const [loading, setLoading] = useState(true); const [error, setError] = useState('');
  useEffect(() => { getModels().then((r) => { const items = r?.items || []; setModels(items); setModelId(items[0]?.id || ''); }).catch((e) => setError(e.message)).finally(() => setLoading(false)); }, []);
  useEffect(() => { if (!modelId) { setPerformance(null); return; } let active = true; setLoading(true); setError(''); getModelPerformance(modelId).then((r) => { if (active) setPerformance(r); }).catch((e) => { if (active) setError(e.message); }).finally(() => { if (active) setLoading(false); }); return () => { active = false; }; }, [modelId]);
  const metrics = performance?.metrics || [];
  return <section className="dashboard-page">
    <PageHeader eyebrow="EVALUATION" title="Model Performance" description="Inspect evaluation metrics with their dataset and split context." />
    <div className="toolbar-card"><label htmlFor="model-select">Model version</label><select id="model-select" value={modelId} onChange={(e) => setModelId(e.target.value)} disabled={!models.length}><option value="">{models.length ? 'Choose model' : 'No models available'}</option>{models.map((m) => <option value={m.id} key={m.id}>{m.name} · {m.version}</option>)}</select></div>
    {error && <Notice tone="error">{error}</Notice>}
    {loading ? <LoadState label="Loading evaluation data…" /> : !models.length ? <EmptyState title="No model versions available" message="Model performance will appear once the model registry has versions." /> : !performance || !metrics.length ? <EmptyState title="No evaluation metrics available" message="This model version does not have published performance metrics." /> : <>
      <div className="context-strip"><span><small>Dataset</small><strong>{performance.datasetName || 'Not specified'}</strong></span><span><small>Split</small><strong>{performance.split || 'Not specified'}</strong></span><span><small>Evaluated</small><strong>{performance.evaluatedAt ? new Date(performance.evaluatedAt).toLocaleDateString() : '—'}</strong></span><span className="verified-tag">API evaluation record</span></div>
      <Panel title="Evaluation metrics" description="Values and units are supplied by the model service."><DataTable columns={[{ key: 'name', label: 'Metric' }, { key: 'value', label: 'Value', render: (m) => Number.isFinite(m.value) ? `${m.value}${m.unit === '%' ? '%' : ''}` : '—' }, { key: 'unit', label: 'Unit' }]} rows={metrics} rowKey={(m) => m.name} /></Panel>
    </>}
  </section>;
}
