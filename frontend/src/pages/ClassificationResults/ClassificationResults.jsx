import { useSearchParams } from 'react-router-dom';
import { useClassification } from '../../hooks/useClassification.js';
import { EmptyState, LoadState, Notice, PageHeader, Panel } from '../../components/common/UI.jsx';
import { StatusBadge } from '../../components/common/DataTable.jsx';

function ProbabilityBars({ scores }) {
  if (!Array.isArray(scores) || !scores.length) return <EmptyState title="Probability scores unavailable" message="The API did not return class-level scores for this run." />;
  return <div className="probability-list">{scores.map((score) => <div className="probability-row" key={score.class}><div><strong>{score.class}</strong><span>{Number.isFinite(score.score) ? `${(score.score * 100).toFixed(1)}%` : '—'}</span></div><div className="probability-track"><i style={{ width: `${Math.max(0, Math.min(100, Number(score.score) * 100 || 0))}%` }} /></div></div>)}</div>;
}

export default function ClassificationResults() {
  const [params, setParams] = useSearchParams();
  const runId = params.get('runId') || '';
  const { data, error, loading } = useClassification(runId);
  const result = data?.status === 'succeeded' ? data.result || data : null;
  return <section className="dashboard-page">
    <PageHeader eyebrow="MODEL OUTPUT" title="Classification Results" description="Review the status and class probabilities returned for a specific run." />
    <form className="run-search" onSubmit={(e) => { e.preventDefault(); const value = new FormData(e.currentTarget).get('runId'); setParams(value ? { runId: value } : {}); }}><label htmlFor="run-id">Classification run ID</label><input id="run-id" name="runId" defaultValue={runId} placeholder="Enter run ID" /><button className="button button-primary">Load result</button></form>
    {!runId ? <EmptyState title="Choose a classification run" message="Enter a run ID from MRI Analysis or the dashboard to view its result." /> : loading ? <LoadState label="Checking classification status…" /> : error ? <Notice tone="error">{error}</Notice> : !data ? <EmptyState title="Run not found" message="No classification data was returned for this run ID." /> : <>
      <Panel title="Run overview" description={`Study ${data.studyId || '—'} · Model ${data.modelVersionId || '—'}`} action={<StatusBadge status={data.status} />}>
        {data.status === 'succeeded' && result ? <div className="prediction-result"><div><span className="result-label">Predicted class</span><strong>{result.predictedClass || 'Unavailable'}</strong></div><div><span className="result-label">Confidence</span><strong>{Number.isFinite(result.confidence) ? `${(result.confidence * 100).toFixed(1)}%` : 'Not provided'}</strong></div><p>Model output is for research and decision support; it is not a clinical diagnosis.</p></div> : data.status === 'failed' ? <Notice tone="error">This classification run failed. {data.error?.message || 'No result is available.'}</Notice> : <div className="pending-result"><span className="spinner" />Classification is {data.status}. This view refreshes automatically while the run is queued or running.</div>}
      </Panel>
      {data.status === 'succeeded' && result && <Panel title="Class probabilities" description="Scores returned by the model service; unavailable values are not estimated."><ProbabilityBars scores={result.classScores} /></Panel>}
    </>}
  </section>;
}
