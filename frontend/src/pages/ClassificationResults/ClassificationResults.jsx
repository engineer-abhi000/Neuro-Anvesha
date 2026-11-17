import { useSearchParams } from 'react-router-dom';
import { useClassification } from '../../hooks/useClassification.js';
import { EmptyState, LoadState, Notice, PageHeader, Panel } from '../../components/common/UI.jsx';
import { StatusBadge } from '../../components/common/DataTable.jsx';
import { analysisStatusMessage, describeAnalysisFailure, getPredictionPresentation, isValidAnalysisRunId } from '../../services/analysisPresentation.js';

function ProbabilityBars({ scores }) {
  if (!Array.isArray(scores) || !scores.length) return <EmptyState title="Probability scores unavailable" message="The API did not return class-level scores for this run." />;
  return <div className="probability-list">{scores.map((score) => <div className="probability-row" key={score.class}><div><strong>{score.class}</strong><span>{Number.isFinite(score.score) ? `${(score.score * 100).toFixed(1)}%` : '—'}</span></div><div className="probability-track"><i style={{ width: `${Math.max(0, Math.min(100, Number(score.score) * 100 || 0))}%` }} /></div></div>)}</div>;
}

function PollingNotice({ status, data, error, retryAttempts, retryExhausted, onRefresh }) {
  if (status === 'reconnecting') {
    return <Notice tone="info">
      Temporarily reconnecting to check analysis status. The job has not been marked failed.
      {data?.status && <> Last confirmed job status: <strong>{data.status}</strong>.</>}
      {error && <span> {error}</span>}
      {retryExhausted ? <> Automatic retries are exhausted ({retryAttempts} attempts). <button className="text-button" type="button" onClick={onRefresh}>Retry status check</button></> : <> Retrying automatically ({retryAttempts} of 3).</>}
    </Notice>;
  }
  if (status === 'timed_out') {
    return <Notice tone="error">
      Status checking timed out. This does not mean the analysis failed; the job may still be processing.
      {data?.status && <> Last confirmed job status: <strong>{data.status}</strong>.</>}
      <button className="text-button" type="button" onClick={onRefresh}>Check status again</button>
    </Notice>;
  }
  if (status === 'error') {
    return <Notice tone="error">
      Could not retrieve the analysis status. The analysis outcome is unknown and has not been marked failed. {error}
      <button className="text-button" type="button" onClick={onRefresh}>Retry status check</button>
    </Notice>;
  }
  return null;
}

export default function ClassificationResults() {
  const [params, setParams] = useSearchParams();
  const runId = params.get('runId') || '';
  const validRunId = isValidAnalysisRunId(runId);
  const { data, error, loading, status, retryAttempts, retryExhausted, canRefresh, refresh } = useClassification(validRunId ? runId : '');
  const result = getPredictionPresentation(data);
  const pollingNotice = <PollingNotice status={status} data={data} error={error} retryAttempts={retryAttempts} retryExhausted={retryExhausted} onRefresh={refresh} />;

  return <section className="dashboard-page">
    <PageHeader eyebrow="MODEL OUTPUT" title="Classification Results" description="Review the status and class probabilities returned for a specific run." />
    <form className="run-search" onSubmit={(e) => { e.preventDefault(); const value = String(new FormData(e.currentTarget).get('runId') || '').trim(); setParams(value ? { runId: value } : {}); }}><label htmlFor="run-id">Classification run ID</label><input id="run-id" name="runId" defaultValue={runId} placeholder="Enter run ID" aria-describedby="run-id-help" /><span id="run-id-help">Use the UUID returned when an analysis job was created.</span><button className="button button-primary" type="submit">Load result</button></form>

    {!runId ? <EmptyState title="Choose a classification run" message="Enter a run ID from MRI Analysis or the dashboard to view its result." />
      : !validRunId ? <Notice tone="error">This run ID is not a valid analysis UUID. Check the ID and try again.</Notice>
      : loading ? <LoadState label="Checking analysis status…" />
        : !data ? pollingNotice || <EmptyState title="Run status unavailable" message="No analysis status was returned." />
          : <>
            {pollingNotice}
            <Panel title="Run overview" description={`Study ${data.studyId || '—'} · Model ${data.modelVersionId || '—'}`} action={<StatusBadge status={status} />}>
              {status === 'succeeded' ? result.complete ? <div className="prediction-result"><div><span className="result-label">Predicted class</span><strong>{result.predictedClass}</strong></div><div><span className="result-label">Confidence</span><strong>{(result.confidence * 100).toFixed(1)}%</strong></div><p>Model output is for research and decision support; it is not a clinical diagnosis.</p></div> : <Notice tone="error">{result.reason}</Notice>
                : status === 'failed' ? <Notice tone="error">{describeAnalysisFailure(data.error).title}. {describeAnalysisFailure(data.error).message}{describeAnalysisFailure(data.error).code && <> (Code: {describeAnalysisFailure(data.error).code})</>}</Notice>
                  : status === 'reconnecting' || status === 'timed_out' || status === 'error' ? <div className="pending-result">Showing the last confirmed server status while status checks recover.</div>
                    : <div className="pending-result"><span className="spinner" />{analysisStatusMessage(data.status)} Status updates automatically while the job is queued or running.</div>}
              {canRefresh && ['queued', 'running'].includes(data.status) && <button className="button button-secondary" type="button" onClick={refresh}>Refresh status</button>}
            </Panel>
            {status === 'succeeded' && result.complete && <Panel title="Class probabilities" description="Scores returned by the model service; unavailable values are not estimated."><ProbabilityBars scores={result.classScores} /></Panel>}
          </>}
  </section>;
}
