import { useDashboardSummary } from '../../hooks/useDashboardSummary.js';

import { Link, useNavigate } from 'react-router-dom';
import { analysisResultsPath } from '../../services/analysisPresentation.js';

const statisticCards = [
  { key: 'totalPatients', label: 'Total patients', icon: '♙', tone: 'blue' },
  { key: 'mriScans', label: 'MRI scans', icon: '▣', tone: 'violet' },
  { key: 'tumorCases', label: 'Tumor cases', icon: '◉', tone: 'amber' },
  { key: 'followUpCases', label: 'Follow-up cases', icon: '↗', tone: 'teal' },
];

function formatDate(value) {
  if (!value) return '—';
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return '—';
  return new Intl.DateTimeFormat(undefined, { day: '2-digit', month: 'short', year: 'numeric', timeZone: 'UTC' }).format(date);
}

function EmptyState({ title, message }) {
  return <div className="empty-state"><span className="empty-icon" aria-hidden="true">⌕</span><h3>{title}</h3><p>{message}</p></div>;
}

export default function Dashboard() {
  const navigate = useNavigate();
  const { summary, loading, error, refresh } = useDashboardSummary();
  const analyses = summary?.recentAnalyses ?? [];

  return (
    <section className="dashboard-page">
      <div className="page-heading">
        <div><p className="eyebrow">RESEARCH OVERVIEW</p><h1>Dashboard</h1><p className="page-description">A clear view of your MRI research activity and recent analyses.</p></div>
        <button className="button button-secondary refresh-button" onClick={refresh} disabled={loading} aria-label="Refresh dashboard"><span aria-hidden="true">↻</span> Refresh</button>
      </div>

      {error && <div className="alert alert-error" role="alert"><span><strong>Dashboard unavailable</strong><br />{error}</span><button className="text-button" onClick={refresh}>Try again</button></div>}

      <div className="section-heading"><div><h2>At a glance</h2><p>Current records available in your workspace</p></div><span className="live-label"><i /> Live data</span></div>
      <div className="stats-grid" aria-busy={loading}>
        {statisticCards.map((card) => <article className="stat-card" key={card.key}>
          <div className={`stat-icon ${card.tone}`} aria-hidden="true">{card.icon}</div>
          <div className="stat-copy"><span>{card.label}</span><strong>{loading ? <span className="skeleton-value" aria-label="Loading">&nbsp;</span> : error ? '—' : (summary?.statistics?.[card.key] ?? '—').toLocaleString()}</strong></div>
          <span className="stat-note">All time</span>
        </article>)}
      </div>

      <section className="panel analyses-panel">
        <div className="panel-heading"><div><h2>Recent MRI analyses</h2><p>Latest classification activity in your workspace</p></div>{!loading && !error && analyses.length > 0 && <span className="record-count">{analyses.length} {analyses.length === 1 ? 'record' : 'records'}</span>}</div>
        {loading ? <div className="table-loading" role="status"><span className="spinner" /> Loading recent analyses…</div> : error ? <EmptyState title="Analyses couldn’t be loaded" message="Refresh the dashboard to try again." /> : analyses.length === 0 ? <EmptyState title="No MRI analyses yet" message="When scans are analyzed, their status and results will appear here." /> : (
          <div className="table-scroll"><table><thead><tr><th>Study</th><th>Scan date</th><th>Predicted class</th><th>Confidence</th><th>Status</th></tr></thead><tbody>
            {analyses.map((analysis) => {
              const resultsPath = analysisResultsPath(analysis.runId);
              return <tr key={analysis.runId || `${analysis.studyId}-${analysis.scanDate}`} className={resultsPath ? 'analysis-row-clickable' : undefined}
                onClick={resultsPath ? () => navigate(resultsPath) : undefined}
                onKeyDown={resultsPath ? (event) => { if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); navigate(resultsPath); } } : undefined}
                tabIndex={resultsPath ? 0 : undefined} role={resultsPath ? 'link' : undefined}
                aria-label={resultsPath ? `Open analysis ${analysis.runId}` : undefined}>
                <td>{resultsPath ? <Link to={resultsPath} onClick={(event) => event.stopPropagation()} aria-label={`View results for ${analysis.displayName || analysis.studyId}`}>{analysis.displayName || analysis.studyId}</Link> : <span className="study-id">{analysis.displayName || analysis.studyId}</span>}</td>
                <td>{formatDate(analysis.scanDate)}</td><td>{analysis.status === 'succeeded' ? (analysis.predictedClass || 'Unavailable') : '—'}</td><td>{analysis.status === 'succeeded' && Number.isFinite(analysis.confidence) ? `${(analysis.confidence * 100).toFixed(1)}%` : '—'}</td><td><span className={`status-pill status-${analysis.status}`}>{analysis.status}</span></td></tr>;
            })}
          </tbody></table></div>
        )}
        <div className="panel-disclaimer"><span aria-hidden="true">ⓘ</span> AI-assisted research prototype. Results support research workflows and do not replace clinical judgment.</div>
      </section>
    </section>
  );
}
