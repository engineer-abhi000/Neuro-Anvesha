import { useEffect, useMemo, useState } from 'react';
import { EmptyState, LoadState, Notice, PageHeader, Panel } from '../../components/common/UI.jsx';
import { DataTable } from '../../components/common/DataTable.jsx';
import { getExperiments } from '../../services/researchService.js';
import { StatusBadge } from '../../components/common/DataTable.jsx';

function metricMap(experiment) { return new Map((experiment.metrics || []).map((metric) => [metric.name, metric])); }
function ExperimentTable({ experiments }) {
  if (!experiments.length) return <EmptyState title="No experiment records" message="Records in this category will appear when the experiment service returns them." />;
  return <DataTable columns={[
    { key: 'name', label: 'Experiment' }, { key: 'modelVersionId', label: 'Model' }, { key: 'datasetReference', label: 'Dataset' }, { key: 'status', label: 'Status', render: (row) => <StatusBadge status={row.status} /> }, { key: 'completedAt', label: 'Completed', render: (row) => row.completedAt ? new Date(row.completedAt).toLocaleDateString() : '—' },
  ]} rows={experiments} rowKey={(row) => row.id} />;
}

export default function Experiments() {
  const [experiments, setExperiments] = useState([]); const [loading, setLoading] = useState(true); const [error, setError] = useState(''); const [leftId, setLeftId] = useState(''); const [rightId, setRightId] = useState('');
  useEffect(() => { getExperiments().then((r) => { const items = r?.items || []; setExperiments(items); const verified = items.filter((x) => x.resultType === 'verified'); setLeftId(verified[0]?.id || ''); setRightId(verified[1]?.id || verified[0]?.id || ''); }).catch((e) => setError(e.message)).finally(() => setLoading(false)); }, []);
  const verified = useMemo(() => experiments.filter((x) => x.resultType === 'verified' && x.status === 'completed'), [experiments]);
  const demo = useMemo(() => experiments.filter((x) => x.resultType !== 'verified'), [experiments]);
  const selected = [verified.find((x) => x.id === leftId), verified.find((x) => x.id === rightId)].filter(Boolean);
  const compareRows = useMemo(() => {
    const names = [...new Set(selected.flatMap((x) => (x.metrics || []).map((metric) => metric.name)))];
    return names.map((name) => ({ name, first: metricMap(selected[0] || {}).get(name), second: metricMap(selected[1] || {}).get(name) }));
  }, [selected]);
  return <section className="dashboard-page">
    <PageHeader eyebrow="RESEARCH TRACKING" title="Experiments" description="Compare completed evaluations and inspect experiment provenance." />
    {error && <Notice tone="error">{error}</Notice>}
    {loading ? <LoadState label="Loading experiment records…" /> : <>
      <Notice>Demo or unverified records are kept in their own section. Only records explicitly marked <strong>verified</strong> by the API are treated as verified results.</Notice>
      <Panel title="Verified experiment results" description="Completed records explicitly marked verified by the experiment service." >
        <ExperimentTable experiments={verified} />
      </Panel>
      {verified.length > 0 && <Panel title="Compare verified experiments" description="Metric names and values are shown as returned by each experiment record.">
        <div className="compare-selectors"><label>Experiment A<select value={leftId} onChange={(e) => setLeftId(e.target.value)}>{verified.map((x) => <option value={x.id} key={x.id}>{x.name}</option>)}</select></label><label>Experiment B<select value={rightId} onChange={(e) => setRightId(e.target.value)}>{verified.map((x) => <option value={x.id} key={x.id}>{x.name}</option>)}</select></label></div>
        {selected.length > 0 ? <DataTable columns={[{ key: 'name', label: 'Metric' }, { key: 'first', label: selected[0]?.name || 'Experiment A', render: (row) => row.first ? `${row.first.value}${row.first.unit || ''}` : '—' }, { key: 'second', label: selected[1]?.name || 'Experiment B', render: (row) => row.second ? `${row.second.value}${row.second.unit || ''}` : '—' }]} rows={compareRows} rowKey={(r) => r.name} /> : <EmptyState title="Select a verified record" message="Two verified records are needed to compare results." />}
      </Panel>}
      <Panel title="Demo and unverified records" description="These records are visible for interface testing and are not represented as verified experiment results."><ExperimentTable experiments={demo} /></Panel>
    </>}
  </section>;
}
