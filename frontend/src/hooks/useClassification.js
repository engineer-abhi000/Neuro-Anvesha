import { useEffect, useState } from 'react';
import { getClassification } from '../services/researchService.js';

export function useClassification(runId) {
  const [data, setData] = useState(null);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(Boolean(runId));
  const [tick, setTick] = useState(0);
  useEffect(() => {
    if (!runId) { setLoading(false); return undefined; }
    let active = true;
    let timer;
    setLoading(true); setError('');
    getClassification(runId).then((result) => {
      if (!active) return;
      setData(result);
      if (['queued', 'running'].includes(result?.status)) timer = setTimeout(() => setTick((n) => n + 1), 2500);
    }).catch((reason) => { if (active) setError(reason.message || 'Could not load classification.'); })
      .finally(() => { if (active) setLoading(false); });
    return () => { active = false; clearTimeout(timer); };
  }, [runId, tick]);
  return { data, error, loading };
}
