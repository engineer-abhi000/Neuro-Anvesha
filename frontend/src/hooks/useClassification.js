import { useCallback, useEffect, useRef, useState } from 'react';
import { getClassification } from '../services/researchService.js';
import { createClassificationPoller } from '../services/classificationPolling.js';

function initialState(runId = '') {
  return {
    runId,
    data: null,
    phase: runId ? 'queued' : 'idle',
    error: '',
    loading: Boolean(runId),
    isPolling: Boolean(runId),
    retryAttempts: 0,
    retryExhausted: false,
  };
}

export function useClassification(runId) {
  const [snapshot, setSnapshot] = useState(() => initialState(runId));
  const pollerRef = useRef(null);

  useEffect(() => {
    if (!runId) {
      setSnapshot(initialState());
      pollerRef.current = null;
      return undefined;
    }

    let active = true;
    setSnapshot(initialState(runId));
    const poller = createClassificationPoller({
      runId,
      fetchRun: (id, options) => getClassification(id, options),
      onUpdate: (next) => { if (active) setSnapshot(next); },
    });
    pollerRef.current = { runId, poller };
    poller.start();

    return () => {
      active = false;
      poller.stop();
      if (pollerRef.current?.poller === poller) pollerRef.current = null;
    };
  }, [runId]);

  const refresh = useCallback(() => {
    if (pollerRef.current?.runId !== runId) return false;
    return pollerRef.current.poller.refresh();
  }, [runId]);

  const current = snapshot.runId === runId ? snapshot : initialState(runId);
  return {
    data: current.data,
    error: current.error,
    loading: current.loading,
    status: current.phase,
    isPolling: current.isPolling,
    retryAttempts: current.retryAttempts,
    retryExhausted: current.retryExhausted,
    canRefresh: Boolean(runId) && !['succeeded', 'failed'].includes(current.phase),
    refresh,
  };
}
