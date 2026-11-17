export const TERMINAL_ANALYSIS_STATUSES = new Set(['succeeded', 'failed']);
export const ACTIVE_ANALYSIS_STATUSES = new Set(['queued', 'running']);
export const DEFAULT_POLL_INTERVAL_MS = 2500;
export const DEFAULT_POLL_TIMEOUT_MS = 5 * 60 * 1000;
export const DEFAULT_MAX_TRANSIENT_RETRIES = 3;

const defaultScheduler = {
  now: () => Date.now(),
  setTimeout: (callback, delay) => globalThis.setTimeout(callback, delay),
  clearTimeout: (timer) => globalThis.clearTimeout(timer),
};

function isTransientError(error) {
  const status = error?.status;
  return status == null || status === 408 || status === 425 || status === 429 || status >= 500;
}

function retryDelay(attempt) {
  return Math.min(1000 * (2 ** (attempt - 1)), 8000);
}

/** Polls one run ID at a time. The API still returns the unchanged AnalysisResponse contract. */
export function createClassificationPoller({
  runId,
  fetchRun,
  onUpdate = () => {},
  scheduler = defaultScheduler,
  pollIntervalMs = DEFAULT_POLL_INTERVAL_MS,
  timeoutMs = DEFAULT_POLL_TIMEOUT_MS,
  maxRetries = DEFAULT_MAX_TRANSIENT_RETRIES,
}) {
  let stopped = false;
  let hasLoaded = false;
  let inFlight = false;
  let requestSequence = 0;
  let retryAttempts = 0;
  let lastJobStatus = 'queued';
  let pollTimer = null;
  let deadlineTimer = null;
  let activeAbortController = null;
  let refreshQueued = false;
  let state = {
    runId,
    data: null,
    phase: 'queued',
    error: '',
    loading: Boolean(runId),
    isPolling: Boolean(runId),
    retryAttempts: 0,
    retryExhausted: false,
  };

  const snapshot = () => ({ ...state });
  const publish = (patch) => {
    if (stopped) return;
    state = { ...state, ...patch, runId };
    onUpdate(snapshot());
  };
  const clearTimer = (timer) => {
    if (timer !== null) scheduler.clearTimeout(timer);
  };
  const clearPollTimer = () => {
    clearTimer(pollTimer);
    pollTimer = null;
  };
  const clearDeadlineTimer = () => {
    clearTimer(deadlineTimer);
    deadlineTimer = null;
  };

  function timeOut() {
    if (stopped || TERMINAL_ANALYSIS_STATUSES.has(lastJobStatus) || state.phase === 'timed_out') return;
    clearPollTimer();
    deadlineTimer = null;
    activeAbortController?.abort();
    publish({
      phase: 'timed_out',
      error: 'Status checking timed out. The analysis job may still be processing; its outcome is not known yet.',
      loading: false,
      isPolling: false,
      retryExhausted: false,
    });
  }

  function startWindow() {
    if (stopped || TERMINAL_ANALYSIS_STATUSES.has(lastJobStatus)) return false;
    clearPollTimer();
    clearDeadlineTimer();
    retryAttempts = 0;
    publish({
      phase: lastJobStatus,
      error: '',
      loading: !hasLoaded,
      isPolling: true,
      retryAttempts: 0,
      retryExhausted: false,
    });
    deadlineTimer = scheduler.setTimeout(timeOut, timeoutMs);
    pollTimer = scheduler.setTimeout(() => {
      pollTimer = null;
      void poll();
    }, 0);
    return true;
  }

  async function poll() {
    if (stopped || inFlight || TERMINAL_ANALYSIS_STATUSES.has(lastJobStatus)) return;
    inFlight = true;
    const sequence = ++requestSequence;
    const abortController = new AbortController();
    activeAbortController = abortController;
    publish({ loading: !hasLoaded, isPolling: true });

    try {
      const data = await fetchRun(runId, { signal: abortController.signal });
      if (stopped || sequence !== requestSequence || state.phase === 'timed_out') return;
      if (!data || !ACTIVE_ANALYSIS_STATUSES.has(data.status) && !TERMINAL_ANALYSIS_STATUSES.has(data.status)) {
        publish({ phase: 'error', error: 'The service returned an unrecognized analysis status.', loading: false, isPolling: false });
        return;
      }

      hasLoaded = true;
      lastJobStatus = data.status;
      retryAttempts = 0;
      publish({
        data,
        phase: data.status,
        error: '',
        loading: false,
        isPolling: ACTIVE_ANALYSIS_STATUSES.has(data.status),
        retryAttempts: 0,
        retryExhausted: false,
      });

      if (ACTIVE_ANALYSIS_STATUSES.has(data.status)) {
        clearPollTimer();
        pollTimer = scheduler.setTimeout(() => {
          pollTimer = null;
          void poll();
        }, pollIntervalMs);
      } else {
        clearPollTimer();
        clearDeadlineTimer();
      }
    } catch (error) {
      if (stopped || sequence !== requestSequence || state.phase === 'timed_out' || abortController.signal.aborted) return;
      hasLoaded = true;
      if (!isTransientError(error)) {
        publish({
          phase: 'error',
          error: error?.message || 'Could not retrieve analysis status.',
          loading: false,
          isPolling: false,
        });
        clearPollTimer();
        clearDeadlineTimer();
        return;
      }

      retryAttempts += 1;
      if (retryAttempts <= maxRetries) {
        publish({
          phase: 'reconnecting',
          error: error?.message || 'Connection interrupted while checking analysis status.',
          loading: false,
          isPolling: true,
          retryAttempts,
          retryExhausted: false,
        });
        clearPollTimer();
        pollTimer = scheduler.setTimeout(() => {
          pollTimer = null;
          void poll();
        }, retryDelay(retryAttempts));
      } else {
        publish({
          phase: 'reconnecting',
          error: error?.message || 'Connection interrupted while checking analysis status.',
          loading: false,
          isPolling: false,
          retryAttempts,
          retryExhausted: true,
        });
        clearPollTimer();
      }
    } finally {
      inFlight = false;
      if (activeAbortController === abortController) activeAbortController = null;
      if (!stopped && refreshQueued) {
        refreshQueued = false;
        startWindow();
      }
    }
  }

  return {
    start: startWindow,
    stop() {
      if (stopped) return;
      stopped = true;
      requestSequence += 1;
      clearPollTimer();
      clearDeadlineTimer();
      activeAbortController?.abort();
      activeAbortController = null;
    },
    refresh() {
      if (stopped || TERMINAL_ANALYSIS_STATUSES.has(lastJobStatus)) return false;
      if (inFlight) {
        refreshQueued = true;
        return true;
      }
      return startWindow();
    },
    getState: snapshot,
  };
}
