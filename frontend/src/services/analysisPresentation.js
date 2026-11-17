const UUID_PATTERN = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
const CANONICAL_CLASSES = new Set(['glioma', 'meningioma', 'pituitary_tumor', 'no_tumor']);

const ERROR_COPY = {
  ANALYSIS_UNSUPPORTED_INPUT: {
    title: 'Unsupported inference input',
    fallback: 'This input format is not supported for inference.',
  },
  ANALYSIS_PROVIDER_UNAVAILABLE: {
    title: 'Inference service unavailable',
    fallback: 'The inference service is unavailable; no prediction was generated.',
  },
  ANALYSIS_MODEL_IDENTITY_MISMATCH: {
    title: 'Model identity could not be verified',
    fallback: 'The inference model identity could not be verified; no prediction was generated.',
  },
  ANALYSIS_FAILED: {
    title: 'Analysis failed',
    fallback: 'The analysis could not be completed.',
  },
};

export function describeAnalysisFailure(error) {
  const code = typeof error?.code === 'string' ? error.code : '';
  const known = ERROR_COPY[code];
  return {
    code,
    title: known?.title || 'Analysis failed',
    message: typeof error?.message === 'string' && error.message.trim()
      ? error.message
      : known?.fallback || 'The analysis could not be completed.',
  };
}

export function getPredictionPresentation(analysis) {
  if (analysis?.status !== 'succeeded') return { complete: false, reason: 'No successful prediction is available for this run.' };
  const result = analysis.result;
  if (!result || typeof result !== 'object' || Array.isArray(result)) {
    return { complete: false, reason: 'The API marked this run succeeded but did not return prediction details.' };
  }

  const predictedClass = typeof result.predictedClass === 'string' && result.predictedClass.trim()
    ? result.predictedClass
    : null;
  const confidence = Number.isFinite(result.confidence) && result.confidence >= 0 && result.confidence <= 1
    ? result.confidence
    : null;
  const scoresValid = Array.isArray(result.classScores)
    && result.classScores.length === CANONICAL_CLASSES.size
    && result.classScores.every((score) => score
      && CANONICAL_CLASSES.has(score.class)
      && Number.isFinite(score.score) && score.score >= 0 && score.score <= 1)
    && new Set(result.classScores.map((score) => score.class)).size === CANONICAL_CLASSES.size;
  const classScores = scoresValid ? result.classScores : [];
  const complete = Boolean(predictedClass) && confidence !== null && scoresValid;

  return {
    complete,
    predictedClass,
    confidence,
    classScores,
    reason: complete ? '' : 'Some prediction fields are missing or invalid; unavailable values are not estimated.',
  };
}

export function analysisStatusMessage(status) {
  if (status === 'queued') return 'Analysis is queued and waiting to run.';
  if (status === 'running') return 'Analysis is running.';
  if (status === 'succeeded') return 'Analysis processing is complete.';
  if (status === 'failed') return 'The analysis job failed.';
  return 'The analysis status is not recognized.';
}

export function isValidAnalysisRunId(runId) {
  return typeof runId === 'string' && UUID_PATTERN.test(runId);
}

export function analysisResultsPath(runId) {
  if (!isValidAnalysisRunId(runId)) return null;
  return `/classification-results?runId=${encodeURIComponent(runId)}`;
}
