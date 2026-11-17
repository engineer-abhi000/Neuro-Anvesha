/** Only the status used by AnalysisService's active-model query is eligible. */
export function eligibleModelsFromList(payload) {
  const items = Array.isArray(payload?.items) ? payload.items : [];
  return items.filter((model) => model?.status === 'active' && typeof model.id === 'string' && model.id.length > 0);
}

export function isEligibleModelSelection(models, modelId) {
  return Boolean(modelId) && models.some((model) => model.id === modelId && model.status === 'active');
}

export async function loadEligibleModels(fetchModels) {
  return eligibleModelsFromList(await fetchModels());
}

/** Serializes the upload/submit handler even before React has rerendered disabled controls. */
export function createInFlightGate() {
  let inFlight = false;
  return {
    async run(action) {
      if (inFlight) return false;
      inFlight = true;
      try {
        await action();
        return true;
      } finally {
        inFlight = false;
      }
    },
  };
}

export class AnalysisJobCreationError extends Error {
  constructor(scanId, cause) {
    super(cause?.message || 'The scan was uploaded, but analysis could not be started.');
    this.name = 'AnalysisJobCreationError';
    this.scanId = scanId;
    this.cause = cause;
  }
}

/** Reuses an already uploaded scan on retry; never uploads it implicitly a second time. */
export async function submitAnalysis({ file, uploadedScanId, details, modelVersionId, upload, createJob }) {
  let scanId = uploadedScanId;
  if (!scanId) {
    const scan = await upload(file, details);
    if (!scan?.id) throw new Error('The upload response did not contain a scan ID. Check the scan list before trying another upload.');
    scanId = scan.id;
  }

  try {
    const job = await createJob({ studyId: scanId, modelVersionId });
    if (!job?.runId) throw new Error('The service did not return an analysis run ID.');
    return { scanId, runId: job.runId };
  } catch (error) {
    throw new AnalysisJobCreationError(scanId, error);
  }
}
