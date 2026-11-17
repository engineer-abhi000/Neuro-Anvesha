import { apiRequest } from './api.js';

export async function uploadMri(file, { modality, scanDate }) {
  const body = new FormData();
  body.set('file', file);
  body.set('modality', modality);
  if (scanDate) body.set('scanDate', scanDate);
  return apiRequest('/studies', { method: 'POST', body });
}

export async function startClassification({ studyId, modelVersionId }) {
  return apiRequest('/classifications', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ studyId, modelVersionId }) });
}
export const getClassification = (runId, { signal } = {}) => apiRequest(`/classifications/${encodeURIComponent(runId)}`, { signal });
export const getModels = () => apiRequest('/models');
export const getModelPerformance = (modelId) => apiRequest(`/models/${encodeURIComponent(modelId)}/performance`);
export const getExperiments = () => apiRequest('/experiments?limit=100');
