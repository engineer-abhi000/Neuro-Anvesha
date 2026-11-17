import assert from 'node:assert/strict';
import test from 'node:test';
import {
  AnalysisJobCreationError,
  createInFlightGate,
  eligibleModelsFromList,
  isEligibleModelSelection,
  loadEligibleModels,
  submitAnalysis,
} from '../src/services/analysisWorkflow.js';
import { validateMriFile } from '../src/services/validation.js';

test('only active model records with IDs are eligible', () => {
  const models = eligibleModelsFromList({ items: [
    { id: 'active-id', name: 'Any architecture', status: 'active' },
    { id: 'inactive-id', name: 'Eligible-looking name', status: 'inactive' },
    { name: 'missing id', status: 'active' },
    { id: 'unknown-id', status: 'available' },
  ] });

  assert.deepEqual(models.map((model) => model.id), ['active-id']);
  assert.equal(isEligibleModelSelection(models, 'active-id'), true);
  assert.equal(isEligibleModelSelection(models, 'inactive-id'), false);
  assert.deepEqual(eligibleModelsFromList({ items: [] }), []);
  assert.deepEqual(eligibleModelsFromList({}), []);
});

test('model loading failure can be retried and returns active models on recovery', async () => {
  let calls = 0;
  const fetchModels = async () => {
    calls += 1;
    if (calls === 1) throw new Error('temporary network error');
    return { items: [{ id: 'active', status: 'active' }, { id: 'inactive', status: 'inactive' }] };
  };

  await assert.rejects(loadEligibleModels(fetchModels), /temporary network error/);
  assert.deepEqual(await loadEligibleModels(fetchModels), [{ id: 'active', status: 'active' }]);
  assert.equal(calls, 2);
});

test('JPEG and PNG files are accepted when extension and MIME agree', () => {
  assert.equal(validateMriFile({ name: 'scan.jpg', type: 'image/jpeg', size: 10 }), '');
  assert.equal(validateMriFile({ name: 'scan.jpeg', type: 'application/octet-stream', size: 10 }), '');
  assert.equal(validateMriFile({ name: 'scan.png', type: 'image/png', size: 10 }), '');
});

test('DICOM and invalid or mismatched image files are rejected', () => {
  assert.match(validateMriFile({ name: 'scan.dcm', type: 'application/dicom', size: 10 }), /may be stored.*JPEG and PNG.*only/i);
  assert.match(validateMriFile({ name: 'scan.png', type: 'application/dicom', size: 10 }), /DICOM.*may be stored/i);
  assert.match(validateMriFile({ name: 'scan.gif', type: 'image/gif', size: 10 }), /JPEG.*PNG/i);
  assert.match(validateMriFile({ name: 'scan.jpg', type: 'image/png', size: 10 }), /do not match/i);
  assert.match(validateMriFile({ name: 'scan.png', type: 'image/png', size: 0 }), /empty/i);
  assert.match(validateMriFile({ name: 'scan.png', type: 'image/png', size: 100 * 1024 * 1024 + 1 }), /100 MB/i);
});

test('in-flight gate suppresses duplicate submissions until the active request settles', async () => {
  const gate = createInFlightGate();
  let calls = 0;
  let release;
  const first = gate.run(() => {
    calls += 1;
    return new Promise((resolve) => { release = resolve; });
  });
  await Promise.resolve();
  const second = await gate.run(async () => { calls += 1; });

  assert.equal(second, false);
  assert.equal(calls, 1);
  release();
  assert.equal(await first, true);
});

test('job creation failure retains uploaded scan ID and retry does not upload again', async () => {
  let uploadCalls = 0;
  let jobCalls = 0;
  const upload = async () => { uploadCalls += 1; return { id: 'scan-123' }; };
  const createJob = async () => {
    jobCalls += 1;
    if (jobCalls === 1) throw new Error('model service unavailable');
    return { runId: 'run-456' };
  };

  await assert.rejects(
    submitAnalysis({ file: {}, uploadedScanId: '', details: {}, modelVersionId: 'model-1', upload, createJob }),
    (error) => error instanceof AnalysisJobCreationError && error.scanId === 'scan-123' && /model service unavailable/.test(error.message),
  );
  assert.equal(uploadCalls, 1);

  const result = await submitAnalysis({ file: {}, uploadedScanId: 'scan-123', details: {}, modelVersionId: 'model-1', upload, createJob });
  assert.deepEqual(result, { scanId: 'scan-123', runId: 'run-456' });
  assert.equal(uploadCalls, 1);
  assert.equal(jobCalls, 2);
});
