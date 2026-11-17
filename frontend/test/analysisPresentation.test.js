import assert from 'node:assert/strict';
import test from 'node:test';
import {
  analysisResultsPath,
  analysisStatusMessage,
  describeAnalysisFailure,
  getPredictionPresentation,
  isValidAnalysisRunId,
} from '../src/services/analysisPresentation.js';

const validResponse = {
  status: 'succeeded',
  result: {
    predictedClass: 'glioma', confidence: 0.82,
    classScores: [
      { class: 'glioma', score: 0.82 },
      { class: 'meningioma', score: 0.08 },
      { class: 'pituitary_tumor', score: 0.06 },
      { class: 'no_tumor', score: 0.04 },
    ],
  },
};

test('successful result presentation retains predicted class, confidence, and all class scores', () => {
  const result = getPredictionPresentation(validResponse);
  assert.equal(result.complete, true);
  assert.equal(result.predictedClass, 'glioma');
  assert.equal(result.confidence, 0.82);
  assert.equal(result.classScores.length, 4);
});

test('missing and malformed prediction fields are reported without estimating values', () => {
  assert.match(getPredictionPresentation({ status: 'succeeded' }).reason, /did not return prediction details/);
  const malformed = getPredictionPresentation({ status: 'succeeded', result: { ...validResponse.result, confidence: 12, classScores: [{ class: 'glioma', score: NaN }] } });
  assert.equal(malformed.complete, false);
  assert.equal(malformed.confidence, null);
  assert.deepEqual(malformed.classScores, []);
  assert.match(malformed.reason, /missing or invalid/);
});

test('known backend failure codes have specific copy and unknown codes retain server messages', () => {
  const expected = {
    ANALYSIS_UNSUPPORTED_INPUT: /Unsupported inference input/,
    ANALYSIS_PROVIDER_UNAVAILABLE: /Inference service unavailable/,
    ANALYSIS_MODEL_IDENTITY_MISMATCH: /Model identity could not be verified/,
    ANALYSIS_FAILED: /Analysis failed/,
  };
  for (const [code, title] of Object.entries(expected)) assert.match(describeAnalysisFailure({ code }).title, title);
  assert.equal(describeAnalysisFailure({ code: 'OTHER_ERROR', message: 'Server detail' }).message, 'Server detail');
  assert.equal(describeAnalysisFailure({}).message, 'The analysis could not be completed.');
});

test('known job statuses have clear status copy', () => {
  for (const status of ['queued', 'running', 'succeeded', 'failed']) assert.ok(analysisStatusMessage(status).length > 0);
  assert.match(analysisStatusMessage('queued'), /queued/i);
  assert.match(analysisStatusMessage('running'), /running/i);
});

test('only UUID run IDs produce dashboard and result navigation targets', () => {
  const runId = '84c2fb88-128e-47a6-92c3-9f235f3492d3';
  assert.equal(isValidAnalysisRunId(runId), true);
  assert.equal(analysisResultsPath(runId), `/classification-results?runId=${runId}`);
  for (const invalid of ['', '../private', 'not-a-uuid', null]) {
    assert.equal(isValidAnalysisRunId(invalid), false);
    assert.equal(analysisResultsPath(invalid), null);
  }
});
