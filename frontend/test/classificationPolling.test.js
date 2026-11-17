import assert from 'node:assert/strict';
import test from 'node:test';
import { createClassificationPoller } from '../src/services/classificationPolling.js';

class FakeScheduler {
  time = 0;
  nextId = 1;
  tasks = new Map();

  now = () => this.time;
  setTimeout = (callback, delay) => {
    const id = this.nextId++;
    this.tasks.set(id, { callback, due: this.time + Math.max(0, delay) });
    return id;
  };
  clearTimeout = (id) => { this.tasks.delete(id); };

  async advance(ms) {
    const target = this.time + ms;
    while (true) {
      const next = [...this.tasks.entries()].sort((a, b) => a[1].due - b[1].due || a[0] - b[0])[0];
      if (!next || next[1].due > target) break;
      this.tasks.delete(next[0]);
      this.time = next[1].due;
      next[1].callback();
      await flushMicrotasks();
    }
    this.time = target;
    await flushMicrotasks();
  }
}

async function flushMicrotasks() {
  for (let index = 0; index < 12; index += 1) await Promise.resolve();
}

function makePoller({ scheduler, fetchRun, onUpdate = () => {}, options = {} }) {
  return createClassificationPoller({
    runId: 'run-1', fetchRun, onUpdate, scheduler,
    pollIntervalMs: 2500, timeoutMs: 30_000, maxRetries: 3, ...options,
  });
}

const response = (status) => ({ runId: 'run-1', studyId: 'scan-1', modelVersionId: 'model-1', status, result: null, error: null });
const deferred = () => {
  let resolve;
  let reject;
  const promise = new Promise((res, rej) => { resolve = res; reject = rej; });
  return { promise, resolve, reject };
};

test('polls queued → running → succeeded and stops at the terminal state', async () => {
  const scheduler = new FakeScheduler();
  const statuses = ['queued', 'running', 'succeeded'];
  let calls = 0;
  const poller = makePoller({ scheduler, fetchRun: async () => response(statuses[calls++]) });

  poller.start();
  await scheduler.advance(0);
  assert.equal(poller.getState().phase, 'queued');
  await scheduler.advance(2500);
  assert.equal(poller.getState().phase, 'running');
  await scheduler.advance(2500);
  assert.equal(poller.getState().phase, 'succeeded');
  assert.equal(poller.getState().isPolling, false);
  assert.equal(scheduler.tasks.size, 0);
  assert.equal(calls, 3);
});

test('queued → failed is terminal and is not polled again', async () => {
  const scheduler = new FakeScheduler();
  let calls = 0;
  const poller = makePoller({ scheduler, fetchRun: async () => response(calls++ === 0 ? 'queued' : 'failed') });
  poller.start();
  await scheduler.advance(0);
  await scheduler.advance(2500);

  assert.equal(poller.getState().phase, 'failed');
  await scheduler.advance(10_000);
  assert.equal(calls, 2);
});

test('recovers from a transient network failure and continues polling', async () => {
  const scheduler = new FakeScheduler();
  let calls = 0;
  const poller = makePoller({ scheduler, fetchRun: async () => {
    calls += 1;
    if (calls === 1) throw new TypeError('network unavailable');
    return response('succeeded');
  } });
  poller.start();
  await scheduler.advance(0);
  assert.equal(poller.getState().phase, 'reconnecting');
  assert.equal(poller.getState().retryAttempts, 1);
  await scheduler.advance(1000);

  assert.equal(poller.getState().phase, 'succeeded');
  assert.equal(calls, 2);
});

test('stops automatic retries after the configured maximum', async () => {
  const scheduler = new FakeScheduler();
  let calls = 0;
  const poller = makePoller({ scheduler, fetchRun: async () => { calls += 1; throw new TypeError('offline'); } });
  poller.start();
  await scheduler.advance(0);
  await scheduler.advance(1000);
  await scheduler.advance(2000);
  await scheduler.advance(4000);

  assert.equal(calls, 4); // Initial request plus three retries.
  assert.equal(poller.getState().phase, 'reconnecting');
  assert.equal(poller.getState().retryExhausted, true);
  assert.equal(poller.getState().isPolling, false);
  assert.equal(scheduler.tasks.size, 1); // Only the overall timeout remains.
});

test('permanent application errors are not automatically retried', async () => {
  const scheduler = new FakeScheduler();
  let calls = 0;
  const poller = makePoller({ scheduler, fetchRun: async () => { calls += 1; throw Object.assign(new Error('not found'), { status: 404 }); } });
  poller.start();
  await scheduler.advance(0);
  await scheduler.advance(20_000);

  assert.equal(poller.getState().phase, 'error');
  assert.equal(poller.getState().error, 'not found');
  assert.equal(calls, 1);
  assert.equal(scheduler.tasks.size, 0);
});

test('overall timeout aborts an in-flight request without calling the job failed', async () => {
  const scheduler = new FakeScheduler();
  const pending = deferred();
  let signal;
  const poller = makePoller({ scheduler, fetchRun: async (_id, options) => { signal = options.signal; return pending.promise; }, options: { timeoutMs: 5000 } });
  poller.start();
  await scheduler.advance(0);
  await scheduler.advance(5000);

  assert.equal(poller.getState().phase, 'timed_out');
  assert.equal(poller.getState().data, null);
  assert.equal(signal.aborted, true);
  pending.resolve(response('succeeded'));
  await flushMicrotasks();
  assert.equal(poller.getState().phase, 'timed_out');
});

test('stop cancels pending work and stale responses cannot update a replacement run', async () => {
  const scheduler = new FakeScheduler();
  const stale = deferred();
  const oldUpdates = [];
  let oldSignal;
  const oldPoller = createClassificationPoller({
    runId: 'old-run', scheduler,
    fetchRun: async (_id, options) => { oldSignal = options.signal; return stale.promise; },
    onUpdate: (state) => oldUpdates.push(state),
  });
  oldPoller.start();
  await scheduler.advance(0);
  oldPoller.stop(); // Same cleanup invoked by the hook on run ID change or unmount.

  const newUpdates = [];
  const newPoller = createClassificationPoller({ runId: 'new-run', scheduler, fetchRun: async () => response('succeeded'), onUpdate: (state) => newUpdates.push(state) });
  newPoller.start();
  await scheduler.advance(0);
  stale.resolve(response('succeeded'));
  await flushMicrotasks();

  assert.equal(oldSignal.aborted, true);
  assert.equal(oldUpdates.some((state) => state.phase === 'succeeded'), false);
  assert.equal(newPoller.getState().runId, 'new-run');
  assert.equal(newPoller.getState().phase, 'succeeded');
  assert.equal(newUpdates.every((state) => state.runId === 'new-run'), true);
});

test('refresh during an in-flight poll queues one request without overlap', async () => {
  const scheduler = new FakeScheduler();
  const first = deferred();
  let calls = 0;
  let inFlight = 0;
  let maximumInFlight = 0;
  const poller = makePoller({ scheduler, fetchRun: async () => {
    calls += 1;
    inFlight += 1;
    maximumInFlight = Math.max(maximumInFlight, inFlight);
    try { return calls === 1 ? await first.promise : response('running'); }
    finally { inFlight -= 1; }
  } });
  poller.start();
  await scheduler.advance(0);
  assert.equal(poller.refresh(), true);
  assert.equal(calls, 1);
  first.resolve(response('queued'));
  await flushMicrotasks();
  await scheduler.advance(0);

  assert.equal(calls, 2);
  assert.equal(maximumInFlight, 1);
});

test('manual refresh resumes status polling after transient retry exhaustion', async () => {
  const scheduler = new FakeScheduler();
  let calls = 0;
  const poller = makePoller({ scheduler, fetchRun: async () => {
    calls += 1;
    if (calls < 5) throw new TypeError('offline');
    return response('running');
  } });
  poller.start();
  await scheduler.advance(0);
  await scheduler.advance(1000);
  await scheduler.advance(2000);
  await scheduler.advance(4000);
  assert.equal(poller.getState().retryExhausted, true);
  assert.equal(poller.refresh(), true);
  await scheduler.advance(0);
  assert.equal(calls, 5);
  assert.equal(poller.getState().phase, 'running');
  assert.equal(poller.getState().retryExhausted, false);
  poller.stop();
});
