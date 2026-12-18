import assert from 'node:assert/strict';
import { fileURLToPath } from 'node:url';
import test from 'node:test';
import { checkoutInfo, cleanRevision } from '../src/revision.js';

test('An unpacked app cannot inherit a parent repository’s commit or message', async () => {
  // This directory is inside the repository, just like a release extracted under a checkout.
  const nested = fileURLToPath(new URL('.', import.meta.url));
  const info = await checkoutInfo(nested);
  assert.equal(info.commit, 'working');
  assert.equal(info.subject, 'uncommitted');
  assert.ok(Number.isFinite(Date.parse(info.timestamp)));
  assert.throws(() => cleanRevision(nested), /Expected a Git checkout/);
});

test('Live tabs share a pending Git lookup and the next poll starts a fresh one', async () => {
  const root = fileURLToPath(new URL('..', import.meta.url));
  const first = checkoutInfo(root);
  assert.ok(first instanceof Promise);
  assert.equal(checkoutInfo(root), first);
  const info = await first;
  assert.match(info.commit, /^(working|[0-9a-f]{4,40})$/);
  assert.ok(Number.isFinite(Date.parse(info.timestamp)));
  const next = checkoutInfo(root);
  assert.notEqual(next, first);
  await next;
});
