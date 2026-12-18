import test from 'node:test';
import assert from 'node:assert/strict';
import { PlaybackBudget } from '../web/demo/playback.js';

test('Playback recovers from a cold start and intermittent browser stalls', () => {
  const budget = new PlaybackBudget();
  budget.observe(300);
  assert.equal(budget.steps, 1);
  for (let i = 0; i < 3; i++) {
    for (const time of [4, 33, 4.5, 82, 4, 12, 4, 76]) budget.observe(time);
    assert.equal(budget.steps, 6);
  }
});

test('Playback backs off after a sustained cost increase and resets between scenes', () => {
  const budget = new PlaybackBudget();
  for (let i = 0; i < 8; i++) budget.observe(1);
  assert.equal(budget.steps, 25);
  budget.observe(65);
  assert.equal(budget.steps, 25);
  budget.observe(60);
  assert.equal(budget.steps, 1);
  for (let i = 0; i < 8; i++) budget.observe(30);
  assert.equal(budget.steps, 1);
  budget.reset(102401);
  assert.equal(budget.steps, 2);
  budget.observe(7);
  assert.equal(budget.steps, 3);
  budget.reset(71);
  assert.equal(budget.steps, 8);
});

test('A timer tick below the browser clock resolution can at most double a batch', () => {
  const budget = new PlaybackBudget();
  budget.reset(102401);
  budget.observe(0);
  assert.equal(budget.steps, 2);
  budget.observe(0.001);
  assert.equal(budget.steps, 4);
});
