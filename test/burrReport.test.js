import assert from 'node:assert/strict';
import test from 'node:test';
import { puzzleMotion } from '../scripts/burr_report.mjs';

function puzzleRun() {
  const bodies = ['untouched', 'struck', 'thrown'].flatMap(key =>
    Array.from({ length: 6 }, (_, i) => ({ name: key + '_' + i })));
  bodies.splice(6, 0, { name: 'ball' });
  const frames = Array.from({ length: 5 }, (_, i) => {
    const frame = new Float64Array(bodies.length * 13);
    for (const [k, b] of bodies.entries()) {
      // Turn the assembly and translate it. An unrelated ball passes by.
      const pos = Number(b.name.at(-1)) || 0;
      frame[k*13 + i % 3] = b.name === 'ball' ? i * 80 : pos + i;
    }
    return frame;
  });
  frames[1][12*13+1] -= 0.004;
  frames[2][13*13+2] -= 0.002;
  frames[4][2*13+1] += 0.003;
  return { raw: { duration: 1, output_hz: 4 }, bodies, times: [0, .25, .5, .75, 1], framesFrom: () => frames };
}

test('Puzzle traces measure both compression and separation at every frame in millimetres', () => {
  const { groups, hz, change_mm } = puzzleMotion(puzzleRun());
  assert.deepEqual(groups, ['untouched', 'struck', 'thrown']);
  assert.equal(hz, 4);
  assert.deepEqual(change_mm, [[0,0,0], [0,4,0], [0,0,2], [0,0,0], [3,0,0]]);
});

test('Puzzle traces reject missing pieces, skipped frames and invalid positions', () => {
  for (const change of [
    tr => { tr.bodies[4].name = 'unknown'; },
    tr => { tr.framesFrom().pop(); },
    tr => { tr.times[1] = 0.5; },
    tr => { tr.framesFrom()[2][13] = NaN; },
  ]) {
    const tr = puzzleRun();
    change(tr);
    assert.throws(() => puzzleMotion(tr));
  }
});
