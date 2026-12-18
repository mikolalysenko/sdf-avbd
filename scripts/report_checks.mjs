import assert from 'node:assert/strict';
import fs from 'node:fs';

// Keep measured values and thresholds together, including explicit
// skips. The counts must agree with the scenario and the summary.
export function reportChecks(file, scene, grid = false) {
  const text = fs.readFileSync(file, 'utf8');
  const checks = Array.from(text.matchAll(/^\s*\[(PASS|FAIL)\] (.+)$/gm), m => [m[1] === 'PASS', m[2]]);
  // Both checkers prepend a trajectory check to the scene's own checks.
  assert.equal(checks.length, scene.checks.length + 1, file);
  if (grid) assert.match(checks[0][1], /^all trajectory values finite: /, file);
  const status = checks.every(([ok]) => ok) ? 'PASS' : 'FAIL';
  const header = grid ? status + ' ' + scene.id + '.json ' : '=== ' + scene.id + ' (' + status + ')';
  assert.ok(text.startsWith(header), file);
  return checks;
}

export function jsonReport(value) {
  return JSON.stringify(value, null, 2)
    .replace(/\[\s+(true|false),\s+("[^\n]*")\s+\]/g, '[$1, $2]')
    .replace(/\[\s+(-?[\d.]+),\s+(-?[\d.]+)\s+\]/g, '[$1,$2]');
}
