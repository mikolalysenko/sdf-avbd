// Source archives may be unpacked inside another checkout. Never take that
// repository's commit message for the demo or its revision for a measurement.
import { execFile, execFileSync } from 'node:child_process';
import { promisify } from 'node:util';
import { existsSync } from 'node:fs';
import { join } from 'node:path';

function gitArgs(root, args) {
  if (!existsSync(join(root, '.git'))) throw new Error('Expected a Git checkout at ' + root);
  return ['--git-dir=.git', '--work-tree=.', ...args];
}

function git(root, ...args) {
  return execFileSync('git', gitArgs(root, args), {
    cwd: root, encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'],
  }).trim();
}

const run = promisify(execFile);
const pending = new Map();

// Several live tabs can ask for the revision while another scene loads.
// Share the current lookup, then let the next poll observe a new commit.
export function checkoutInfo(root) {
  if (!pending.has(root)) {
    pending.set(root, readCheckout(root).finally(() => pending.delete(root)));
  }
  return pending.get(root);
}

async function readCheckout(root) {
  try {
    const args = gitArgs(root, ['log', '-1', '--no-show-signature', '--format=%h%x00%s%x00%cI']);
    const { stdout } = await run('git', args, { cwd: root, encoding: 'utf8' });
    const [commit, subject, timestamp] = stdout.trim().split('\0');
    return { commit, subject, timestamp };
  } catch {
    return { commit: 'working', subject: 'uncommitted', timestamp: new Date().toISOString() };
  }
}

export function cleanRevision(root = '.') {
  if (git(root, 'status', '--porcelain', '--untracked-files=no')) {
    throw new Error('Use a clean checkout at ' + root);
  }
  return git(root, 'rev-parse', '--short', 'HEAD');
}
