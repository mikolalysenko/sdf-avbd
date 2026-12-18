#!/usr/bin/env python3
"""Archive the measured thread trajectories and recheck the published hashes."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('run', type=Path, help='First run directory from scripts/run_results.sh')
parser.add_argument('output', type=Path)
parser.add_argument('--results', type=Path, default=root / 'web/data/results.json')
args = parser.parse_args()
results = json.loads(args.results.read_bytes())
assert (args.run / 'revision').read_text().strip() == results['commit']
assert results['environment']['sleeping'] is False
rows = {row['id']: row for row in results['scenes']}
files = {}
instructions = ['From the source checkout, unzip the archive and run these commands.', '']
for name in ('04_vthread_nut_and_bolt', 'opposed_threads', 'reversing_thread'):
    row = rows[name]
    run = row['runs'][0]
    assert run['pass'] and not run['sim_failed']
    for suffix in ('.json', '.bin', '.verify.txt'):
        files[name + suffix] = (args.run / (name + suffix)).read_bytes()
    header = json.loads(files[name + '.json'])
    assert header['format'] == 'sdp-trajectory-bin-1'
    assert header['scenario_id'] == name and header['binary_file'] == name + '.bin'
    stats = header['stats']
    assert stats['sleeping_enabled'] is False
    assert stats['gpu_device'] == results['environment']['gpu']
    assert stats['total_steps'] == run['steps']
    assert round(stats['step_ms_nosleep_p50'], 4) == run['step_ms_p50']
    assert hashlib.sha256(files[name + '.bin']).hexdigest() == run['trajectory_sha256']
    log = files[name + '.verify.txt']
    assert log.startswith(f'=== {name} (PASS)'.encode())
    assert b'[FAIL]' not in log and log.count(b'[PASS]') == run['total']
    instructions.append(f"uv run --with numpy python3 verify.py check {row['file']} threads/{name}")
files['README.txt'] = ('\n'.join(instructions) + '\n').encode()
files['SHA256SUMS'] = ''.join(f'{hashlib.sha256(data).hexdigest()}  {path}\n' for path, data in files.items()).encode()
with ZipFile(args.output, 'x', compression=ZIP_DEFLATED) as archive:
    for path, data in files.items():
        archive.writestr('threads/' + path, data)
