"""Project saved centres onto the original brick courses, after verification.

python scripts/collisions/displacements.py OUTPUT_STEM > displacements.json
"""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
import verify

stem = Path(sys.argv[1])
path = root / 'scenarios' / (stem.name + '.json')
verify.check_scenario_integrity(path)
data = json.loads(path.read_bytes())
scene = verify.ScenarioModel(data, str(path))
trajectory = verify.TrajectoryData(scene, str(stem))
test = next(c for c in data['checks'] if c['type'] == 'displaced_count')
grid = next(b for b in data['bodies'] if b.get('generator') == 'grid_3d')
assert scene.dynamic[0].name == 'wrecker'
nx, ny, nz = grid['count']
assert len(scene.dynamic) == 1 + nx * ny * nz
start, _ = verify.batch_rigid_com(trajectory, scene.dynamic, 0)
frames = []
for i in range(scene.n_frames):
    centers, _ = verify.batch_rigid_com(trajectory, scene.dynamic, i)
    shifted = np.linalg.norm(centers - start, axis=1) >= test['min_displacement']
    # expand_body_specs numbers each original grid with z varying fastest.
    mask = shifted[1:].reshape(nx, ny, nz)
    depth = mask.sum(axis=(1, 2))
    counts = mask.sum(axis=0)
    frames.append(dict(
        wrecker=bool(shifted[0]), bricks=int(mask.sum()),
        depth=depth.tolist(),
        face=[[int(y), int(z), int(counts[y, z])] for y, z in zip(*np.nonzero(counts))],
    ))
print(json.dumps(dict(
    trajectory_sha256=hashlib.sha256(stem.with_suffix('.bin').read_bytes()).hexdigest(),
    fps=scene.output_hz, threshold=test['min_displacement'], dimensions=grid['count'],
    frames=frames,
), separators=(',', ':')))
