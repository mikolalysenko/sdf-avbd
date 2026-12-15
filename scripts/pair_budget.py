"""Per-pair momentum and energy budget for zero-gravity pair scenes (ring_raceways*, lobed_rotors, gyroid_interlock_*).
usage: pair_budget.py SCENARIO.json STEM"""
import json, re, sys
import numpy as np
from verify_loader import V
raw = json.load(open(sys.argv[1])); scn = V.ScenarioModel(raw, sys.argv[1]); tr = V.TrajectoryData(scn, sys.argv[2])
dyn = scn.dynamic; NF = len(scn.times)
groups = {}
for b in dyn:
    key = re.sub(r'^[a-z_]+?_?(\d+)$', r'\1', b.name) if re.search(r'\d', b.name) else 'pair'
    groups.setdefault(key, []).append(b)
g0 = np.zeros(3)
rows = []
for key, bs in groups.items():
    if len(bs) != 2: continue
    p0 = [V.body_momentum(b, tr.state(b, 0))[0] for b in bs]
    pmag = max(np.linalg.norm(p) for p in p0)
    dP = max(np.linalg.norm(sum(V.body_momentum(b, tr.state(b, k))[0] for b in bs) - sum(p0)) for k in range(0, NF, max(1, NF//40)))
    E0 = sum(V.body_energy(b, tr.state(b, 0), g0) for b in bs); E1 = sum(V.body_energy(b, tr.state(b, NF - 1), g0) for b in bs)
    rows.append((dP/pmag, E1/E0))
rows = np.array(rows).reshape(-1, 2)
print('%s: %d pairs' % (scn.id, len(rows)))
print('  net momentum error of a pair / one body\'s initial momentum: median %.3f, 90th pct %.3f, max %.3f   (0 = conserved)' % (np.median(rows[:, 0]), np.percentile(rows[:, 0], 90), rows[:, 0].max()))
print('  kinetic energy kept at the end: median %.3f, min %.3f, max %.3f' % (np.median(rows[:, 1]), rows[:, 1].min(), rows[:, 1].max()))
