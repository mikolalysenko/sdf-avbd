"""Extra oracles for the showcase scenes in examples/ that verify.py's check types cannot express.

usage:  uv run --with numpy python3 scripts/example_oracles.py examples/NAME.json OUTPUT_STEM

Dispatches on the scenario id. Uses verify.py's own scenario and trajectory readers, so poses of kinematic and
deformable bodies are handled the same way as in the official checks.
"""
import json, math, sys
import numpy as np
from verify_loader import V

scn_path, stem = sys.argv[1], sys.argv[2]
raw = json.load(open(scn_path))
scn = V.ScenarioModel(raw, scn_path)
tr = V.TrajectoryData(scn, stem)
T = np.asarray(scn.times); NF = len(T)
sid = scn.id


def raw_shape(body_raw):
    s = body_raw['shape']
    return raw.get('shapes', {})[s] if isinstance(s, str) else s


# ---- ring topology -------------------------------------------------------------------------------------------
def ring_radius(spec):
    if spec.get('type') == 'torus': return float(spec['R'])
    if spec.get('type') == 'expr' and 'major' in spec.get('vars', {}): return float(spec['vars']['major'])
    return None


def gauss_link(c1, c2):
    d1 = np.roll(c1, -1, 0) - c1; d2 = np.roll(c2, -1, 0) - c2
    m1 = c1 + 0.5*d1; m2 = c2 + 0.5*d2
    r = m1[:, None, :] - m2[None, :, :]
    cr = np.cross(d1[:, None, :], d2[None, :, :])
    return float(np.sum(np.einsum('ijk,ijk->ij', r, cr)/np.linalg.norm(r, axis=2)**3)/(4*np.pi))


def ring_topology():
    raws = V.expand_body_specs(raw['bodies'])
    rings = [(scn.by_name[b['name']], ring_radius(raw_shape(b))) for b in raws]
    rings = [(b, R) for b, R in rings if R]
    th = np.linspace(0, 2*np.pi, 40, endpoint=False)
    def curves(k):
        C, ctr = [], []
        for b, R in rings:
            X = np.stack([R*np.cos(th), R*np.sin(th), 0*th], 1)
            pw = V.body_world_pts(b, tr.state(b, k), X)
            C.append(pw); ctr.append(pw.mean(0))
        return C, np.array(ctr)
    def links(k):
        C, ctr = curves(k)
        Rm = np.array([R for _, R in rings])
        out = {}
        # candidate pairs: centres closer than the sum of radii (times a stretch allowance)
        order = np.argsort(ctr[:, 0])
        cs = ctr[order]
        for a in range(len(order)):
            i = order[a]
            for bidx in range(a + 1, len(order)):
                j = order[bidx]
                if cs[bidx, 0] - cs[a, 0] > 1.6*(Rm[i] + Rm[j]): break
                if np.linalg.norm(ctr[i] - ctr[j]) < 1.6*(Rm[i] + Rm[j]):
                    lk = int(round(gauss_link(C[i], C[j])))
                    if lk != 0: out[(min(i, j), max(i, j))] = lk
        return out
    L0 = links(0)
    print(f'{sid}: {len(rings)} rings, {len(L0)} interlocked pairs at t = 0')
    worst = 0
    for k in sorted(set([NF//8, NF//4, NF//2, 3*NF//4, NF - 1])):
        Lk = links(k)
        lost = [p for p in L0 if p not in Lk]
        flipped = [p for p in L0 if p in Lk and Lk[p] != L0[p]]
        gained = [p for p in Lk if p not in L0]
        worst = max(worst, len(lost) + len(flipped) + len(gained))
        names = ', '.join(f'{rings[i][0].name}-{rings[j][0].name}' for i, j in (lost + gained)[:6])
        print(f'  t = {T[k]:5.2f} s: {len(Lk)} interlocks, lost {len(lost)}, reversed {len(flipped)}, new {len(gained)}' + (f'   [{names}{" ..." if len(lost) + len(gained) > 6 else ""}]' if names else ''))
    print('  RESULT:', 'topology preserved' if worst == 0 else f'TOPOLOGY CHANGED (up to {worst} pair changes in a sampled frame)')


# ---- per-scene oracles ---------------------------------------------------------------------------------------
def burr():
    for tag in ('untouched', 'struck', 'thrown'):
        bs = [scn.by_name[f'{tag}_{k}'] for k in range(6)]
        def dmat(k):
            P = np.array([tr.state(b, k)[0] for b in bs])
            return np.linalg.norm(P[:, None] - P[None], axis=2)
        D0 = dmat(0)
        worst = max(float(np.max(np.abs(dmat(k) - D0))) for k in range(0, NF, 4))
        end = float(np.max(np.abs(dmat(NF - 1) - D0)))
        vmax = max(float(np.linalg.norm(tr.state(b, NF - 1)[2])) for b in bs)
        print(f'  {tag:9s}: largest change of a piece-to-piece distance: {worst*1e3:7.2f} mm over the run, {end*1e3:7.2f} mm at the end; fastest piece at the end {vmax*1e3:.2f} mm/s')
    print('  reference (original engine, 12 s): untouched 2.6-4.2 mm, struck 2.8-3.9 mm, thrown 2.6-6.1 mm; play is 2 mm per joint')


def rod():
    d = np.array([-1.0, 0.0, 1.0])/math.sqrt(2); c0 = np.array([0.0, 0.0, 2.0])
    for i in range(3):
        b = scn.by_name[f'ring_{i}']
        for k in (NF//2, NF - 1):
            p = tr.state(b, k)[0] - c0
            along = float(p @ d); off = float(np.linalg.norm(p - along*d))
            ok = off <= 0.12 and abs(along) <= math.sqrt(2)
            print(f'  ring_{i} t = {T[k]:.1f}: {off*1e3:7.1f} mm off the rod axis, {along:+.3f} m along it  -> {"threaded" if ok else "NOT THREADED"}')


def raceways():
    n = len(scn.dynamic)//2
    errs, rates, e_end = [], [], []
    for i in range(n):
        ring, bead = scn.by_name[f'ring{i}'], scn.by_name[f'bead{i}']
        rel = np.array([tr.state(bead, k)[0] - tr.state(ring, k)[0] for k in range(NF)])
        sep = np.array([np.linalg.norm(r) for r in rel])
        errs.append(float(np.max(np.abs(sep - 0.071))))
        ang = np.unwrap(np.arctan2(rel[:, 1], rel[:, 0]))
        rates.append((ang[-1] - ang[0])/(T[-1] - T[0])/(2*np.pi))
        e_end.append(max(abs(tr.state(bead, k)[0][2]) for k in range(NF)))
    rates = np.array(rates)
    print(f'  {n} raceways: worst |bead-ring distance - 71 mm| = {max(errs)*1e3:.3f} mm (median {np.median(errs)*1e3:.3f} mm)')
    print(f'  lap rate (turns/s): initial +-{abs(float(np.linalg.norm(scn.by_name["bead0"].vel0))/(0.625*0.071*2*np.pi)):.3f}; measured |rate| min {np.min(np.abs(rates)):.4f}, median {np.median(np.abs(rates)):.4f}, max {np.max(np.abs(rates)):.4f}')
    print(f'  worst out-of-plane bead drift {max(e_end)*1e3:.3f} mm')


def marbles():
    deck = scn.by_name['conveyor']
    c, R, v, w, _, _ = tr.state(deck, NF - 1)
    n = R[:, 2]
    top = 0.045
    slips, gaps, lost = [], [], 0
    for b in scn.dynamic:
        cb, Rb, vb, wb, _, _ = tr.state(b, NF - 1)
        r = float(raw_shape(next(x for x in raw['bodies'] if x['name'] == b.name))['r'])
        h = float((cb - c) @ n) - top
        if h > r + 0.01 or h < 0: lost += 1; continue
        vc = vb + np.cross(wb, -r*n) - v
        slips.append(float(np.linalg.norm(vc - (vc @ n)*n))); gaps.append(h - r)
    slips = np.array(slips); gaps = np.array(gaps)
    print(f'  {len(slips)} marbles on the belt at t = {T[-1]:.1f} s ({lost} airborne or lost)')
    print(f'  contact-point slip speed: median {np.median(slips)*1e3:.2f} mm/s, 95th pct {np.percentile(slips, 95)*1e3:.2f} mm/s, max {slips.max()*1e3:.2f} mm/s (0 = rolling without slipping)')
    print(f'  height error above belt: min {gaps.min()*1e3:+.3f} mm, max {gaps.max()*1e3:+.3f} mm')


def pendulums():
    g = 9.81; Rr, rr = 0.018, 0.004
    kappa = 0.75*(Rr*Rr/2 + 5*rr*rr/8) + 0.25*(Rr*Rr + 0.75*rr*rr) + Rr*Rr
    k_ell = math.sin(0.65/2); Kc = math.pi/2*(1 + k_ell**2/4 + 9*k_ell**4/64 + 25*k_ell**6/256)
    errs = []; amps = []
    for j in raw['joints']:
        b = scn.by_name[j['b']]; shaft = np.array(j['axis_a'], float); pin = np.array(j['pa'], float)
        slope = math.atan2(shaft[2], shaft[0])
        Tref = 2*math.pi/math.sqrt(g*math.cos(slope)*Rr/kappa)*Kc/(math.pi/2)
        # swing coordinate: component of the centre offset along (shaft x down-projected) direction
        down = np.array([0.0, 0.0, -1.0]); dperp = down - (down @ shaft)*shaft; dperp /= np.linalg.norm(dperp)
        side = np.cross(shaft, dperp)
        q = np.array([(tr.state(b, k)[0] - pin) @ side for k in range(NF)])
        zc = np.nonzero((q[:-1] < 0) & (q[1:] >= 0))[0]
        if len(zc) < 3: errs.append(float('nan')); continue
        tz = T[zc] + (T[zc + 1] - T[zc])*(-q[zc])/(q[zc + 1] - q[zc])
        Tm = float(np.mean(np.diff(tz)))
        errs.append(Tm/Tref - 1); amps.append(float(np.max(np.abs(q[-60:]))/np.max(np.abs(q[:60]))))
    errs = np.array(errs)
    print(f'  {len(errs)} pendulums: measured mean period vs elliptic-integral reference: median error {np.nanmedian(errs)*100:+.3f} %, worst {errs[np.nanargmax(np.abs(errs))]*100:+.3f} %, no-swing count {int(np.isnan(errs).sum())}')
    print(f'  swing amplitude kept over the run (last second / first second): median {np.median(amps):.3f}, min {np.min(amps):.3f}')
    print('  note: periods fall as amplitude decays, so a damped pendulum reads a few % fast against the 0.65 rad reference')


if sid.startswith('burr_puzzle'): burr()
elif sid == 'rings_on_tilted_rod': rod()
elif sid.startswith('ring_raceways'): raceways()
elif sid == 'marble_conveyor': marbles()
elif sid == 'pendulum_wave': pendulums()
elif sid in ('linked_rings_chain', 'heavy_tip_torus_chain', 'torus_chainmail_drape') or sid.startswith('chainmail'): ring_topology()
else: print(f'{sid}: no extra oracle; use verify.py check')
