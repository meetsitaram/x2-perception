"""Per swing near each 4x4: the planner's landing target for that foot (at lift-off, mid-swing, just before touch-down) vs where the
foot actually came down / was stopped. Toe-front x relative to the near face (+ = beyond the face), sole height."""
import sys, numpy as np, mujoco
sys.path.insert(0, '.'); import plot_approach as PA, planner_vs_feet as PV
xml, rd = sys.argv[1], sys.argv[2]
m = mujoco.MjModel.from_xml_path(xml)
t, q, fl, fa, tp = PA.load(rd); fl = PA.debounce(fl)
tip, heel, low, verts, cons = PA.replay(m, t, q)
bb = PV.read_bb(rd); off = PV.align(m, t, q, bb); ts = bb['t'] - off
ii = np.clip(np.searchsorted(t, ts), 0, len(t) - 1)
px, pz = q[ii, 0], q[ii, 2]; w, x_, y_, z_ = q[ii, 3], q[ii, 4], q[ii, 5], q[ii, 6]
yaw = np.arctan2(2 * (w * z_ + x_ * y_), 1 - 2 * (y_ * y_ + z_ * z_))
ZF = 0.073
def plan_at(f, tq):
    i = int(np.clip(np.searchsorted(ts, tq), 0, len(ts) - 1))
    if bb['occ'][i, f] <= 0.5: return None
    tx, ty, tz = bb['tg'][i, f]
    return px[i] + np.cos(yaw[i]) * tx - np.sin(yaw[i]) * ty + 0.159, pz[i] + tz - ZF
for k, bx in enumerate(PA.BEAMS):
    face = bx - PA.HW; out = []
    for f in (0, 1):
        c = fl[:, f]; ups = np.where(c[:-1] & ~c[1:])[0] + 1; downs = np.where(~c[:-1] & c[1:])[0] + 1
        for u in ups:
            dd = downs[downs > u]
            if not len(dd): continue
            dn = dd[0]
            x0 = tip[u, f, 0]
            if not (face - 0.9 < x0 < face + 0.05): continue
            hit = [cc for cc in cons if u <= cc[0] <= dn and cc[1] == f and abs(cc[3] - bx) < 0.3 and cc[2] == 'face']
            p = [plan_at(f, t[u] + 0.04), plan_at(f, (t[u] + t[dn]) / 2), plan_at(f, t[dn] - 0.04)]
            fmt = lambda v: '-' if v is None else '%+5.1f cm @h%3.0f' % ((v[0] - face) * 100, v[1] * 100)
            out.append((t[u], '%s swing %.2f-%.2f s: from toe %+5.1f | planned at lift-off %s, mid %s, end %s | actual end toe %+5.1f h%3.0f%s' % (
                PV.FOOT[f][0].upper(), t[u], t[dn], (x0 - face) * 100, fmt(p[0]), fmt(p[1]), fmt(p[2]), (tip[dn, f, 0] - face) * 100,
                (tip[dn, f, 1] - 0.0) * 100, ' | FACE HIT at toe %+.1f h%.0f' % ((hit[0][3] - face) * 100, hit[0][4] * 100) if hit else '')))
    print('4x4 #%d' % (k + 1)); [print('   ' + s) for _, s in sorted(out)]
