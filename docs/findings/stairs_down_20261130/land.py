import numpy as np
z = np.load('hf.npz'); t, T, H, pt, prof = z['t'], z['T'], z['H'], z['pt'], z['prof']
xs = -0.8 + 0.1 * np.arange(17)
dt = np.gradient(t); vx = np.gradient(T[:, :, 0], axis=0) / dt[:, None]
k = 2; ker = np.ones(2 * k + 1) / (2 * k + 1); vx = np.stack([np.convolve(vx[:, f], ker, 'same') for f in (0, 1)], -1)
sel = (t > 854) & (t < 863)
def edges(tt):
    j0, j1 = np.searchsorted(pt, tt - 0.1), np.searchsorted(pt, tt + 0.3)
    p = np.median(prof[j0:j1], 0); p = p - p[8]
    out = []; lvl = 0.0
    for i in range(8, 16):
        if p[i + 1] < lvl - 0.07:          # a drop: edge where the profile crosses half way
            new = np.median(p[i + 1:min(i + 4, 17)]); half = 0.5 * (lvl + new)
            fr = (p[i] - half) / max(p[i] - p[i + 1], 1e-6); out.append((round(xs[i] + 0.1 * fr, 3), round(new - lvl, 3))); lvl = new
    return out, np.round(p[6:17], 2)
rows = []
for f in (0, 1):
    swing = False
    for i in np.where(sel)[0]:
        if vx[i, f] > 0.4: swing = True
        if swing and vx[i, f] < 0.05:
            swing = False
            E, p = edges(t[i])
            rows.append((t[i], "LR"[f], H[i, f, 0], T[i, f, 0], E))
for r in sorted(rows):
    print("%.2f %s heel %+.2f toe %+.2f edges %s" % (r[0], r[1], r[2], r[3], r[4]))
