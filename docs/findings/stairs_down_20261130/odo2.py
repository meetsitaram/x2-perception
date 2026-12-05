import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
z = np.load('real_odo_772_1428.npz'); t = z['qt']; sel = (t > 790) & (t < 885)
t = t[sel]; TIP, HEEL, P, YAW, kn = z['TIP'][sel], z['HEEL'][sel], z['P'][sel], z['YAW'][sel], z['kn'][sel]
relT, relH = TIP - P[:, None], HEEL - P[:, None]; mid = 0.5 * (relT + relH)
hd = np.stack((np.cos(YAW), np.sin(YAW)), -1)
dt = np.gradient(t)
vrel = np.gradient(mid, axis=0) / dt[:, None, None]
k = 3; ker = np.ones(2 * k + 1) / (2 * k + 1)
vf = np.stack([np.convolve((vrel[:, f, :2] * hd).sum(-1), ker, 'same') for f in (0, 1)], -1)
vz = np.stack([np.convolve(vrel[:, f, 2], ker, 'same') for f in (0, 1)], -1)
sp = np.stack([np.convolve(np.linalg.norm(vrel[:, f], axis=-1), ker, 'same') for f in (0, 1)], -1)
# stance: the foot whose relative velocity is closer to minus the other's ... use: lower |v_z| and backward-or-slower forward motion
score = vf + 2.0 * np.abs(vz)       # swing foot: forward and vertical motion relative to pelvis
st = np.zeros(len(t), int); s = 0
for i in range(len(t)):
    o = 1 - s
    if score[i, o] < score[i, s] - 0.08: s = o
    st[i] = s
Pn = np.zeros_like(P); Pn[0] = [0, 0, 0]
for i in range(1, len(t)):
    Pn[i] = Pn[i - 1] - (mid[i, st[i]] - mid[i - 1, st[i]])
np.savez('odo2.npz', t=t, Pn=Pn, st=st, relT=relT, relH=relH, YAW=YAW, kn=kn, vz=vz, vf=vf)
fig, ax = plt.subplots(3, 1, figsize=(18, 10), sharex=True)
for f, c in ((0, 'C1'), (1, 'C2')):
    ax[0].plot(t, Pn[:, 2] + relH[:, f, 2], c, lw=.7); ax[0].plot(t, Pn[:, 2] + relT[:, f, 2], c + '--', lw=.5)
ax[0].plot(t, Pn[:, 2] - 0.7, 'k', lw=1)
ax[1].plot(t, st); ax[1].plot(t, kn[:, 0] / kn.max(), lw=.5); ax[1].plot(t, kn[:, 1] / kn.max(), lw=.5)
ax[2].plot(t, Pn[:, 0], label='x'); ax[2].plot(t, Pn[:, 1], label='y'); ax[2].legend()
for a in ax: a.grid(alpha=.3)
plt.savefig('odo2.png', dpi=60)
