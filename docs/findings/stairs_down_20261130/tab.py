import numpy as np, pandas as pd
pc = pd.read_csv('/home/stickbot/x2_robot_logs/run_20261130_2356_s3all8_27000_stairs/run_20261130_234515/policy.csv', on_bad_lines='skip')
pc = pc[(pc.t > 790) & (pc.t < 880)].reset_index(drop=True)
plan = pc[['plan%d' % i for i in range(187)]].values.reshape(-1, 17, 11); prof = np.median(plan[:, :, 3:8], 2)
o = np.load('odo2.npz'); t = o['t']; Y = o['YAW']
c, s = np.cos(Y), np.sin(Y)
def hf(r):  # world-rot -> heading frame x
    return np.stack((c[:, None] * r[..., 0] + s[:, None] * r[..., 1], -s[:, None] * r[..., 0] + c[:, None] * r[..., 1], r[..., 2]), -1)
T, H = hf(o['relT']), hf(o['relH'])
np.savez('hf.npz', t=t, T=T, H=H, pt=pc.t.values, prof=prof, plan=plan)
import sys
a, b = float(sys.argv[1]), float(sys.argv[2])
for tt in np.arange(a, b, 0.2):
    i = np.searchsorted(t, tt); j = np.searchsorted(pc.t.values, tt)
    print("%.1f" % tt, " ".join("%+.2f" % v for v in prof[j, 6:17] - prof[j, 8]), "| L h%+.2f t%+.2f z%.2f | R h%+.2f t%+.2f z%.2f" % (H[i, 0, 0], T[i, 0, 0], min(H[i, 0, 2], T[i, 0, 2]), H[i, 1, 0], T[i, 1, 0], min(H[i, 1, 2], T[i, 1, 2])))
