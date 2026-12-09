"""Stride metrics from a blackbox run (robot or deploy sim): while walking (pad deadman on and |cmd| > 0.1 in tick.csv), d = left - right
hip pitch; swing amplitude = median peak-to-peak of d per cycle (deg); steps/s = 2 x cycles per second (zero crossings of d - mean).
Optional pose.csv (sim): forward speed and progress. usage: stride.py BB_DIR [POSE_CSV] [T0 T1]"""
import sys, numpy as np
def rd(f):
    h = open(f).readline().strip().split(","); return h, np.genfromtxt(f, delimiter=",", skip_header=1, invalid_raise=False, usecols=None, dtype=float, filling_values=np.nan)
def stride(bb, t0=None, t1=None):
    th, T = rd(bb + "/tick.csv"); jh, J = rd(bb + "/joint_pos.csv")
    tt = T[:, 0]; on = (T[:, th.index("deadman")] > 0) & (np.hypot(T[:, th.index("vx")], T[:, th.index("vy")]) > 0.1)
    jt = J[:, 0]; k = np.clip(np.searchsorted(tt, jt), 0, len(tt) - 1); w = on[k]
    if t0 is not None: w &= (jt >= t0) & (jt <= t1)
    d = np.degrees(J[:, jh.index("left_hip_pitch_joint")] - J[:, jh.index("right_hip_pitch_joint")])
    if w.sum() < 50: return dict(err="walking samples %d" % w.sum())
    # contiguous walking segments
    idx = np.where(w)[0]; segs = np.split(idx, np.where(np.diff(idx) > 5)[0] + 1)
    amps, cyc, dur = [], 0, 0.0
    for s in segs:
        if len(s) < 50: continue
        x = d[s] - np.mean(d[s]); z = np.where(np.diff(np.sign(x)) > 0)[0]
        dur += jt[s[-1]] - jt[s[0]]; cyc += max(len(z) - 1, 0)
        for a, b in zip(z[:-1], z[1:]): amps.append(x[a:b + 1].max() - x[a:b + 1].min())
    return dict(amp=np.median(amps) if amps else np.nan, sps=2 * cyc / dur if dur else np.nan, walk_s=dur, cycles=cyc)
if __name__ == "__main__":
    bb = sys.argv[1]; pose = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] != "-" else None
    tw = (float(sys.argv[3]), float(sys.argv[4])) if len(sys.argv) > 4 else (None, None)
    o = stride(bb, *tw); msg = "hip L-R swing %.0f deg, %.2f steps/s over %.0f s walking (%d cycles)" % (o.get("amp", np.nan), o.get("sps", np.nan), o.get("walk_s", 0), o.get("cycles", 0)) if "err" not in o else o["err"]
    if pose:
        P = np.genfromtxt(pose, delimiter=",", skip_header=1); x, y = P[:, 2], P[:, 3]; dist = np.hypot(x[-1] - x[0], y[-1] - y[0])
        msg += " | net %.2f m in %.0f s sim, max x %.2f" % (dist, P[-1, 1] - P[0, 1], x.max())
    print(msg)
