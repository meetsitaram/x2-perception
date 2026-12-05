"""Planned vs executed stride from a run's training probe dumps (node CPU, run's python): python probe_stride.py <run>/probe
Per touchdown of a foot in the 16 probe envs: planned = |planner target at lift-off - foot at lift-off|, executed = |foot at touchdown -
foot at lift-off| (foot = mean of its ring spheres), swing time = lift-off -> touchdown."""
import sys, glob, torch, numpy as np
fs = sorted(glob.glob(sys.argv[1] + "/probe_*.pt"))
for f in fs[:3] + fs[len(fs) // 2:len(fs) // 2 + 2] + fs[-3:]:
    d = torch.load(f, map_location="cpu", weights_only=False); S = d["steps"]; side = d["ring_side"].numpy()
    P = np.stack([s["plan_w"].numpy() for s in S]); M = np.stack([s["plan_m"].numpy() for s in S])
    R = np.stack([s["ring_xpos"].numpy() for s in S]); L = np.stack([s["lift"].numpy() for s in S]); T = np.stack([s["touch"].numpy() for s in S])
    E = np.stack([s["ep_step"].numpy() for s in S])
    feet = np.stack([R[:, :, side == k].mean(2) for k in (0, 1)], 2)
    ps, es, dur = [], [], []
    for e in range(R.shape[1]):
        for ft in (0, 1):
            li = None
            for t in range(len(S)):
                if t > 0 and E[t, e] < E[t - 1, e]: li = None
                if L[t, e, ft] > 0.5: li = t
                if T[t, e, ft] > 0.5 and li is not None and t > li:
                    if M[li, e, ft] > 0.5:
                        ps.append(np.linalg.norm(P[li, e, ft, :2] - feet[li, e, ft, :2])); es.append(np.linalg.norm(feet[t, e, ft, :2] - feet[li, e, ft, :2])); dur.append(t - li)
                    li = None
    print(S[0]["it"], len(es), "planned %.3f executed %.3f swing %.2f s" % (np.median(ps), np.median(es), np.median(dur) * 0.02))
