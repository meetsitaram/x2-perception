"""A1 action-parity diagnosis (2026-12-08, S4 + R 36,750 bundle: action 2.9e-04 > 1e-4). Same run as a1_parity_v4.py (ours_v4, seed 2007,
deploy core beside the eval adapter), plus per step: where the action difference comes from.
  e_obs     max |core obs - eval obs| (by segment: hist / track / targets / goal)
  e_onnx    max |core action (tracker ONNX float32) - numpy actor on the core's obs|      -> float precision of the ONNX tracker
  e_in      max |numpy actor on core obs - eval action|                                 -> input (obs) differences
  occ_flip  occupancy cells within 1e-3 of the 0.5 gate; nz = |normalised obs| at the clip 10
  rad       max |scale * (a_core - a_eval)| in rad (the joint-target difference the robot would see)
"""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import a1_parity_v4 as A  # noqa: E402

ROWS = []
SC = [np.zeros(1)]


_orig_step = A.core.ACPCore.step


def step(self, *args, **kw):
    q, info = _orig_step(self, *args, **kw)
    self._info = info
    return q, info


A.core.ACPCore.step = step


class Dbg2(A.Checked):
    def act(self, view, cmd):
        a = super().act(view, cmd)
        c = self.core; info = c._info; dbg = self.debug; SC[0] = np.asarray(c.scale, float)
        o_c, o_e = np.asarray(info["obs"], float), np.asarray(dbg["obs"], float)
        H = c.hist.size; T = np.asarray(info["track"]).size; G = 3; P = o_c.size - H - T - G
        seg = dict(hist=(0, H), track=(H, H + T), targets=(H + T, H + T + P), goal=(H + T + P, o_c.size))
        e_seg = {k: float(np.abs(o_c[i:j] - o_e[i:j]).max()) for k, (i, j) in seg.items()}
        a_np = np.clip(c.actor(np.clip((o_c - c.mean) / c.std, -10, 10)), -20.0, 20.0)
        a_c, a_e = np.asarray(info["action"], float), np.asarray(dbg["action"], float)
        nz = int((np.abs((o_c - c.mean) / c.std) >= 10).sum())
        occ = np.asarray(info["occ"]).ravel()
        ROWS.append(dict(n=A.WORST["n"], e_act=float(np.abs(a_c - a_e).max()), e_onnx=float(np.abs(a_c - a_np).max()),
                         e_in=float(np.abs(a_np - a_e).max()), rad=float(np.abs(c.scale * (a_c - a_e)).max()),
                         amax=float(np.abs(a_e).max()), occ_flip=int((np.abs(occ - 0.5) < 1e-3).sum()), nz=nz, **{"e_" + k: v for k, v in e_seg.items()}))
        return a


A.Checked = Dbg2


def main(seconds):
    try:
        A.main(seconds)
    except SystemExit:
        pass
    R = ROWS; out = os.environ.get("A1DBG_OUT")
    if out:
        json.dump(R, open(out, "w"))
    k = max(range(len(R)), key=lambda i: R[i]["e_act"])
    print("[dbg] steps %d; worst step %s" % (len(R), json.dumps(R[k])))
    for key in ("e_act", "e_onnx", "e_in", "rad", "e_hist", "e_track", "e_targets", "e_goal"):
        v = np.array([r[key] for r in R]); print("[dbg] %-9s max %.2e p99 %.2e p50 %.2e  steps > 1e-4: %d" % (key, v.max(), np.percentile(v, 99), np.median(v), int((v > 1e-4).sum())))
    print("[dbg] max |a| %.2f; occ cells within 1e-3 of 0.5 (sum over steps) %d; obs at the clip (sum) %d" % (max(r["amax"] for r in R), sum(r["occ_flip"] for r in R), sum(r["nz"] for r in R)))
    print("[dbg] action scale (rad per unit): min %.3f max %.3f" % (float(np.min(SC[0])), float(np.max(SC[0]))))


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 20.0)
