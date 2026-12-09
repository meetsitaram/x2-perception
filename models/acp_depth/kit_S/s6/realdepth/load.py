"""Shared loader: robot blackbox policy.csv (20261208 S4 + R3 38,000 outdoor run) -> arrays."""
import numpy as np, os
D = os.path.expanduser("~/acp_robot_logs/20261208_S4_38000")
B = D + "/blackbox/run_20261209_015327/policy.csv"
CACHE = "/tmp/claude-1000/-home-stickbot-projects-x2-perception/6e3fe5b7-4b53-4768-86bb-e8c6258e406f/scratchpad/policy.npz"
def load():
    if os.path.exists(CACHE):
        z = np.load(CACHE); return {k: z[k] for k in z.files}
    hdr = open(B).readline().strip().split(",")
    A = np.loadtxt(B, delimiter=",", skiprows=1, dtype=np.float64)
    def cols(p): return [i for i, h in enumerate(hdr) if h.rstrip("0123456789") == p and h != p or h == p]
    out = dict(t=A[:, 0])
    for p in ("a", "tg", "occ", "plan", "track", "prop"):
        idx = [i for i, h in enumerate(hdr) if h.startswith(p) and h[len(p):].isdigit()]
        out[p] = A[:, idx]
    out["goal"] = A[:, [hdr.index("goal_x"), hdr.index("goal_y"), hdr.index("goal_dpsi")]]
    out["scan_age_ms"] = A[:, hdr.index("scan_age_ms")]
    np.savez(CACHE, **out); return out
