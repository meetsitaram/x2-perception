"""slab19 CPU tests (no simulator): python -m acp.slab19_test [GOAL_TILES_SLAB19.json] -> "slab19 tests OK" or an AssertionError.
1. flags off: acp.slab19 / acp.foothold_clean change nothing (ON False, no mix, no jitter, no toe cap) and env.py's G weight of
   track_planned_contact stays 1.5 (checked by text, the env needs MuJoCo Warp).
2. foothold_clean self-test (19 cm slab): floor toe >= 3 cm before the face, heel >= 3 cm past the edge on the top, toe >= 3 cm from the
   far edge, landing heel >= 3 cm past the far edge.
3. SlabQ metrics on a synthetic sum: every value finite.
4. the built tiles (if given): scripted footholds alternate feet; top footholds keep the padded sole 3 cm inside the top.
"""
import json
import math
import os
import subprocess
import sys

for k in [k for k in os.environ if k.startswith("ACP_SLAB") or k in ("ACP_TOE_CAP", "ACP_PC_W")]:
    del os.environ[k]
import torch  # noqa: E402

from acp import slab19 as SL  # noqa: E402

assert not SL.ON and not SL.MIX_ON and not SL.JIT and not SL.TOE_CAP and not SL.GATE_FAIL and not SL.DN_ON
assert all(w == 0 for w in SL.terms().values())
src = open(os.path.join(os.path.dirname(__file__), "env.py")).read()
assert 'PC_W = float(os.environ.get("ACP_PC_W", "") or 1.5)' in src
assert "if SL.ON:" in src and "SL.GATE_FAIL and getattr(self, \"slq\", None)" in src
zsrc = open(os.path.join(os.path.dirname(__file__), "zones.py")).read()
assert "if SL.ON:" in zsrc
asrc = open(os.path.join(os.path.dirname(__file__), "..", "gear_sonic", "supermimic", "assets.py")).read()
assert "if toe_cap_on():" in asrc and 'return _os.environ.get("ACP_TOE_CAP", "0") == "1"' in asrc
r = subprocess.run([sys.executable, "-m", "acp.foothold_clean"], capture_output=True, text=True, cwd=os.path.join(os.path.dirname(__file__), ".."))
assert "self-test ok" in r.stdout, r.stdout + r.stderr
acc = torch.rand(3, SL.WIDTH) * 5
m = SL.metrics(acc, ["a", "b", "c"])
assert m and all(math.isfinite(v) for v in m.values() if isinstance(v, float)), m
if len(sys.argv) > 1:
    g = json.load(open(sys.argv[1]))
    ts = [t for t in g["tiles"] if t["family"] == "slab19"]
    assert ts and any(t["family"] == "slab19_stairs" for t in g["tiles"])
    for t in ts:
        if "footholds" not in t["info"]:                     # slab19D back-and-forth routes: no scripted footholds
            continue
        fh = t["info"]["footholds"]
        assert all(a[3] != b[3] for a, b in zip(fh[:-1], fh[1:])), t["name"]
        s = t["info"]["slab"]
        th = math.radians(s["yaw_deg"])
        for x, y, z, f in fh:
            y = y - s.get("y0", 0.0)                         # slab19D: tiles placed in the extended map (y0 = the tile's axis)
            if z > 0.05:
                face, far = s["face_x0"] - y * math.tan(th), s["far_x0"] - y * math.tan(th)
                assert face + 0.03 + 0.13 - 1e-6 <= x <= far - 0.03 - 0.13 + 1e-6, (t["name"], x, face, far)
    print("tiles:", len(ts), "slab19 checked")
print("slab19 tests OK")
