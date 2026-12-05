"""smpf r7 unit tests (CPU): stair-landing reward (acp/pq3.py land_value / land_pay / ramp, acp/approach_terms.py term wiring).
  python -m acp.stairland_test      -> "stairland_test: 0 failed"."""
import os
import subprocess
import sys

os.environ["ACP_PQ3_STAIR_LAND"] = "1"
os.environ.setdefault("ACP_PQ3_SUP_DOWN", "0.75")
import torch  # noqa: E402

from acp import pq3 as PQ3  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("ok   " if ok else "FAIL ") + name + ("  " + str(info) if info != "" else ""), flush=True)
    if not ok:
        fails.append(name)


F = torch.zeros(1, 2, dtype=torch.bool)
T_ = lambda *v: torch.tensor([list(v)])  # noqa: E731
# values: down bad 0.75, up bad 0.8, full 0.9
v = PQ3.land_value(T_(0.95, 0.75), T_(0.20, 0.20), False, F)
check("down: support 0.95 -> 1, 0.75 -> 0", torch.allclose(v, T_(1.0, 0.0)), v.tolist())
v = PQ3.land_value(T_(0.825, 0.70), T_(0.20, 0.20), False, F)
check("down: support 0.825 -> 0.5, 0.70 -> 0", torch.allclose(v, T_(0.5, 0.0), atol=1e-5), v.tolist())
v = PQ3.land_value(T_(1.0, 1.0), T_(0.02, -0.01), False, F)
check("down: heel tip within 3 cm of the nosing or past it -> 0", torch.allclose(v, T_(0.0, 0.0)), v.tolist())
v = PQ3.land_value(T_(0.85, 0.8), T_(0.0, 0.0), True, F)
check("up: support 0.85 -> 0.5, 0.80 -> 0 (heel not used up)", torch.allclose(v, T_(0.5, 0.0), atol=1e-5), v.tolist())
v = PQ3.land_value(T_(1.0, 1.0), T_(0.2, 0.2), True, torch.tensor([[True, False]]))
check("hit in that swing -> 0", torch.allclose(v, T_(0.0, 1.0)), v.tolist())

# latch: up, per env
lat = torch.full((1,), -9.0)
okL = torch.tensor([[True, False]]); okR = torch.tensor([[False, True]]); okB = torch.tensor([[True, True]])
one = T_(1.0, 1.0)
pays = []
for h, ok in ((0.15, okL), (0.15, okR), (0.30, okR), (0.30, okL), (0.15, okL), (0.30, okL), (0.45, okL)):
    p, lat = PQ3.land_pay(one, ok, T_(h, h), lat, True)
    pays.append(float(p))
check("up: new tread pays, same tread (other foot = step-to gait, or stepping back up) does not",
      pays == [1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], pays)
p, lat2 = PQ3.land_pay(one, okB, T_(0.6, 0.6), torch.full((1,), -9.0), True)
check("both feet settle on new treads in one step: one foot paid", float(p) == 1.0 and abs(float(lat2) - 0.6) < 1e-5, (float(p), float(lat2)))
p, lat3 = PQ3.land_pay(T_(0.0, 0.0), okL, T_(0.2, 0.2), torch.full((1,), -9.0), True)
p2, _ = PQ3.land_pay(one, okL, T_(0.2, 0.2), lat3, True)
check("a bad (0-value) landing moves the latch: no retry pay on that tread", float(p) == 0 and float(p2) == 0 and abs(float(lat3) - 0.2) < 1e-5)
p, _ = PQ3.land_pay(one, okL, T_(0.215, 0.215), torch.tensor([0.2]), True)
check("height change below LAND_DH (2.5 cm) is the same tread", float(p) == 0.0)
# down latch and up-down oscillation bounded
lat_u, lat_d, tot = torch.full((1,), -9.0), torch.full((1,), 9.0), 0.0
for k, (h, up) in enumerate(((0.15, True), (0.30, True), (0.15, False), (0.30, True), (0.15, False), (0.30, True), (0.15, False), (0.0, False))):
    if up:
        p, lat_u = PQ3.land_pay(one, okL, T_(h, h), lat_u, True)
    else:
        p, lat_d = PQ3.land_pay(one, okL, T_(h, h), lat_d, False)
    tot += float(p)
check("up/down oscillation pays each tread once per direction (bounded: 2 up + 2 down = 4 over 8 landings)", tot == 4.0, tot)
p, _ = PQ3.land_pay(one, torch.tensor([[False, False]]), T_(0.5, 0.5), torch.full((1,), -9.0), True)
check("unsettled / invalid -> no pay", float(p) == 0.0)

# ramp
PQ3.LAND_IT0, PQ3.LAND_RAMP = 1000, 250.0
r_ = [(PQ3.set_it(i), PQ3.R_LAND)[1] for i in (900, 1000, 1125, 1250, 2000)]
check("ramp 0 -> 1 over 250 its from LAND_IT0", r_ == [0.0, 0.0, 0.5, 1.0, 1.0], r_)


def terms(env_on):
    e = dict(os.environ)
    e.pop("ACP_PQ3_STAIR_LAND", None)
    if env_on:
        e["ACP_PQ3_STAIR_LAND"] = "1"
    code = ("import acp.approach_terms as A; w = A.ApproachWeights().weights(0.02); "
            "print('stair_land' in A.TERMS, round(w.get('app_stair_land', 0.0), 3), len(A.TERMS), sorted(A.W_BASE) == sorted(set(A.W_BASE)))")
    return subprocess.run([sys.executable, "-c", code], env=e, capture_output=True, text=True).stdout.split()


on, off = terms(True), terms(False)
check("flag on: term present, G weight = +8 / dt = 400", on[:2] == ["True", "400.0"], on)
check("flag off: no term, one term fewer", off[:2] == ["False", "0.0"] and int(off[2]) == int(on[2]) - 1, off)
print("stairland_test: %d failed" % len(fails))
sys.exit(1 if fails else 0)
