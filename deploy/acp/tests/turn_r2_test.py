"""R2 turn mode (user 2026-12-06): R2 held -> right stick sideways turns, left stick sideways ignored; R2 released -> left stick
sideways turns. Driving with L2 works with or without R2. Fake pad, no hardware.  python deploy/acp/tests/turn_r2_test.py"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "hiking"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from hiking_deploy import pad as P
assert P.TURN_STICK == "r2", P.TURN_STICK
import types
_src = open(pathlib.Path(__file__).resolve().parent / "quick_estop_test.py").read().split("fails = 0")[0]
_m = types.ModuleType("qe"); _m.__dict__.update(P=P, __file__=str(pathlib.Path(__file__).resolve().parent / "quick_estop_test.py")); exec(_src, _m.__dict__)
Fake, step = _m.Fake, _m.step
P.TURN_STICK = "r2"

fails = 0
def check(name, cond):
    global fails; print(("PASS " if cond else "FAIL ") + name); fails += 0 if cond else 1

p = Fake(); o = step(p, l2=1.0, ly=-1.0, lx=-1.0)
check("no R2: left stick sideways turns, deadman on", o["deadman"] and o["wz"] > 0.9)
o = step(p, l2=1.0, ly=-1.0, lx=0.0, rx=-1.0)
check("no R2: right stick does not turn", abs(o["wz"]) < 1e-9)
o = step(p, l2=1.0, r2=1.0, ly=-1.0, lx=-1.0, rx=0.0)
check("R2 held: left stick sideways ignored, still driving", abs(o["wz"]) < 1e-9 and o["deadman"] and o["vx"] > 0)
o = step(p, l2=1.0, r2=1.0, ly=-1.0, lx=0.0, rx=1.0)
check("R2 held: right stick sideways turns (right = negative yaw)", o["wz"] < -0.9 and o["deadman"])
o = step(p, l2=1.0, r2=1.0, R1=1, rx=1.0)
check("R2 + R1 held: right stick is the camera, no turn", abs(o["wz"]) < 1e-9)
o = step(p, l2=0.0, r2=1.0, R1=0, rx=1.0)
check("R2 without L2: no deadman", not o["deadman"])
p = Fake(); step(p, L1=1, R1=1, l2=1.0, r2=1.0); o = step(p, L1=1, R1=1, l2=1.0, r2=1.0)
check("start-ritual chord (L1+R1+L2+R2) never drives", not o["deadman"])
p = Fake(); step(p, A=1, X=1); o = step(p, A=1, X=1, l2=1.0, r2=1.0)
check("A+X e-stop pumps never drive", not o["deadman"])
print("turn_r2_test: %d failed" % fails); sys.exit(1 if fails else 0)
