"""Quick one-hand e-stop (user 2026-12-05): hold D-pad left, double-tap L2 within 0.6 s. Fake pad, no hardware.
python deploy/acp/tests/quick_estop_test.py"""
import sys, pathlib, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "hiking"))
from hiking_deploy import pad as P

class Fake(P.Gamepad):
    def __init__(self):
        self.ritual = False
        self.prev, self.estop, self.estop_t = {}, False, -1e9
        self.vmax, self.hold_t, self.armed_until, self.pumps, self.chord = 0.5, None, 0.0, 0, False
        self.hold_pulses, self.need_release = 0, False
        self.back_t, self.back_fired = None, False
        self.state = dict(DL=0, L1=0, R1=0, l2=0.0, r2=0.0, A=0, X=0, ly=0.0, lx=0.0, rx=0.0)
        self.buzz = []
    def rumble(self, lo, hi, ms): self.buzz.append(ms)
    def pattern(self, now, pulses): pass
    def read(self):
        s = self.state
        btn = dict(A=s["A"], B=0, X=s["X"], Y=0, BACK=0, LEFTSHOULDER=s["L1"], RIGHTSHOULDER=s["R1"], DPAD_LEFT=s["DL"])
        axes = dict(LEFTX=s["lx"], LEFTY=s["ly"], RIGHTX=s["rx"], RIGHTY=0.0, TRIGGERLEFT=s["l2"], TRIGGERRIGHT=s["r2"])
        return btn, (lambda n: axes[n])

clock = [1000.0]
P.time.monotonic = lambda: clock[0]
def step(p, dt=0.05, **kw):
    p.state.update(kw); clock[0] += dt; return p.poll(set())

fails = 0
def check(name, cond):
    global fails; print(("PASS " if cond else "FAIL ") + name); fails += 0 if cond else 1

# 1. D-pad left held, L2 double tap fast -> e-stop, never a deadman on the way
p = Fake(); dm = []
dm.append(step(p, DL=1)["deadman"])
for v in (1.0, 0.0, 1.0): dm.append(step(p, l2=v)["deadman"])
check("D-pad left + double L2 within 0.6 s sets the e-stop", p.estop and 600 in p.buzz)
check("no deadman during the taps", not any(dm))
# 2. too slow -> no e-stop
p = Fake(); step(p, DL=1); step(p, l2=1.0); step(p, l2=0.0); step(p, dt=0.8, l2=0.0); step(p, l2=1.0)
check("taps 0.9 s apart do not e-stop", not p.estop)
# 3. driving: L2 held first, then L1 = speed nudge, no e-stop, deadman stays on
p = Fake(); step(p, l2=1.0, ly=-1.0); out = step(p, L1=1); step(p, L1=0)
check("L2 then L1 = speed nudge (vmax 0.4), no e-stop", abs(p.vmax - 0.4) < 1e-9 and not p.estop and out["deadman"])
# 4. double tap L2 without L1 = normal driving, no e-stop
p = Fake()
for v in (1.0, 0.0, 1.0): out = step(p, l2=v)
check("double L2 without L1 does not e-stop, drives", not p.estop and out["deadman"])
# 5. e-stop latched; the gesture again does not clear it
p = Fake(); step(p, DL=1)
for v in (1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0): step(p, l2=v)
check("repeat taps keep the e-stop latched", p.estop)
# 6. clear still via A+X + 3 trigger pumps after 5 s
step(p, DL=0, l2=0.0); clock[0] += 6
step(p, A=1, X=1)
for _ in range(3): step(p, l2=1.0, r2=1.0); step(p, l2=0.0, r2=0.0)
check("A+X gesture clears it after 5 s", not p.estop)
# 7. A+X e-stop still works
p = Fake(); step(p, A=1, X=1)
for _ in range(3): step(p, l2=1.0, r2=1.0); step(p, l2=0.0, r2=0.0)
check("A+X + 3 pumps still e-stops", p.estop)
# 7b. L1 held + double L2 (the old gesture) no longer e-stops
p = Fake(); step(p, L1=1)
for v in (1.0, 0.0, 1.0): step(p, l2=v)
check("L1 + double L2 does not e-stop any more", not p.estop)
# 8. turn on the right stick (layout "right", the default until 2026-12-06; the r2 default is tested in turn_r2_test.py)
P.TURN_STICK = "right"
p = Fake(); out = step(p, l2=1.0, ly=-1.0, lx=1.0)
check("left stick sideways does not turn (turn stick right)", out["wz"] == 0.0 and out["vx"] > 0.4)
out = step(p, rx=-1.0)
check("right stick sideways turns", out["wz"] > 0.9)
# 9. R1 held: right stick = camera, no turn
p = Fake(); out = step(p, l2=1.0, ly=-1.0, R1=1, rx=-1.0)
check("R1 + right stick does not turn (camera)", out["wz"] == 0.0 and p.hud["rx"] == -1.0)
print("ALL PASS" if not fails else "%d FAIL" % fails); sys.exit(1 if fails else 0)
