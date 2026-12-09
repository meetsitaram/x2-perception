"""Sim viewer camera taps (user 2026-12-06: "l1/r1 to go next/previous cam"): PAD_SIM_CAMS=1 only. Fake pad, no hardware.
python deploy/acp/tests/sim_cam_tap_test.py"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "hiking"))
from hiking_deploy import pad as P


class Fake(P.Gamepad):
    def __init__(self):
        self.ritual = False
        self.prev, self.estop, self.estop_t = {}, False, -1e9
        self.vmax, self.hold_t, self.armed_until, self.pumps, self.chord = 0.5, None, 0.0, 0, False
        self.hold_pulses, self.need_release = 0, False
        self.back_t, self.back_fired = None, False
        self.state = dict(DL=0, DU=0, DD=0, L1=0, R1=0, l2=0.0, r2=0.0, A=0, X=0, ly=0.0, lx=0.0, rx=0.0, ry=0.0)
        self.buzz = []
    def rumble(self, lo, hi, ms): self.buzz.append(ms)
    def pattern(self, now, pulses): pass
    def read(self):
        s = self.state
        btn = dict(A=s["A"], B=0, X=s["X"], Y=0, BACK=0, LEFTSHOULDER=s["L1"], RIGHTSHOULDER=s["R1"], DPAD_LEFT=s["DL"])
        if P.SIM_CAMS:
            btn.update(DPAD_UP=s["DU"], DPAD_DOWN=s["DD"])
        axes = dict(LEFTX=s["lx"], LEFTY=s["ly"], RIGHTX=s["rx"], RIGHTY=s["ry"], TRIGGERLEFT=s["l2"], TRIGGERRIGHT=s["r2"])
        return btn, (lambda n: axes[n])


clock = [1000.0]
P.time.monotonic = lambda: clock[0]
def step(p, dt=0.05, **kw):
    p.state.update(kw); clock[0] += dt; return p.poll(set())

fails = 0
def check(name, cond):
    global fails; print(("PASS " if cond else "FAIL ") + name); fails += 0 if cond else 1
cam = lambda p: p.hud.get("cam")  # noqa: E731

P.SIM_CAMS = True
# 1. L1 tap = next, R1 tap = previous (standing, no deadman)
p = Fake(); step(p); step(p, L1=1); step(p, L1=0)
check("L1 tap -> cam +1", cam(p) == 1)
step(p, R1=1); step(p, R1=0); step(p, R1=1); step(p, R1=0)
check("two R1 taps -> cam -1", cam(p) == -1)
# 2. R1 held 0.5 s = orbit, no switch
p = Fake(); step(p); step(p, R1=1, rx=0.8)
for _ in range(9): step(p)
step(p, R1=0, rx=0.0)
check("R1 hold with stick = orbit, no switch", cam(p) == 0)
p = Fake(); step(p); step(p, R1=1)
for _ in range(8): step(p)
step(p, R1=0)
check("R1 held 0.45 s without stick: no switch", cam(p) == 0)
# 3. short R1 press with the stick moved = orbit nudge, no switch
p = Fake(); step(p); step(p, R1=1, rx=0.6); step(p, R1=0, rx=0.0)
check("R1 tap with right stick moved: no switch", cam(p) == 0)
# 4. while driving (L2 held): L1 tap switches the camera, deadman stays, vmax unchanged
p = Fake(); step(p, l2=1.0, ly=-1.0); o1 = step(p, L1=1); o2 = step(p, L1=0)
check("driving: L1 tap -> cam +1, deadman kept, vmax unchanged", cam(p) == 1 and o1["deadman"] and o2["deadman"] and abs(p.vmax - 0.5) < 1e-9)
# 5. speed nudges on D-pad up / down while driving
step(p, DU=1); step(p, DU=0); step(p, DU=1); step(p, DU=0); step(p, DD=1); step(p, DD=0)
check("D-pad up x2, down x1 while driving -> vmax 0.6", abs(p.vmax - 0.6) < 1e-9)
# 6. start ritual L1+R1+L2+R2 and the A+X e-stop never count as taps
p = Fake(); p.ritual = True; step(p, L1=1, R1=1, l2=1.0, r2=1.0); step(p); step(p, L1=0, R1=0, l2=0.0, r2=0.0)
check("L1+R1+L2+R2 chord: no switch", cam(p) == 0)
p = Fake(); step(p, A=1, X=1)
for _ in range(3): step(p, l2=1.0, r2=1.0); step(p, l2=0.0, r2=0.0)
check("A+X e-stop still works, no switch", p.estop and cam(p) == 0)
# 7. quick e-stop (D-pad left + double L2) still works with the flag on
p = Fake(); step(p, DL=1)
for v in (1.0, 0.0, 1.0): step(p, l2=v)
check("D-pad left + double L2 still e-stops", p.estop and cam(p) == 0)
# 8. flag off (the robot): L1 while driving = speed nudge, no 'cam' in the hud
P.SIM_CAMS = False
p = Fake(); step(p, l2=1.0, ly=-1.0); out = step(p, L1=1); step(p, L1=0)
check("flag off: L2 then L1 = speed nudge (vmax 0.4), no cam field", abs(p.vmax - 0.4) < 1e-9 and "cam" not in p.hud and out["deadman"])
print("ALL PASS" if not fails else "%d FAILED" % fails)
sys.exit(1 if fails else 0)
