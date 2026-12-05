"""Reward check for the ramp-stand routes (track rule: any share change that is not the paper's). CPU, scripted states, the run's own
constants (acp.env) and the goal-reward formula of env.py lines 1054-1116 (move2goal, standatgoal, flat_orientation, slippage) with the
run's flags (GOAL_STAND_CAP only at the last waypoint, STABLE_MULT 0, SPEED_BAND 0, TURN_GATE heading gate 15 deg).
Station on a 15 deg face, 3 s window (= the three station waypoints of one hold), 50 Hz. Pay = weight x term, summed per second."""
import math, numpy as np
from acp import env as E
G, R3, VMIN, DT = E.G, E.GOAL_R3, E.V_MIN, getattr(E, "DT", 0.02)
SLIP_V = getattr(E, "SLIP_V", 0.1); PSI = E.PSI_TOL
print("constants: move2goal %g standatgoal %g flat_orientation %g slippage %g | disc %.2f m V_MIN %.2f SLIP_V %s PSI_TOL %.2f DT %.3f" % (
    G["move2goal"], G["standatgoal"], G["flat_orientation"], G["slippage"], R3, VMIN, SLIP_V, PSI, DT))
hz = int(round(1 / DT)); n = 3 * hz
def run(name, dist, v_to, speed, foot_v, tilt_deg=3.0, d_q=0.10, feet=1.0, psi_err=0.05):
    tot = dict(move2goal=0.0, standatgoal=0.0, flat_orientation=0.0, slippage=0.0); held = 0; best = 0
    for k in range(n):
        d, vt, sp, fv = dist(k * DT), v_to(k * DT), speed(k * DT), foot_v(k * DT)
        g_xy = float(d < R3); g_v = float(vt > VMIN and sp <= 2.0)
        R22 = math.cos(math.radians(tilt_deg))
        sag = g_xy * 1.0 * float(abs(psi_err) < min(PSI, math.radians(15))) * math.exp(-((1 - feet) + (1 - R22 ** 2) + d_q) / 3)
        tot["move2goal"] += G["move2goal"] * ((1 - g_xy) * g_v + g_xy)
        tot["standatgoal"] += G["standatgoal"] * sag
        tot["flat_orientation"] += G["flat_orientation"] * (1 - R22 ** 2)
        tot["slippage"] += G["slippage"] * 2 * float(fv > SLIP_V)
        held = held + 1 if g_xy else 0; best = max(best, held)
    per_s = {k_: v / n for k_, v in tot.items()}
    print("%-46s per s: move2goal %6.1f standatgoal %6.1f flat_ori %5.2f slippage %6.1f | TOTAL %6.1f | longest hold %.2f s -> station waypoints passed %d of 3" % (
        name, per_s["move2goal"], per_s["standatgoal"], per_s["flat_orientation"], per_s["slippage"], sum(per_s.values()), best * DT, min(3, int(best * DT))))
    return sum(per_s.values())
z = lambda t: 0.0
a = run("(a) hold 3 s in the disc, faced", lambda t: 0.05, z, z, z)
b = run("(b) slide downhill 0.12 m/s, then stand outside", lambda t: 0.05 + 0.12 * t, lambda t: -0.12 if 0.05 + 0.12 * t < 0.45 else 0.0, lambda t: 0.12, lambda t: 0.12)
b2 = run("(b2) slow creep 0.06 m/s out of the disc", lambda t: 0.05 + 0.06 * t, lambda t: -0.06, lambda t: 0.06, lambda t: 0.06)
def dd(t):   # dither: 0.8 s inside, 0.4 s outside (0.2 s sliding out, 0.2 s stepping back at 0.3 m/s), repeated
    p = t % 1.2; return 0.1 if p < 0.8 else 0.24
def dv(t):
    p = t % 1.2; return 0.0 if p < 0.8 else (-0.3 if p < 1.0 else 0.3)
c = run("(c) dither: 0.8 s in, 0.4 s out and back", dd, dv, lambda t: abs(dv(t)), lambda t: 0.3 if (t % 1.2) >= 0.8 and (t % 1.2) < 1.0 else 0.0)
print("VERDICT stand > slide: %s (hold %.1f vs slide %.1f / creep %.1f / dither %.1f per s; dither never passes a station: TURN_GATE time-out %s s ends the episode as a failure)" % (
    a > max(b, b2, c), a, b, b2, c, __import__("os").environ.get("ACP_TURN_GATE_TMAX")))
