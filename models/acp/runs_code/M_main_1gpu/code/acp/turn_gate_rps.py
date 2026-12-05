"""Reward per second at a turn station (inside the 0.2 m disc, non-final station), C's flags, before / after ACP_TURN_GATE=1.
Behaviours: (a) stand 30 deg short, (b) turning in place at 0.6 rad/s (mid-turn, 60 deg to go), (c) facing the target (err 3 deg).
Uses env.py's weights (G) and tolerances under the current flags, and the terms' formulas (env.py goal block, next_terms.py):
move2goal in-disc = g_xy * pay [* gate]; standatgoal = g_xy g_h g_psi exp(-(d_foot + d_tilt + d_q)/3) [* gate]; turn_prog = clip(rate);
turn_lead = exp(-((q_wy - clip(err, +-LEAD)) / 0.15)^2) while |err| > TURN_ON (best case: waist at the lead); turn_drift = planar speed;
turn_alt = 1 per alternating lift-off with progress (event, x DT per step). mult (stability) = 1, pay (final-goal cap) = 1 (not the final).
Assumptions: standing d_q 0.05, both feet down; turning: one foot in the air half the time (d_foot 0.25), d_q 0.10, drift 0.05 m/s,
2 lift-offs / s. python -m acp.turn_gate_rps (with C's flags in the environment)."""
import math
import os

from acp import env as E

DT = 0.02


def rps(err_deg, rate, standing, gate):
    G = E.G
    err = math.radians(err_deg)
    ok = abs(err) < math.radians(float(os.environ.get("ACP_TURN_GATE_DEG", "15")))
    g_pay = 1.0 if (not gate or ok) else 0.0
    d_foot, d_q = (0.0, 0.05) if standing else (0.25, 0.10)
    g_psi = 1.0 if abs(err) < E.PSI_TOL else 0.0
    out = {}
    out["move2goal"] = G["move2goal"] * 1.0 * g_pay
    out["standatgoal"] = G["standatgoal"] * g_psi * math.exp(-(d_foot + d_q) / 3) * g_pay
    if "turn_prog" in G:
        out["turn_prog"] = G["turn_prog"] * min(rate, 3.0)
    if "turn_lead" in G:
        turning = abs(err) > E.TURN_ON
        out["turn_lead"] = G["turn_lead"] * (1.0 if turning else 0.0)
        out["turn_drift"] = G["turn_drift"] * (0.0 if standing else 0.05) * (1.0 if turning else 0.0)
        out["turn_alt"] = G["turn_alt"] * (0.0 if standing else 2.0 * DT) * (1.0 if turning else 0.0)
    return out


def main():
    rows = [("(a) stand 30 deg short", 30, 0.0, True), ("(b) turning 0.6 rad/s", 60, 0.6, False), ("(c) facing (3 deg)", 3, 0.0, True)]
    print("PSI_TOL %.3f rad, TURN_ON %.2f, G move2goal %s standatgoal %s turn_prog %s turn_lead %s turn_alt %s turn_drift %s" % (
        E.PSI_TOL, E.TURN_ON, E.G["move2goal"], E.G["standatgoal"], E.G.get("turn_prog"), E.G.get("turn_lead"), E.G.get("turn_alt"),
        E.G.get("turn_drift")))
    for name, e, w, st in rows:
        b, a = rps(e, w, st, False), rps(e, w, st, True)
        print("RPS %-24s before %6.1f /s  after %6.1f /s   | before %s | after %s" % (
            name, sum(b.values()), sum(a.values()), {k: round(v, 1) for k, v in b.items()}, {k: round(v, 1) for k, v in a.items()}))
    print("RPS note: (a) after the fix also ends the episode after %s s since entering the disc (termination, no bootstrap)" %
          os.environ.get("ACP_TURN_GATE_TMAX", "8"))


if __name__ == "__main__":
    main()
