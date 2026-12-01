"""Reward-hacking / anti-freeze table for the pace term (2026-11-30 node restart/pace, LEDGER row 32). CPU only.

Per crossing over the 1.6 m window before a 4x4 (as LEDGER row 28), at multiplier lambda 2, swing_brush off (node run):
  goal reward per second 45.5 while 0.1 < v <= 0.5 m/s (move2goal 40 x g_v plus the rest), 5.5 above the cap (g_v = 0);
  approach cost of the crossing grade from row 28 (clean 8, bumped 23,250 pattern 75, bumped worst 176);
  pace cost = W_pace x pace(v) x (1 m zone / v).
Stalled / in place 15+ cm back: -78 in the first 2 s window (row 28), then -50 / s. Pace pays nothing at a stall (v < V0).
Also per second inside the 1 m zone: goal rate - W_pace x pace(v) vs -50 / s standing or stepping in place.

    PYTHONPATH=models/acp/code python models/acp/pace_order.py
"""
from acp import approach_terms as A

WIN, ZONE, GOAL, GOAL_OVER = 1.6, 1.0, 45.5, 5.5
COST = dict(clean=8.0, bumped=75.0, bumped_worst=176.0)
STALL, STALL_S = -78.0, -50.0
W = A.W_BASE["pace_near_obstacle"]


def goal_rate(v):
    return GOAL if 0.1 < v <= 0.5 + 1e-9 else GOAL_OVER


def crossing(v, grade):
    return goal_rate(v) * WIN / v - COST[grade] - W * float(A.pace_near_obstacle(v, 0.5)) * ZONE / v


def main():
    print("W_pace %.1f / s, V0 %.2f, V1 %.2f" % (W, A.V0, A.V1))
    print("v m/s | pace | clean | bumped | bumped worst | stalled | order clean > bumped > stalled | per s in zone (stand -50)")
    ok = True
    for v in (0.30, 0.40, 0.45, 0.50, 0.55, 0.60):
        c, b, bw = crossing(v, "clean"), crossing(v, "bumped"), crossing(v, "bumped_worst")
        o = c > b > STALL
        if v <= 0.5:
            ok &= o
        ps = goal_rate(v) - W * float(A.pace_near_obstacle(v, 0.5))
        print("%.2f | %.2f | %+7.1f | %+7.1f | %+7.1f | %+6.1f | %s (margin b - stall %+.0f) | %+.1f" % (
            v, float(A.pace_near_obstacle(v, 0.5)), c, b, bw, STALL, "yes" if o else "NO", b - STALL, ps))
    print("ordering holds at all speeds <= 0.50:", ok, "| per crossing the slowest clean pays most (no minimum speed); per second",
          "every speed 0.1-0.40 pays the same %.1f" % GOAL)
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
