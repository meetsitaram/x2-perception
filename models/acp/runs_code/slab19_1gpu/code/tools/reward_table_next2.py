"""Per-route reward table for the next2 walk-quality switches (acp/next_terms.py 5-7), CPU only, no simulator.
A straight route of L m (default 6), episode goal_T = max(15 s, L / 0.3 + 2 s) as acp/data.py (ACP_GOAL_T_FAMS=all), constant walking
speed v toward the goal, then standing at the goal until the episode ends. Old = next1 (binary g_v, at-goal pay until timeout); new =
next2 (speed band, stable walk, 2 s goal stand cap). Positive terms only (move2goal 40, standatgoal 20 x sg, turn_head 15 while
g_v > 0.5, stable_walk 10 x band x s); the penalties are about equal for both styles and small (preflight measures them).
    python tools/reward_table_next2.py [L] [sg] [P0]
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from acp import next_terms as NT  # noqa: E402

W_M2G, W_SAG, W_HEAD, W_SW = 40.0, 20.0, 15.0, float(os.environ.get("ACP_STABLE_WALK_W", "10.0"))
VMAX = 0.5


MULT = os.environ.get("ACP_STABLE_MULT", "1") == "1"      # next3: (0.5 + 0.5 s) on move2goal / standatgoal instead of the additive stable_walk


def route(L, v, s_walk, sg, new, s_stand=0.9):
    T = max(15.0, L / 0.3 + 2.0)
    t_walk = min(L / v, T)
    t_stand = T - t_walk
    if new:
        b = float(NT.speed_band(np.array(v), np.array(v), VMAX))
        if MULT:
            walk = W_M2G * b * NT.stab_mult(s_walk) + W_HEAD * (b > 0.5)
        else:
            walk = W_M2G * b + W_HEAD * (b > 0.5) + W_SW * b * s_walk
        stand_paid = min(t_stand, NT.CAP_STABLE * 0.02) * (NT.stab_mult(s_stand) if MULT else 1.0)
    else:
        g = float(0.1 < v <= VMAX)
        walk = W_M2G * g + W_HEAD * g
        stand_paid = t_stand
    walk_r = walk * t_walk
    stand_r = (W_M2G + W_SAG * sg) * stand_paid
    return T, t_walk, t_stand, walk_r, stand_r, walk_r + stand_r


def main():
    L = float(sys.argv[1]) if len(sys.argv) > 1 else 6.0
    sg = float(sys.argv[2]) if len(sys.argv) > 2 else 0.9       # standatgoal's exp(...) factor of a calm stand
    cases = [("slow calm 0.3", 0.3, 0.8), ("calm 0.4", 0.4, 0.8), ("brisk 0.5", 0.5, 0.6), ("rush 0.5 swaying", 0.5, 0.25), ("calm 0.4 swaying", 0.4, 0.25),
             ("rush 0.6 swaying", 0.6, 0.25), ("rush 0.7 swaying", 0.7, 0.25), ("dawdle 0.2", 0.2, 0.8)]
    print("mode:", "next3 multiplier (0.5 + 0.5 s) on progress and stand" if MULT else "next2 additive stable_walk 10 / s")
    print("route %.1f m, episode %.1f s, stable-walk factor s per style (1 = calm, exp(-2) = all four measures at the harvest limits)" % (L, max(15.0, L / 0.3 + 2.0)))
    print("%-18s %4s %5s %5s | %8s %8s %8s | %8s %8s %8s" % ("style", "s", "walk", "stand", "old walk", "old stnd", "OLD", "new walk", "new stnd", "NEW"))
    for name, v, s in cases:
        T, tw, ts, wo, so, to = route(L, v, s, sg, False)
        _, _, _, wn, sn, tn = route(L, v, s, sg, True)
        print("%-18s %4.2f %5.1f %5.1f | %8.0f %8.0f %8.0f | %8.0f %8.0f %8.0f" % (name, s, tw, ts, wo, so, to, wn, sn, tn))
    print("note: old 0.6 / 0.7 walks earn no move2goal while walking (speed > 0.5 cliff) but collect the long stand; in next1 the policy"
          " rides just under 0.5 and stands. New: the band pays 0.3-0.5 fully, half at 0.6, 0 at 0.7; the stand pays 2 s.")


if __name__ == "__main__":
    main()
