"""slab19 reward-hacking table (CPU, no simulator; TRACK_RULES lesson of 2026-11-14). Per-second goal reward over a 5 s window at the
slab, for the main run (arm A: a gate miss ends the episode) and arm B (a miss is a cost only), from the code's own weights:
  env.py G: move2goal 40 (g_v = 1 when moving toward the waypoint faster than 0.1 m/s within v_max; at a station g_xy x pay),
            standatgoal 20 (at a station), track_planned_contact 1.5 x exp(-mean miss^2 / sigma^2), sigma 1.0 m (unchanged)
  approach_terms.py W_BASE: stall 50 / s and in_place 50 / s after a 2 s window with < 5 cm / < 10 cm progress (forward goal, away from
            the waypoint disc); face_contact_any_phase 88 / s x lambda (0.5-2) x force share (a face hit)
  slab19.py: slab_gate 60 / s at a 10 cm deficit (per foot, while in the zone); arm A: a miss ends the episode (value 0 after it)
Regularisers (action rate, torque, ...) are ~ -1 / s in every row and left out. Planned-contact miss assumed 0.4 m standing (the target
is the next foothold), 0.25 m on average while walking. A row must never beat "clean crossing"; refusing must not beat failing.
    python reward_table.py   -> markdown table on stdout"""
import math

W_M2G, W_SAG, W_PC, SIG, W_STALL, W_FACE, LAM, W_GATE = 40.0, 20.0, 1.5, 1.0, 50.0, 88.0, 1.0, 60.0
T = 5.0
pc = lambda d: W_PC * math.exp(-d * d / SIG ** 2)          # noqa: E731
stall_avg = W_STALL * (T - 2.0) / T                         # penalty starts after the 2 s window


def row(name, m2g, sag, pcd, stall, face_s, gate_s, ends_at=None):
    """per-second averages over T (ends_at: the episode ends then; nothing after it)"""
    t = T if ends_at is None else ends_at
    r = (W_M2G * m2g * t + W_SAG * sag * t + pc(pcd) * t - stall * T * (t / T) - W_FACE * LAM * face_s - W_GATE * gate_s) / T
    return name, r


rows = [
    row("stand still at the slab foot", 0, 0, 0.4, stall_avg, 0, 0),
    row("step in place at the slab foot", 0, 0, 0.4, stall_avg, 0, 0),
    row("walk up, stall at the face", 0.1, 0, 0.3, stall_avg * 0.9, 0, 0),
    row("refuse: turn / back away", 0, 0, 0.6, stall_avg, 0, 0),
    row("A: attempt, gate miss at 0.5 s (episode ends)", 0.1, 0, 0.25, 0, 0, 0.5 * 0.1, ends_at=0.5),
    row("B: crossing with a 10 cm gate deficit 0.2 s x 2 feet + 1 face hit (0.1 s)", 0.8, 0.2, 0.25, 0, 0.1, 2 * 0.2),
    row("clean crossing (step up, 1 s station, step down)", 0.8, 0.2, 0.25, 0, 0, 0),
]
clean = rows[-1][1]
print("| behaviour (5 s at the slab) | goal reward per s | <= clean crossing? |")
print("|---|---|---|")
for n, r in rows:
    print("| %s | %+.1f | %s |" % (n, r, "yes" if r <= clean + 1e-9 else "NO"))
fail_a = rows[4][1]
print("\nrefusing (%.1f / s) < failing in arm A (%.1f / s, then the episode ends at value 0): %s"
      % (rows[0][1], fail_a, "yes" if rows[0][1] < fail_a else "NO"))
assert all(r <= clean + 1e-9 for _, r in rows) and rows[0][1] < fail_a

# ---- r2 (coordinator 2026-12-06): arm A's miss costs ACP_SLAB_FAIL_COST (60) x (seconds left + 1) once, then the episode ends.
# Episode totals over a 15 s goal episode from rest at the slab (stall / in-place starts after its 2 s window):
EP, FAIL_COST, T_MISS = 15.0, 60.0, 0.5
tot = {
    "refuse / stand / step in place the whole episode": pc(0.4) * EP - W_STALL * (EP - 2.0),
    "stall at the face after walking up (1 s walk)": W_M2G * 1.0 + pc(0.3) * EP - W_STALL * (EP - 3.0),
    "A r2: attempt, gate miss at 0.5 s (one-off cost, episode ends)": W_M2G * 0.1 * T_MISS + pc(0.25) * T_MISS - FAIL_COST * (EP - T_MISS + 1.0),
    "clean crossing then the goal station (10 s moving, 2 s stations, rest standing at the goal)": W_M2G * 0.8 * 10 + (W_M2G + W_SAG) * 2 + pc(0.25) * EP,
}
print("\n| r2 episode totals (15 s) | goal reward |")
print("|---|---|")
for k, v in tot.items():
    print("| %s | %+.0f |" % (k, v))
v = list(tot.values())
print("\nmiss (%+.0f) < refusing (%+.0f) < clean crossing (%+.0f): %s" % (v[2], v[0], v[3], "yes" if v[2] < v[0] < v[3] else "NO"))
assert v[2] < v[0] < v[3] and v[2] < v[1]
