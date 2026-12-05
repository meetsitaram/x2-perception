# Run C (gaitall_1gpu) at 33,000: turn-station stalls and standing falls

Analysis agent, 2026-12-03 (CPU on the desktop, no node touched). Starts from `docs/findings/C_FAILURES_33000.md`. Sources: saved
trajectories `eval/out/gaitall_033000_routes`, `..._extra_routes`, the same turn routes in B (`gait2_033000/033500_routes`), A
(`fix31ol_033000/033500_routes`), the 31,000 baseline (`ft1_031000_routes`) and C 31,500-32,500 (extra set). Tools and raw output in
`eval/out/c_turns_33000/tools/`: `turns.py` -> `turns.jsonl` (every turn station of every run), `feet.py` -> `feet.json` (feet,
ground, loads, centre of mass), `homes.py` (end-station geometry and goal bearing), `plan.py` (planner targets from a re-simulation
with `c_failures_33000/tools/run_rec.py`).

## Answer first

**Turn stalls are a learned failure, not a healthy refusal.** The robot does turn in place: in the 8 stalls it turns 14-149 deg in
the first 2-5 s at the station, then stops with 20-38 deg still to go (eval tolerance 20 deg) and stands for the rest of the 60 s.
The 0-11 deg "in the last 15 s" was the standing tail, not a refusal to start. 5 of the 8 stand on flat ground where rotating the
feet by the residual angle about the pelvis changes the ground under them by 0.0 cm; the same stations are passed by other runs or
checkpoints (7 of 8). Passing stations also stop short, at 10-18 deg (median 12): every run, the 31,000 baseline included, stops
turning at about 10-35 deg error, and whether a station passes is decided by which side of 20 deg that residual lands.

**Cause (training code):** a training station advances after 1 s inside the 0.2 m disc **with no heading condition**
(`env.py` 1229-1232: `nxt = gm & ~last & inside & (~station | held)`, `held = g_stand >= 50`). The eval advances only once the
heading is within 20 deg. Turn-in-place stations need 116-138 deg (median per family) and the policy turns at about 0.6-0.8 rad/s,
so in training the next waypoint arrives while 60-90 deg are still to go and the rest becomes a walking turn. The state the eval
tests - standing in the disc, goal vector near zero, heading error 0.35-0.65 rad, for longer than 1 s - is never trained, and
standing still for 1 s is exactly what advances a station in training. The stall / in-place penalties do NOT fire on a correct
in-place turn (eligibility needs the waypoint within 45 deg of the heading AND distance > 0.2 m: `zones.py` 832); they are not the cause.

**Standing falls (5):** the 2 homes falls are an eval / deploy goal artefact on a cramped end station: the route's end point sits 4-6
cm from a 9-18 cm block edge with a 0.8-0.9 m wall 0.25-0.35 m away, and the adapter's end-station heading goal flips between "hold
the current yaw" (distance < 0.15 m) and "face the end point" (0.15-0.2 m, the point is behind the robot: bearing 120-160 deg), so
the robot turns 100-260 deg on the spot with zero commanded speed and steps half onto the block edge until it tips. The 3 turn-station
falls are the turn done straddling an obstacle (one foot on a 9 cm 4x4, a 13 cm nosed tread edge, a 4-10 cm wedge): single-support
phases with the centre of mass 0.10-0.15 m outside the stance foot, heels 13-14 cm over a tread edge, then a knee or shin hits.

## 1. Turn stalls

### What the robot does at every turn station (C 33,000, 34 turn routes, 45 stations reached)

need = heading error on entering 0.25 m of the station; left = error at the end of the walk; t = time in the disc.

| Route (station) | need | turned | left | t in disc | ground within 0.6 m (up / down, first edge) | other runs at this station |
|---|---|---|---|---|---|---|
| beam_pile L1_v0 r14 (k4) | -69 | -43 | -27 | 46 s | +0.09 / 0, 0.16 m (4x4 lying) | B33000 x -23, B33500 P -14, A x -34/-25, base P -11 |
| beam_pile L2_v0 r10 (k4) | 71 | 45 | 26 | 46 s | +0.09 / 0, 0.32 m | B x 31/37, A P 13/20, base P 13 |
| nosed L8_v2 r10 (k5, 1.29 m top) | -169 | -149 | -20.x | 46 s | 0 / -1.29, 0.24 m | B P 2 / x -3, A x -21 / P -1, base x |
| real L1_v5 r7 (k5, 0.50 m landing) | -66 | -32 | -34 | 46 s | +0.04 / -0.15, 0.24 m | B P -17/-20, A P -8/-14, base P -5 |
| real L5_v8 r8 (k1, 1.75 m top) | -136 | -109 | -27 | 46 s | 0 / -1.75, 0.16 m | B P -14/-1, A P -18/-14, base P -5 |
| slopes L4_v0 r14 (k2) | 106 | 75 | 31 | 46 s | +0.01 / -0.11 (slope) | C31500-32500 P 18/11/19, base P 14 |
| wedge_field L0_v2 r12 (k4) | -53 | -14 | -38 | 46 s | +0.01 / -0.10 (wedges) | C31500-32500 P, base P -14 |
| wedge_field L6_v1 r14 (k6) | 151 | 119 | 32 | 46 s | +0.12 / -0.05 | C32000/31500 P, C32500 x, base P 1 |

Ground under the feet at the stall end, and under the same feet rotated about the pelvis by the residual angle (`feet.json`):
- flat, rotation changes nothing (0.0 cm): beam_pile L1_v0, L2_v0, nosed L8_v2 top, real L5_v8 top (4 of 8; slopes L4_v0 within
  3 cm, so 5 of 8 have open ground).
- real L1_v5: rotating would put the right foot's outer corner 12 cm over the landing edge (a half-step back first would clear it).
- wedge_field L0_v2: left foot would move 7.5 cm down / 3.7 cm up across a wedge; L6_v1: left foot onto a 13 cm wedge face.
  Both are terrain the same policy crosses walking, and the same stations pass in earlier checkpoints.
- Both feet loaded 116-312 N each, centre of mass 0.07-0.13 m inside the support polygon, tilt under 5 deg: a calm stand.

Across runs (`turns.jsonl`): stations passed / reached and the residual where they stopped:

| Run | turn routes passed | stations passed | stalls (residual deg) | passed: median residual |
|---|---|---|---|---|
| C 33,000 | 18 / 34 | 34 / 45 | 8 (20, 26, 27, 27, 31, 32, 34, 38) | 12 |
| C 32,500 / 32,000 / 31,500 (extra set) | 10, 9, 10 / 14 | 16-17 / 20 | 1-3 (24-32) | 11-14 |
| B 33,000 / 33,500 | 10, 11 / 20 | 22 / 30 | 4 / 3 (21-37, one 76) | 12 / 9 |
| A 33,000 / 33,500 | 11 / 20 | 20-22 / 29 | 4 / 3 (21-38) | 10 |
| baseline 31,000 | 16 / 34 | 34 / 46 | 5 (4-52) | 10 |

So no run turns cleanly to the target; all of them settle 10-35 deg short. C 33,000 is not worse than the baseline on turn stations
(34/45 vs 34/46); its 8 stalls are the same habit landing on the wrong side of 20 deg.

### Commands and planner

- The yaw command reaches the policy. At a turn station the harness sets `hold` with a target heading; the ACP adapter's goal is
  (bounded_goal(point, r 0.2), heading error) = (|g| 0.1-0.85, 0.35-0.66 rad) during every stall (`eval/adapters/acp.py` 313-315).
  Training uses the same form (`env.py` 790-791, heading error unclamped). The harness's own yaw command (0.5-1.0 rad/s in traj
  `cmd`) is not an ACP input.
- Planner: re-simulated all 8 stalls and the 3 turn-station falls with the recorder (`plan.py`; every re-simulation ended with the
  scored reason and time). Over the last 15 s the planner's foot targets do not move (median = max within 1 cm): the pair sits at a
  fixed point. Three kinds:
  - plans no turn (3: beam_pile L1_v0, L2_v0, slopes L4_v0): both targets 2-5 cm from the current feet, planned stance line
    within 3-5 deg of the feet line;
  - plans the turning step, the tracker does not take it (3: real L1_v5, real L5_v8, wedge_field L0_v2): one foot target 9-17 cm
    from the foot, planned stance rotated 31-35 deg / 14 deg in the turn direction (matches the residual, -33 / -27 / -40 deg);
  - one foot target 5-12 cm off, the other foot marked invalid (occupancy < 0.5) (2: nosed L8_v2 top, wedge_field L6_v1).
  So both halves stall: in 3 cases the planner asks for nothing, in 5 it asks for a step that the tracker never lifts a foot for.
  Both were trained together in goal envs under the same 1 s station rule. During the 3 falls the targets move (median 9-21 cm,
  stance rotated up to 55-70 deg): turning steps are planned and taken, onto the obstacle.

### Training exposure

- Goal tiles (local copy `goal_tiles_v5u.json`; C trains v5zb = v5z + ext_beam_pile, routes otherwise the same generator): 1,667 of
  5,683 tiles have a turn in place (1,940 turn stations), median turn 116-138 deg per family, drawn 4x as often (`ACP_GOAL_TURN_REPEAT=4`).
  Exposure to turn stations is large; what is missing is staying at them until the heading is right.
- Reference turn sets (`ACP_SET_W_MULT=pico1128:3,turn_place:3`): turn_place_v1, pico1128(c)_turns_flat/2x2/4x4 and
  tp_stairs_turn are 34.5 % of the reference environments (17 % of all). Those clips track reference contacts with the goal from
  the reference root; the 2x2 / 4x4 ones turn while stepping over an obstacle (ARMS_FLAT_STEPS section F). They teach turning steps,
  not the goal-env station rule.
- Rewards at a training station (inside 0.2 m): turn_prog 25 per rad of heading error removed (env.py 1167-1171), turn-look terms
  (lead 5, inner 50, alt 25, drift -10) only while the error is over TURN_ON 0.3 rad, standatgoal 20/s only within PSI_TOL 0.17 rad.
  Finishing the last 0.45 rad is worth about 11 (turn_prog) plus at most the rest of the 1 s station of standatgoal; then the station
  advances anyway. Below 0.3 rad (17 deg) the turn-look terms stop, which matches the 10-18 deg where passing turns stop.
- Stall / in-place penalties (`approach_terms.py` 125-153, `zones.py` 824-836): eligible only when the waypoint lies within 45 deg of
  the pelvis heading and is farther than goal_r (0.2 m). A robot turning in place inside the station disc is never charged; an
  in-place turn is not penalised as a stall.

### Fix (training, ours; needs the reward-hacking check before launch)

1. Station advance needs the heading: `nxt = gm & ~last & inside & (~station | (held & psi_ok))` with psi_ok = |heading error| <
   0.26 rad (15 deg, tighter than the eval's 20) and the 1 s count restarted while psi_ok is false; keep a time-out (e.g. advance
   after 6 s in the disc) so a stuck env does not sit to the episode end, and do not count a timed-out station as reached.
2. Pay the at-goal part of move2goal (g_xy) at a turn station only while psi_ok, otherwise standing in the disc with the wrong
   heading would become the paid behaviour once the station no longer advances by itself (this is the reward-hacking risk of fix 1).
3. Optional: extend turn_head / turn_prog to 0.1 rad (TURN_ON 0.3 -> 0.1) so the last 17 deg are paid.
Reward-hacking table to compute on CPU before launch (per s, at a turn station, residual 0.45 rad): (a) stand still, (b) turn to
within 15 deg and stand. Today (a) loses only ~11 vs (b); with fixes 1-2 (a) earns no g_xy and no advance.

## 2. Falls while not walking

Feet: toe / heel gap = sole corner height above the ground under it (min, max; > 0.09 with ground 0 / 0.09 under the same foot =
the foot straddles an edge). Load = vertical foot force from the harness. CoM margin = horizontal distance of the centre of mass
inside (+) the hull of loaded feet. Samples every 0.25 s over the 2 s before onset (`feet.json`).

| Route | What the robot was asked | Feet and forces in the last 2 s | Centre of mass | What started it |
|---|---|---|---|---|
| homes L6_v1 r1 (end station) | stand at the end point; harness cmd 0; ACP goal: heading goal flips (see below) | alternating single support (L 450/0/36/0/0/0/459/0 N, R 0/223/0/83/153/346/0/320 N): stepping, never both feet down; left foot over the 0 / 0.18 m block edge, toe or heel 0.18 m below / 0.1-0.3 m above the ground under it | -0.04 to -0.18 m (outside) most samples | the robot rotates 97 -> -163 deg (100 deg+) on the spot from 8.6 s while the end point is 0.15-0.23 m away and 120-160 deg behind it; the turning steps land on the block edge; tilt 22 deg at 11.1 s |
| homes L6_v2 r1 (end station) | same; harness cmd 0 | right foot half on the 0.18 m block at 11.9 s, then off; left foot carries 400-1,100 N alone for 1.5 s; last step right foot 7 cm below the ground under its toe (on the edge) | +0.04 to +0.12, 0.0 at onset | overshoots the end point (0.04 m), the bearing flips 27 -> -132 deg, distance re-crosses 0.15 m and the goal heading switches to "face the point": the robot yaws 72 -> -3 deg next to the block |
| beam_pile L1_v2 r13 (turn station) | turn to -108 deg, ACP heading error 0.5-1.0 rad | right foot on the 9 cm 4x4 with its heel 0.19-0.21 m above the floor under it (half off the beam), left on the floor; single-support turning steps | -0.04 to -0.15 m in single support | turning while straddling the 4x4; last 0.5 s both feet unloaded, knee then shin on the 4x4 (eval events) |
| nosed L2_v2 r3 (0.48 m top, turn station) | turn to 83 deg | left heel 13-14 cm over a tread edge (toe on the 0.51 m tread, heel above the 0.38 m one) for 0.7 s, right foot 1,441 N with the heel 14 cm over the edge | -0.03 to -0.15 m at the end | a turning step put each heel over the nose edge in turn; the foot rolls off, left knee hits (dv 1.3) |
| wedge_field L8_v1 r14 (turn station) | turn to -108 deg | left foot on the wedge (heel 8-19 cm above the ground under it), right foot on the floor taking 1,127 N alone | -0.10 to -0.13 m | turning steps across the wedge crest; 0.56 m from the station at the end (it drifted off the disc while turning) |

### The end-station heading goal (homes)

`eval/adapters/acp.py` 277-282: on a final waypoint without a heading the adapter holds the yaw it had when the distance first
dropped below 0.15 m; as soon as the distance is over 0.15 m again the hold is cleared, and line 313 then asks the policy to face the
end point (bearing). Inside the eval's 0.2 m disc that bearing is arbitrary (behind the robot after a small overshoot: 120-160 deg
here). In training the end-station goal is the route's stored heading (env.py 790), never the bearing. So the adapter asks for a
large turn on the spot exactly where the robot is meant to stand, and on these two routes it does so 4-6 cm from a block edge.
The end point itself (3.0, -3.4) is cramped: L6_v1 ends on the 9 cm block with its edge 4 cm away; L6_v2 ends on the floor 6 cm
from a 18 cm block; a 0.81-0.90 m wall is 0.25-0.35 m away in both. Both routes pass and fail alternately at 31,500-33,000 (L6_v1:
F P P F; L6_v2: P F P F).

### Fixes

- Homes (eval / deploy adapter, not training): latch the hold heading once for the whole final station (set it when the robot
  first enters the 0.2 m arrival disc, clear it only when the waypoint changes), and never send a bearing to the point inside the
  disc. Same rule in the deploy node if it copies this adapter. The eval monitor owns the adapter; the change touches all ACP scores,
  so it goes through the coordinator. Also review the end points of homes L6 (a stance footprint must fit on one level).
- Turn-station falls: fix 1 above does not remove them (the policy turns while straddling). Training data has the straddling
  turns only in pico1128 2x2 / 4x4 references; a turn station in the goal tiles never puts the robot on an obstacle edge on purpose.
  Proposed (ours): in the planner / tracker reward, charge a stance foot with its heel or toe more than 5 cm over an edge during a
  turn (the swing_brush / desc_support machinery measures the same thing), and add goal-tile turn stations next to 4x4s,
  wedges and tread noses so the turn-in-place-beside-an-edge case is trained. The eval routes stay as they are (held-out course).

## Fix verification (eval monitor, 2026-12-03 12:35-12:45 UTC)

The coordinator's fix: `eval/adapters/acp.py` latches the hold heading of a heading-less hold waypoint once the robot is first
within 0.15 m of it, keeps it while the harness hold flag stays on, and clears it when the waypoint changes or the hold flag drops
(env `ACP_HOLD_LATCH`, default 1; 0 = old rule); `eval/adapters/acp_depth.py` skips its own older copy when the latch is on.
Checked on the desktop CPU, 33,000 = `~/acp_robot_candidates/gaitall_033000`, under the shared CPU lock, same env as the gaitall
watcher. Tools and logs: `eval/out/c_latch_verify/` (run.sh, homes_an.py, compare.py).

1. The two homes routes (run_rec.py, same seeds 6200 / 6150). Spin = yaw span from first arrival within 0.15 m of the end point
   (on the last waypoint) to the end of the trial; heading error = final yaw minus the arrival yaw (no target heading on this point).

| Route | Latch | Result | Spin at end station | Final heading error | Max distance from point | Fall |
|---|---|---|---|---|---|---|
| homes L6_v1 r1 | 0 (old) | fail | 152 deg | 140 deg | 0.28 m | yes, pelvis 62 deg (same as the scored 33,000 row) |
| homes L6_v1 r1 | 1 | fail ("not a stand") | 37 deg, all of it in the fall; 2 deg over the 2.5 s it stood | 36 deg (2 deg before the fall) | 0.35 m (0.10-0.13 m while standing) | yes, 1.8 s after the end stand: keeps stepping in place on the 9 cm block with both feet striking its side face (y = -3.526, 480-1,033 N), many edge landings, then left shin on the block |
| homes L6_v2 r1 | 0 (old) | fail | 168 deg | 133 deg | 0.32 m | yes, pelvis 63 deg (as scored) |
| homes L6_v2 r1 | 1 | **success** | 1 deg | 1 deg | 0.15 m | no |

The spin is gone on both. L6_v1 still falls, now from the cramped end point (block edge 4 cm away, see above), not from a turn.

2. Full sets, latch on (`eval/out/gaitall_033000_routes_latch`, `eval/out/gaitall_033000_extra_routes_latch`, same plans, levels,
   seeds and probe_routes_perfect.py call as the watcher), per route against the scored 33,000 logs:

| Set | Scored 33,000 | Latch | Changed routes |
|---|---|---|---|
| A/B set (156) | 136/156 | 135/156 | beam_pile L9_v2 r9: success -> fall (beam_pile 12/18 -> 11/18) |
| extra families (144) | 135/144 | 136/144 | homes L6_v2 r1 fail -> success; homes L6_v1 r1 fall -> "not a stand" (fall after the stand) (homes 16/18 -> 17/18) |
| both (300) | 271/300 | 271/300 | 3 routes; every other route identical, including every turn-station route |

beam_pile L9_v2 r9 (seed 5450): the two trajectories are identical to the step until 17.94 s, on the last waypoint, hold on, 0.115 m
from the point (old rule: the hold had been dropped at an earlier excursion over 0.15 m and re-taken, so the held yaw differed).
In both runs the robot then leaves the 0.2 m disc (0.22 / 0.29 m); the harness drops the hold flag, the adapter clears the latch
and goes back to walking to the point with its bearing, and the robot turns 110-170 deg. Old: it walks back and stands (success
at 20.8 s). Latch: it re-enters (0.06 m), leaves again, goes 0.9 m away and falls at 21.3 s. So this is end-station behaviour
too, and a weakness of the fix as built: the latch survives only while the robot stays inside the arrival disc. Clearing it only
on a waypoint change (the rule proposed above) would have kept the heading here; open for the coordinator (adapter owner).

3. Holds with a target heading and pad modes: unchanged. Code: the latch branch needs `target_heading is None`, so a turn station
or any hold with a heading goes to the same goal code as before (the only difference is that the unused `hold_yaw` is not cleared
there); the pad branches (`back`, `turn` carry a heading; `walk` is not a hold) come after the latch block and are untouched;
APP_PAD is off in these evals. Data: no turn-station route changed in the 300 (34 turn routes are in the sets).

From 2026-12-03 every ACP score uses the latch (default 1); scores before that used the old rule.

## Not shown

No render was made: the stall is a standing robot 20-38 deg short of the target, which the numbers say better than a clip.

### Latch v2 re-run (eval monitor, 2026-12-03 12:42-12:50 UTC)

Adapter version 2 (`ACP_HOLD_LATCH=1` default): the latched heading is kept outside the 0.2 m disc on the same waypoint, the robot
walks back with the "face" branch (goal to the waypoint, heading held), the latch is cleared only when the waypoint changes. Same
env, seeds and CPU lock as above; tools `eval/out/c_latch_verify/run2.sh`, `homes_an2.py`; logs `log2_*`, `three2.done`, `rec2/`, `run2/`.

| Route | Latch 0 | Latch v1 | Latch v2 |
|---|---|---|---|
| homes L6_v1 r1 | fail, spin 152 deg, heading err 140 deg, fall | not a stand (fall after stand), 37 deg | **success**, spin 5 deg, heading err -5 deg, max 0.07 m from point, no fall (block foot hits 6, penalty 5.0) |
| homes L6_v2 r1 | fail, spin 168 deg, err 133 deg, fall | success, spin 1 deg | **not a stand**: fall 1.1 s after end stand (pelvis 0.34 m), spin 48 deg, err 26 deg, max 0.45 m from point, 17 block foot hits |
| beam_pile L9_v2 r9 (seed 5450) | success | fall at 21.3 s | **fail, "left the course"** at 20.9 s: spin 67 deg, err 39 deg, max 2.17 m from the point |

Note the two homes routes swapped roles against v1: v2 fixes L6_v1 and breaks L6_v2. v2 does not remove the spin tendency, it
shifts it (small changes in arrival give different outcomes). beam_pile r9: reaches the last point at 17.5 s ((1.07,-0.47) vs point
(1.09,-0.41)), drifts to x = 1.36, comes back through the point at about 19.5 s without stopping (yaw -37 to +10 deg), and keeps going
to x = -1.07 (2.17 m past), so the face-branch walk-back overshoots the point instead of stopping; not diagnosed further.

Full sets (`eval/out/gaitall_033000_routes_latch2`, `..._extra_routes_latch2`), against the latch=0 scored logs:

| Set | Latch 0 | Latch v2 | Changed routes |
|---|---|---|---|
| A/B (156) | 136/156 | 135/156 | beam_pile L9_v2 r9 success -> left the course |
| extra (144) | 135/144 | 137/144 | homes L6_v1 r1 fall -> success; homes L6_v2 r1 fall -> not a stand (still fail, later fall); slopes L8_v2 r15 time limit (8/9 waypoints) -> success (not examined; v2 changes behaviour at a heading-less last hold, so the route is plausibly an end-station case) |
| both (300) | 271/300 | 272/300 | 4 routes with a changed outcome plus one changed failure reason; all others identical |

No turn-station route changed outcome.
