# slab19WALL: the wall experiment (2026-12-07), kept out of the main run until proven

User: "We cannot let [the robot] hit that board in any way"; "we should not bump into any of the outer fence / walls"; "we got to make sure
they are separated from obstacles and stairs"; "add it as its own experiment and dont mix that to main until proven".
Finding: docs/FINDINGS.md X24 (B1 end panel) and the wall-contact rescoring in eval/out/slab19D/notouch_B1/.

## What it changes (all behind flags; flags_slab19WALL.env; the control arm runs the same code with none of them)

| switch | what | why |
|---|---|---|
| ACP_SEEN_TALL_WALLS=1 | per-route maps (acp/route_seen.py): every wall box (top > 0.45 m, bottom < 1.2 m over the floor, raised rails included; not ground the route stands on) stamped over every cell it overlaps; a wall label beside the height (Terrain.wall_top) | a box was stamped only where a cell centre fell inside it: the 1.2 cm B1 panel was missing over half its length; the corridor family's thin walls were missing in all 240 tiles |
| ACP_SLAB_WALL_LABEL=1 | the wall term reads the label ("is this a wall"), not "any cell 0.45 m above the sole" | a 1 m landing or stair and a 1 m fence look the same as heights |
| ACP_SLAB_WALL_FOOT_R0/R1 0.17 / 0.33, PELVIS 0.25 / 0.41 | full charge inside ~10 cm of the shoe and the trunk | user: a margin, not only contact |
| ACP_SLAB_WALL_ARMS=1 (R0 0.08, R1 0.24, W 0.5) | elbows and wrists in the same proximity term (a wall up to the arm's height) | arms and hands make most wall contacts |
| ACP_ARM_WALL_FORCE=1 | arm contact charged by force (1 at 200 N per arm) | coded and approved 2026-12-06, then off |
| launch gate (acp/realism_gate.wall_cover) | refuses a launch while any wall of any trained family is missing from the map or the label | the reverse check |

## Run (acp2, 1 GPU, 12,000 envs; CPU gates on acp)

```
HOME=$NODE_HOME ARM=wall    MODE=smoke bash launch_slab19WALL.sh; python smoke_check_WALL.py <run> wall
HOME=$NODE_HOME ARM=control MODE=smoke bash launch_slab19WALL.sh; python smoke_check_WALL.py <run> control
HOME=$NODE_HOME ARM=wall    MODE=run   bash launch_slab19WALL.sh      # 2,000 iterations from START (default: the main run's start, 38,250)
HOME=$NODE_HOME ARM=control MODE=run   bash launch_slab19WALL.sh      # after the wall arm (one GPU job per node), or on the desktop 5090
```
Every launch rebuilds the route maps and runs the realism gate (seen-phys audit 40-60 min uncached, wall cover ~40 min).

## Proof before anything goes into main (same checkpoint iteration for both arms; teacher maps; eval with EVAL_SEEN_TALL_WALLS=1 for the wall arm, off for the control)

1. NIST ours_v4, 150 trials (fixed / vary / pad, 50 each), harness `wall_contact` + eval/tools/notouch_rescore.py:
   - trials with a contact on any wall box (any body part, events or replay): **0 / 150** (95 % upper bound 2.4 %); the B1 panel **0 / 150**
   - trials whose minimum clearance to any wall is under 5 cm: **at most 8 / 150 (5 %)**, reported per body part and station (warning, not failure)
   - headline success: **not below the control's by more than 8 / 150**; success with the wall rule (headline and no wall contact) above the control's
2. No regression on stairs and slab (scorer_D families a-e, fixed episodes, det): slab **100 / 100**, stairs up **40 / 40**, stairs down
   **40 / 40**, garage up / down **20 / 20** each, and in noisy mode no family more than 1 trial below the control; falls not above the control's.
3. NIST stairs (stairs_v4 attribution, as eval/out/nist_v4_app_20261206/stairs_*.txt): toe / shin / side hits per trial not above the control's.
Today's baseline (rescoring, old eval): every scored policy touches a wall in every NIST trial (0 / 150 successes under the wall rule).
