# For the user: open decisions

Kept by the coordinator (user, 2026-11-12: "Go with your recommendation if I don't respond and keep it as todo list for me").
Each row is a decision or a fact the user was asked for. Until the user answers, the team goes with the coordinator's
recommendation in the third column, and that is recorded as a decision made without the user in `agentic/state/STATUS.md`. The user can
overturn any of them; the last column says what overturning costs. Answered rows move to `agentic/docs/USER_RULES.md` and are removed
here. Not covered by this rule: git commits and pushes (held until the user says so), anything that deletes data, starts a
second GPU job, touches the local G1 run, or changes a held-out apparatus course.

| # | Asked | Question | Going with (coordinator's recommendation) | To overturn |
|---|---|---|---|---|
| 1 | 2026-11-12 | The leaning board at the door of our apparatus is modelled as a solid wedge up to 0.48 m; the real board has open space under it. Correct the course model? | Wait for the labelled test (board as a tilted box; SSR's stalled trials, ACP and Hiking for side effects). The held-out course is not changed without the user's yes, whatever the test shows; the result will be put here. | Nothing yet. |
| 4 | 2026-11-12 | Should a track's own eval command rule be its headline number (SSR's 0.40 m/s speed floor, ACP's turn rule), as Hiking's already is? | No: the standard command stays the headline for SSR and ACP; the variants are run and reported beside it, labelled. Hiking's card stays its standard because it is its training command. | Re-label existing results; no re-runs needed. |
| 5 | 2026-11-12 | Hiking's chest camera (61.6 deg down, 58 deg vertical field, as the real RealSense) sees from the toe tips to 1.66 m ahead when upright; the user asked for about 10 cm behind the toes to at least 2 m. The policy bends its waist back to the joint limit (-18 deg) in every checkpoint, which reaches 3 m and loses the feet; nothing in the reward resists it. 2 m cannot be met by pitch alone with a 58 deg field (it needs about 67 deg). Options: (a) pitch the camera up about 5 deg (56-57 deg down): toe tips to 2.0 m; (b) a wider field, which the real camera does not have; (c) leave the mount and penalise the lean. Is the real camera's pitch adjustable, and to what? | Leave the mount and the lean as they are for now (watch item; torso pitch is logged per terrain from v4h on). Option (a) is the recommendation if the real mount can be pitched up 5 deg: a fine-tune, not a restart, as its own change after the extended-map trial. Not done without the user, because training must match the real mount. | Revert the pitch at a restart; a short dip while the depth encoder relearns. |
| 6 | 2026-11-12 | The full route is run only after a checkpoint passes all five station legs (the user's rule). What counts as passing a leg? | 45 of 50 on each leg, the same mark as the obstacle levels. | Change one constant; re-read existing leg scores against the new mark. |

| 12 | 2026-11-26 | Launch a cloud GPU node to fine-tune ACP (stage-3 checkpoint) on terrain-park extended_v5 (extended_v4k + stepping_stones: pillars over a pit, up/down steps, winding turns; ACP on perfect maps crossed 3 / 24 on the first version). User, 2026-11-26: "Before we launch cloud gpu, we need to add more terrain routes". | Not launched. First: more routes (high-rise stairs and the other gaps the route survey finds), then the launch decision with the route counts | launch now with the current routes |

## Standing items (no decision needed, for the user's attention)

- Git: nothing has been committed or pushed since 2026-11-12 about 04:58 UTC, by the user's instruction. The working tree holds
  all of today's changes.
- The claude.ai dashboard cannot be reached from this session; only the local page (`http://localhost:8765/preview.html`) is
  current.
- Review later: `agentic/docs/REVIEW_LATER.md` (SSR's action scale).

Added after the audit (same columns as the table above):

| 7 | 2026-11-12 | Eval floor: replace the height-field physics floor with planes and boxes (audit, 2026-11-12); all apparatus scores get re-run and may move a few points | Do it (acting on this) | done 19:00 UTC: solid floor is the default; ACP 7,000 scored 27/50 on it against 26/50 control |
| 8 | 2026-11-12 | Stair tiles on your extended map put the stair foot 0.6-1.0 m from the tile edge, so there is no room for side approaches or a walk-in. Regenerate the straight / L / U stair tiles with the foot 2.5-3.0 m inside the tile, as a separate added set (your original map untouched)? | Do it (acting on this) | open |
| 9 | 2026-11-13 | The new simulator pre-flight fails every current build (real defects: feet trapped at edges, hands and wrists sinking into terrain in the GPU simulator). Allow a launch while they are being fixed if it is no worse than the running build and each failure has an owner and a fix date? And: depth limit 5 cm for feet and sustained contacts, 10 cm for brief non-foot impacts? | Yes to both (acting on this) | open |
| 10 | 2026-11-13 | ACP back to the paper on the 25 paper-specified items | Decided by the user: yes, except the goal terrain (keep our families + the extended map), env counts and data choices | done |
| 11 | 2026-11-13 | Double the simulated robots on SSR and Hiking at their next planned restarts | Decided by the user: go with the recommendation (yes) | done |
- (2026-11-13) ACP depth student (teacher-student DAgger, depth -> height map under the ACP policy): revisit once ACP performs well with the perfect height map (user). Needs a GPU node (SSR's frees at 20,000) and a teacher checkpoint.
- (2026-11-14, user) Stall penalty: penalise staying in one place for a long time while a forward command is active (Hiking first; SSR has a similar candidate). Not implemented yet; owner Hiking agent, after v9's first judgement.
- (2026-11-15, user, after waking) Depth camera -> height map for ACP: run the literature review (last 12 months, depth-camera terrain mapping for legged/humanoid robots), then decide the approach. Paused 2026-11-15 ~06:45 UTC; plan in agentic/docs/USER_RULES.md "Depth camera -> height map for ACP".
- (2026-11-15) Depth camera -> height map notes, survey summary and draft plan: docs/TODO_depth_to_heightmap.md (parked by the user).

- 2026-11-27, arms in the ACP fine-tune: arm-target input with swing / tucked / two-hand / one-hand carry modes and 0-3 kg payloads (recommended), or only rewarding the default arm pose while walking. Unanswered: going with the recommendation (finding in docs/FINDINGS.md 2026-11-27); written on CPU, not run until the cloud launch.
- 2026-11-27, gain set for the ACP fine-tune: keep the vendor MC set the robot deploys with and randomise around it (kp x0.75-1.15, kd x0.6-1.4; what s3_v5 does), or switch to SONIC's armature-rule gains (about twice ACP's damping)? Recommendation acted on: keep MC for this fine-tune; switching gains needs its own run and a deploy change.

- 2026-11-28, **replace the 334 generated / fitted reference clips that are not from our own captures with ones made from our Pico captures** (the generated clips rely on BONES-SEED stair-climb, standing and turning motions; their file names are not kept in this repo) (user: "put a todo action to get those 334 clips later from our own captured motions. I will have to find some pico motions captured for that"). What is needed (the current sets are in ACP training at about 20 % of reference sampling, about 32 min of motion in total):

  | Set to replace | Clips | Length | Motion needed from our captures | Terrain fitted to it |
  |---|---|---|---|---|
  | fitted stairs, climbs | 113 | 565 s | walking up (86) and jogging up (27), starting from a stand | random flights, risers 14-19 cm |
  | fitted stairs, low risers | 82 | 393 s | walking up (33), jogging up (6), walking down (43) | risers 10-15 cm |
  | fitted stairs, descents | 57 | 261 s | walking down (54), jogging down (3), feet facing down | random flights |
  | stand on an edge | 78 | 555 s | standing still / idling, weight shifts | a raised box edge or corner under the feet |
  | in-place turns | 4 | 155 s | in-place turns | none (already covered: 56 Pico turn clips of 2026-11-28) |

  **User's part:** find or record the source motions. Already captured and usable: terrain-park data/2026-10-30 (walks on a real two-step stair; 149 takes), data/train_sets/tp_stairs_all_v1_1 (our captured stair walks), the 2026-11-28 crossings (flat walks with long steps). Still missing, to record with `bash capture/session.sh <date>` in terrain-park: (1) flat walks at slow / normal / brisk pace, 4-6 m, starting and ending in a stand, 10+ takes each; (2) the same with shorter steps (stairs need 25-30 cm treads); (3) standing still for 20-30 s in a few natural stances, with weight shifts; (4) if a real stair is at hand: 5+ climbs and 5+ descents, walking and slightly faster.
  **Coordinator's part:** the stair fitter that runs on our own walks (terrain-park tools/fit, in progress 2026-11-28), a stand-on-edge fitter, build the sets, compare them in training against the current ones, then swap. **Recommendation (acted on if no answer):** keep training on the current sets until the Pico-derived ones match their finish rates; do this after the competition unless captures arrive earlier.
  - 2026-11-28: the user will record stair motions with the Pico later today ("of better quality" than stairs generated under flat walks). Then: retarget, fit the real stair to the takes (terrain-park tools/fit_stairs_x2.py, as on 2026-10-30), cut climbs / descents, build sets with mirrors, review renders. The flat-walk stair fitter (branch stairfit-from-pico, local, unpushed) stays as a fallback for riser / tread variety.
- 2026-11-28 (user): "once that is done, can you run some analysis and breakdown of what part of our training pipeline is taking the most time for training - to explore optimizations in future to cut down the training costs" -> after the local adaptive run is started: a timing breakdown of one training iteration (simulation step, observation build incl. planner decode and height scans, policy forward, reward / bookkeeping, PPO update, planner update, recorder flush, logging / checkpoints), on the node's settings; report with options and expected savings; owner coordinator. User, same day: "mainly differentiate planner vs tracker - who is taking more time": the headline of the report is planner cost (its forward pass for every robot every step + its 10 updates + recorder / buffer) against tracker cost (policy forward + PPO update + value networks), with simulation and the rest as separate lines.
  - 2026-11-28 18:50 UTC: first breakdown done on the desktop (docs/FINDINGS.md): planner 32 %, tracker 7 %, physics 27 %, height scans 20 %. Open for the user: replanning every second step (not the paper) - recommendation: no, take the exact savings first (scan reuse, half-precision planner forward).
- 2026-11-28 (stairs captures): the garage-stair takes have the right leg captured poorly at the source (user confirmed on the raw skeleton: "one leg definitely looks like captured very poorly"; right ankle lifts 5-11 cm vs 20-31 cm left on all 8 climbs, robot scale). **User's part:** check the right ankle tracker (strap, pairing as right foot, battery, calibration pose) and re-record the stair climbs / descents / turns; a 10 s flat-walk check take first, viewed as a skeleton (`~/pico_stairs_scratch/source_skeleton/skel.py TAPE OUT.mp4 "caption"`) before recording the session. **Recommendation acted on until then:** no stair reference set is built from the 2026-11-28 climbs; the generated-leg sets stay labelled as generated and are not added to training.
- 2026-11-28 (user, driving the sim by gamepad; the robot wedged between a post and a wall at a stair foot): "when robot is stuck at such corners, there is no safe way out. next runs, add a todo note for some back stepping even though it doesn't have a camera view - it is a last resort and will have chances of failure." -> for the next training session: backward stepping as a last-resort command (pad: stick back; goal behind the robot at low speed, a few short steps), trained on flat ground and beside walls / posts with the height map behind the robot unknown (the camera does not see it; use the map's memory where it exists, flat assumption otherwise), reported with its failure rate. Also from the same session: plain "stop here" stations and routes that end on a tread for the stair families (docs/FINDINGS.md 2026-11-29). Owner coordinator; not started (the node is being shut down).
- 2026-11-30: (answered: confirmed, "do it") swing_brush term
- (2026-11-30) 8-GPU s3_all8: roll back to ckpt 24,750 with ACP_SWING_BRUSH=0, keep logs_sq (script models/acp/code/ops_g8/restart_brush_off.sh). Recommendation: yes. Evidence: goal falls 0.16 -> 0.31-0.50, 4x4 course 25,250-26,250 mostly bad at 0.55-0.74 m/s, stairs worse. Blocked: the agent's run was refused by the permission check; needs the user's 'roll back'. (swing_brush rollback)
- (2026-11-30, for later review) Strike perturbation size: big enough to recreate real-world stumbles, small enough not to impede learning recovery (user). Next: compare training/sim strike strength (hold 0.15 s, p 0.4) with real stumbles from the 2026-11-30 black boxes.
- (2026-11-30) harvest thresholds (harvest thresholds): recommended plan 8 cm, roll 10, pitch 12, waist 12, rate 85, speed 0.5 (15 % kept in the pilot vs 3.4 % strict). Acting on it provisionally.

## Before the Nebius fresh run (2026-11-30 late)
Decisions for the user (recommendation in brackets):
- Stiff contact for solid boxes, solref 0.01 like the height field, in training, eval and config/sim_realism.yaml (yes: feet sink 1.0-1.2 cm into boxes otherwise).
- Sole corners in the clip glitch check (informational only; judge by collision spheres + foot box).
- Commit and push today's uncommitted code (yes, before launch).
Must finish before launch:
- Strike-perturbation strength vs the real stumbles in the 2026-11-30 black boxes.
- harvested-motions: stiff-box re-harvest (running), publish full-rotation props, load test, user's review of the family videos; then update the private repo (user's word).
- Arm terms (simple library-matching style, pose and wall penalties) coded + tested (agent running).
- Stage-1 / stage-2 config for the fresh run: harvested vs Pico weights, iterations per stage, early checkpoint exports for robot tests.
- 8-GPU memory check with wall_slots 373 + per-world prop slots (envs per GPU).
- New eval baseline: release re-scored on the solid eval courses (eval physics changed 2026-11-30).
- Deploy-node compatibility of the fresh model's inputs (e.g. arm-command inputs) before training starts.
- next3 re-scored checkpoints (23,250 / 23,500) to confirm the reward changes; decide on gamepad-style routes.
- Node restart: new address in scoring / sync / watch scripts; 8-GPU smoke test with the new code and data.
- homes: 12 zero-thickness walls to fix at import (clamped to 5 mm for now).
