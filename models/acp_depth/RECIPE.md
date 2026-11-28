# Depth student recipe: training process and eval criteria

The single-run recipe (as `models/<model>/RECIPE.md` for the policies). History, every experiment and why: `docs/TODO_depth_to_heightmap.md`;
the common eval: `docs/EVAL.md`; policy training and compute: `docs/TRAINING.md`.

How a depth -> height-map student for ACP is trained and judged, for any camera mount (chest, pelvis). The chest student
`fine_v3` is the reference; a student for a new mount is iterated until it matches it (user, 2026-11-26: "We keep iterating
until we get same quality as previous acp with chest cam").

## Rules (user)

- **From ACP's perfect terrain maps, no warm start from another camera's student** (2026-11-26: "warm start from the chest
  student - I don't think that is a good idea. The student should be directly from the acp perfect terrain map"). A new mount's
  student starts from random weights; later rounds continue only its own lineage.
- **Held out:** the apparatus and the eval ladder's courses are never in training data.
- **Training terrain:** the extended map the ACP policy trained on (below), not a subset of our own courses.
- One GPU job at a time on a machine; memory capped (`ulimit -v` for collection and eval, `systemd-run -p MemoryMax=28G` for training).

## Training terrain: terrain-park `extended_v4k`

`~/Projects/terrain-park/terrains/extended_v4k` (README there): 330 tiles of 8 x 8 m, 9 types, levels 0-9, 2,382 checked routes.
It is the user's extended map: extended_v1 plus the inset stairs (stair foot 2.5-3.0 m inside the tile; side, oblique,
descending approaches) and 1,116 extra prop routes, with walls, rails and furniture in `homes`, `street_front` and `tight_spots`.

| Type | Routes in the map | Routes per collection (chest recipe) |
| --- | --- | --- |
| stairs | 741 | 35 |
| wedges | 484 | 35 |
| single_beams | 268 | 35 + 35 extra |
| beam_fields | 268 | 35 + 35 extra |
| blocks | 240 | 35 |
| log_corridors | 124 | 35 + 25 extra |
| street_front | 120 | 35 |
| homes | 101 | 35 |
| tight_spots | 36 | 35 |

Each collection draws its routes at random with its own `--seed`, 2 seeds per route (start pose / noise), so successive rounds
cover different routes. The chest recipe used levels 0-7. Pelvis rounds from 4 on: levels 0-9 and stairs +70 extra
(stairs are where the pelvis student falls most; coordinator's recommendation, 2026-11-26).

## A round

1. **Teacher data** (`collect.py`, `ACPD_MODE=record`): ACP walks the routes on the simulator's perfect scans; the camera's
   depth frames (ray-cast at the mount pose, `eval/adapters/acp_depth.py`, `ACPD_CAM_MOUNT=chest|pelvis`, mount offsets
   randomised by `ACPD_CAM_SPREAD` deg pitch, roll), proprioception and the true scans are recorded.
2. **DAgger data** (`ACPD_MODE=dagger ACPD_DEPTH_NOISE=1 ACPD_STUDENT=<latest student.pt>`): ACP walks on the student's scans
   with D435-like depth noise in the loop, so it reaches the states the student's errors lead to; the true scans are the labels.
3. **Train** (`train_fine.py`) on all the data of the lineage so far: round 1 from random weights, later rounds from the
   previous round's `best_state.pt`. 150-300 epochs; the best epoch by validation error is kept.
4. **Score** (below). Repeat from 2 with the new student until the bar is met.

Depth images come from MuJoCo's GPU depth buffer (`ACPD_RENDER=gpu`, `MUJOCO_GL=egl`; collect.py default, set in the eval scripts) since
2026-11-26: same pose, field of view and geom groups as the CPU ray cast (median difference 2.5 mm, p99 1.7 cm, hits identical), about
3x faster per trial under load (the ray cast was 86 % of a trial). Scores before that date used the ray cast.

Collection: about 15 min per 407 courses x 2 seeds on 20 workers; training 20-60 min (RTX 5090).

## Eval criteria

- **Course:** our apparatus (`eval/harness.py --apparatus ours`, adapter `acp_depth:ACPDepth`, `ACPD_MODE=student`), seeds
  2000-2049 (50 trials) for comparing rounds.
- **Two conditions:** clean simulated depth (`ACPD_DEPTH_NOISE=0`) and D435-like noise (`ACPD_DEPTH_NOISE=1`).
- **Success** as in `docs/EVAL.md`: every station a strict 1 s stand (feet carry the weight, corrective steps allowed), the
  end stand held, no fall, no leaving the course, no going round a 4x4; within 0.4 m of the final station counts as
  "stopped short" in the headline number.
- **Clean success:** a success with no foot, shin or knee hit on a 4x4, wedge or stair.
- **Bumps (user, 2026-11-26: "Better criteria to evaluate is how many bumps do we end up against 4x4s and wedges. Should be
  lesser as we have a better view of the floor"):** side hits per trial on 4x4s and wedges (foot, shin / knee; `side_hits` in
  results.json, defined in `docs/EVAL.md` "Side hits"), beside stairs and the stumble penalty, compared with ACP on perfect
  maps on the same seeds. Reported with every score.
- **Per failure:** the reason and the apparatus section (stairs, ramps, 4x4s, landing).
- **4x4 height:** the student's height on the beam cells (true 8.9 cm), planner and tracker scans.
- **Training metric (not the result):** validation error in cm of the fine map, terrain cells, raised-obstacle bias, planner
  and tracker scans (`<run>.train.log`).

## The bar

| | clean depth | D435 noise | 4x4 planner / tracker |
| --- | --- | --- | --- |
| ACP with perfect scans (ceiling) | 46/50 | | 8.9 / 8.9 cm |
| **chest `fine_v3` (the bar)** | **41/50** | **46/50** | 7.7 / 9.2 cm |

A student that meets the bar on the 50 seeds is confirmed on 200 seeds (`docs/EVAL.md`: 200 trials before a number is
tracked) beside `fine_v3` on the same 200, then rendered (`render_showcase.sh`) for the user's review.

## Bumps so far (seeds 2000-2049, side hits per trial)

| Run | 4x4 | wedge | stair | shin / knee | stumble penalty |
| --- | --- | --- | --- | --- | --- |
| ACP, perfect maps | 6.8 | 6.5 | 8.4 | 2.7 | 18.0 |
| chest fine_v3 clean / noisy | 6.7 / 7.1 | 7.1 / 6.5 | 9.1 / 9.4 | 2.8 / 2.3 | 19.4 / 18.5 |
| pelvis fine_s3 clean / noisy | 7.0 / 6.5 | 7.0 / 6.9 | 7.1 / 8.7 | 2.9 / 2.6 | 18.3 / 18.4 |

Head-level jolts (a hit that changes the head's horizontal speed by more than 0.65 m/s within 0.3 s, the 90th percentile of
hit-free walking on perfect maps; `docs/EVAL.md`), per course, and the share of hit-free walking windows above that line:

| Run | 4x4 | wedge | stair | total | hit-free walking above |
| --- | --- | --- | --- | --- | --- |
| ACP, perfect maps | 3.6 | 2.8 | 2.4 | 8.7 | 9 % |
| chest fine_v3 clean / noisy | 3.1 / 3.1 | 2.5 / 2.3 | 3.7 / 3.5 | 9.4 / 8.9 | 12 / 17 % |
| pelvis fine_s3 clean / noisy | 3.3 / 2.9 | 3.0 / 2.7 | 4.2 / 3.6 | 10.5 / 9.1 | 14 / 21 % |

No trial of any run, perfect maps included, is free of 4x4 / wedge hits: the count is set by ACP's own gait (or the counter),
not by the map. Open: check the hit events against renders (`docs/EVAL.md`: counter not yet verified with a walking policy).

## 200-seed confirmation (2026-11-26, seeds 3000-3199, GPU depth render; run_confirm200.sh)

| Run | clean depth | D435 noise | jolts / course 4x4 / wedge / stair (noisy) |
| --- | --- | --- | --- |
| ACP, perfect maps | 166 / 200 (77-88 %) | | 2.7 / 1.7 / 2.2 |
| chest fine_v3 | 175 (82-91 %) | 174 (82-91 %) | 2.2 / 1.6 / 2.8 |
| **pelvis fine_s3** | **182 (86-94 %)** | **181 (86-94 %)** | 2.4 / 1.8 / 2.9 |
| pelvis fine_s4 | 174 | 166 | 2.6 / 1.7 / 2.5 |

Paired on the same seeds (only A / only B succeeds): fine_s3 vs fine_v3 noisy 21 / 14, clean 19 / 12 (not significant at 200:
a sign test needs about 2:1 on 35 discordant seeds); fine_s4 vs fine_v3 noisy 18 / 26. The pelvis student fine_s3 meets the bar.
fine_s4 (round 4, levels 0-9 + stairs 70) lost on stairs (14 noisy failures there vs 6): round 5 continues from fine_s3.
The students score above perfect maps on these seeds (perfect maps fail on the ramps 11, 4x4s 10): ACP's own failures, not the map.

## Results so far

| Student | Camera | Data | Init | clean | noisy |
| --- | --- | --- | --- | --- | --- |
| fine_v3 | chest | data_v3 + v3d + v4d (levels 0-7, extras) | fine_v2 | 41 | 46 |
| fine_p2 | pelvis | data_p1 + p1d (levels 0-6, no extras) | chest fine_v3 (rejected: warm start) | 39 | 42 |
| fine_s2 | pelvis | data_p1 + s1d (levels 0-6, no extras) | scratch | 39 | 38 |
| fine_s3 | pelvis | + data_t2 + s2d (levels 0-7, extras) | fine_s2 | **45** | 43 |
| fine_s4 | pelvis | + data_s3d (levels 0-9, extras + stairs 70) | fine_s3 | 42 | **45** |

Chains: `run_fine3.sh` (chest), `run_pelvis.sh` (warm start, kept for comparison), `run_pelvis_scratch.sh`,
`run_pelvis_scratch_more.sh` (round 3), `run_pelvis_r4.sh` (round 4) (pelvis, from scratch). Logs: `runs/run_*.log`. Findings: `docs/FINDINGS.md` X18.
