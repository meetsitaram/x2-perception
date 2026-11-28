# ACP switches: every environment variable that changes training, data or tools

User, 2026-11-28: "make sure to list all these kind of switches in some common config file so we don't forget to clean them up
later". **Rule:** whoever adds a switch adds a row here in the same change, with what it does, its default, what the current run
sets, why it exists and when to clean it up. The trainer's settings are in `code/ops/run_s3v6.sh` (`ENVV`). The data tools
take theirs on the command line.

Status: **keep** (part of the method), **experiment** (decide by a measurement, then make it default or delete it),
**temporary** (remove once its purpose is done), **tool** (a path or option of an offline tool, no effect on training).

## Training (acp/env.py, acp/train.py, acp/arms.py, acp/data.py, gear_sonic/supermimic/terrain.py)

| Switch | Default | s3_v6 sets | What it does | Since | Status / clean-up |
|---|---|---|---|---|---|
| `X2_EXCLUDE_PAIRS` | "" | `hip` | collision pairs excluded from self-contact (pelvis-hip roll) | 2026-11 | keep |
| `ACP_PLANT` | none | `mc_20261024` | actuator / plant model of the X2 | 2026-10-24 | keep |
| `ACP_HF_FIX` | 0 | 1 | height-field contact fixes A + B (field collides only with conaffinity, priority) | 2026-11 | make default, then delete the switch |
| `ACP_PAPER_DR` | 0 | 1 | the paper's domain randomisation | 2026-11 | keep; make default |
| `ACP_DR2` | 0 | 1 | second DR layer (pushes, balance-input noise) | 2026-11-27 | experiment: keep if finish/* of the reference sets holds |
| `ACP_GOAL_RESET_Q` | 0.2 | 0.05 | joint noise at the reset of goal environments (rad) | 2026-11-27 | experiment: 0.05 is now standard, make it the default |
| `ACP_TURN_LOOK` | 0 | 1 | turning at a station: torso lead, inner foot first, alternate feet, no drift (user's design) | 2026-11-28 | experiment: judge in the morning (renders, apparatus turn falls) |
| `ACP_TURN_LEAD_RAD` | 0.5 | - | largest waist-yaw lead (rad) | 2026-11-28 | with TURN_LOOK |
| `ACP_TURN_LEAD_W` / `_INNER_W` / `_ALT_W` / `_DRIFT_W` | 5 / 50 / 25 / 10 | - | weights of the four turn terms | 2026-11-28 | with TURN_LOOK |
| `ACP_REF_CONTACT_SETS` | "" (off) | off | for clips whose name contains a listed set, use the clip's own footholds instead of the planner's | 2026-11-28 | **temporary, off**: the test showed no gain on the Pico stones; delete if unused by 2026-12-01 |
| `ACP_REF_CONTACT_P` | 0.7 | - | probability for the above | 2026-11-28 | with REF_CONTACT_SETS |
| `ACP_GOAL_FAM_W` | "" (all 1) | fork s3_v6f: `ext_stepping_stones:8` | integer share of goal robots per family (pattern of turns) | 2026-11-28 | **experiment (focus fork only)**; never set in the regular run without a measurement |
| `ACP_GOAL_TURN_REPEAT` | 1 | fork: 4 | routes with a turn in place drawn n times as often within family and level | 2026-11-28 | experiment (focus fork only) |
| `ACP_SET_W_MULT` | "" | fork: `pico1128:3,turn_place:3` | multiplies the weight of reference sets whose file name contains the key | 2026-11-28 | experiment (focus fork only) |
| `ACP_SIDEHIT` | 0 | off | side-hit penalty in goal environments | 2026-11-27 | experiment, off by the user's run brief (no side-hit terms) |
| `ACP_CLEAN_HINDSIGHT` | 0 | off | planner buffer admits only episodes without a side hit | 2026-11-27 | experiment, off |
| `ACP_ARM_CMD` | 0 | off | arm command tracking in goal environments | 2026-11 | experiment, off by the run brief |
| `ACP_NO_ARMFIX` | unset | - | skip the armfix of the clip sets | 2026-11 | tool / debug |
| `ACP_DECODE_K` | 1 | - | planner decode option | 2026-11 | keep at default |
| `PLANNER_INIT` | unset | - | planner weights to start from | 2026-11 | tool |
| `ACP_SMOKE_PREFILL` | unset | - | smoke-test helper | 2026-11 | tool |
| `NJMAX` / `NCONMAX` | 450 / 64 | 450 / 64 | constraint and contact buffers per world (supervise.sh) | 2026-11 | keep; raise NJMAX at a restart (nefc overflow warnings) |

## Data import (tools/import_extended_v5.py; re-run the import after changing one)

| Switch | Default | What it does | Since | Status / clean-up |
|---|---|---|---|---|
| `ACP_TRACK_DIR`, `EXT5_DIR`, `EXT5_TRAIN_DIR` | node paths | where the track, extended_v5 and the training-only variants live | 2026-11 | tool |
| `SOLID_BOXES` | 1 | every box of a tile is a per-world solid box (docs/TROUBLESHOOTING_SIM.md 1) | 2026-11-28 | keep; delete the switch and the old raster path once settled |
| `STONES_AS_BOXES` | 1 | stepping stones as boxes (older, now covered by SOLID_BOXES) | 2026-11-28 | temporary: delete (SOLID_BOXES covers it) |
| `TURN_SHARE` | 0.3 | share of v2 ext routes that get a turn-in-place copy | 2026-11-26 | keep |
| `BEAM_TURN_SHARE` | 1.0 | share of 4x4-family routes that get a turn station next to a raised edge | 2026-11-28 | keep |
| `ROUTE_MAX_M`, `ROUTE_SPLIT_FAMILIES` | 5.0, slopes / gauntlet / loose debris / street front / corridor | long routes cut into pieces | 2026-11-28 | keep |
| `PICO1128` | 1 | add the Pico 2026-11-28 reference sets (14 sets, weight 0.30) | 2026-11-28 | keep |

## Offline data tools (no effect on training until their output is imported)

| Switch | Tool | What it does |
|---|---|---|
| `STONEFIT_ALL`, `STONEFIT_TERRAIN`, `STONEFIT_MIN_S`, `STONEFIT_MIN_STANCES`, `STONEFIT_MIN_STONES`, `STONEFIT_DECK_TOL` | data_build/gen_stonefit.py | take every clip; stones at stance heights; the minimums for short crossings; deck tolerance for a foot pivoting on a deck |
| `TAG`, `SF_DIR`, `TURNS_PKL`, `H_FIX`, `STONES_ONLY` | data_build/build_pico1128_sets.py | set names, inputs, pit depth, stones only |
| `X2_FOOT_SPACING` | x2-pico-capture x2_ik.py | `human`: feet as close as the person's; default `wide` |
| `PA_ROBOT_DIR` | eval / renders / data tools | the X2 model folder |
| `RENDER_DEPTH_STYLE`, `REPLAY_FAMILIES`, `REPLAY_PER`, `REPLAY_LABEL` | eval/overlays.py, models/acp/replay_fault_walks.py | render options |
