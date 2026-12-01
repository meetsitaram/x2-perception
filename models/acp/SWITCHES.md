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
| `ACP_GOAL_FAM_W` | "" (all 1) | unset since 32,750 (was `ext_stepping_stones:8` in the fork, 31,500-32,750) | integer share of goal robots per family (pattern of turns) | 2026-11-28 | **experiment (focus fork only)**; never set in the regular run without a measurement |
| `ACP_GOAL_TURN_REPEAT` | 1 | fork: 4 | routes with a turn in place drawn n times as often within family and level | 2026-11-28 | experiment (focus fork only) |
| `ACP_SET_W_MULT` | "" | fork: `pico1128:3,turn_place:3` | multiplies the weight of reference sets whose file name contains the key | 2026-11-28 | experiment (focus fork only) |
| `ACP_GOAL_T_FAMS` / `ACP_GOAL_T_V` | "" / 0.3 | `all` (both launchers) | episode time from route length for the listed families (`all` = every goal route) (length / V + 2 s + 1 s per station, min 15 s) | 2026-11-28 | keep (a fix: 15 s timed out good stone crossings); make it apply to every route over 5 m later |
| `ACP_REC_MAXT` | 500 (10 s, Table S5) | `auto` (both launchers) | steps of an episode the planner's recorder keeps; `auto` = the longest goal episode of the data, so no successful walk is cut | 2026-11-28 | keep with ACP_GOAL_T_FAMS |
| `ACP_ROUTE_ADAPT` / `_CAP` / `_GIVEUP` | 0 (off) / 3 / 20 | local run s3_v6a only: 0.7 / 3 / 20 | share of goal resets whose route is drawn by failure rate within its family and level pool (the rest uniform, so 30 % uniform at 0.7); a route's weight is capped at CAP x the pool mean; after GIVEUP failures in a row the route's rate is reset so it returns to the uniform crowd. Whole routes, no bins. Levels are untouched (the pick happens after the level is chosen) | 2026-11-28 | **experiment** (desktop RTX 5090, `ops/run_local_adapt.sh`); not on the node until it beats the fork |
| `ACP_PROFILE` | 0 (off) | local run: 25 | times every K-th iteration by section (`acp/prof.py`), logged as `prof/*` in metrics.jsonl | 2026-11-28 | tool; safe to leave on (no measurable cost at 25) |
| `ACP_TOOLS_DIR` | node path | local run | where the `simcheck` helper lives (desktop runs) | 2026-11-28 | tool |
| `FBF_LEVEL`, `FBF_ROUTES` | unset | - | tools/fault_by_family.py: all robots at one level; per-route outcomes of one family | 2026-11-28 | tool |
| `ACP_SIDEHIT` | 0 | off | side-hit penalty in goal environments | 2026-11-27 | experiment, off by the user's run brief (no side-hit terms) |
| `ACP_CLEAN_HINDSIGHT` | 0 | off | planner buffer admits only episodes without a side hit | 2026-11-27 | experiment, off |
| `ACP_ZONE` | 0 | 1 in s3_v6z | approach-side buffer zones (acp/zones.py): Gaussian field on the approach side of rising faces from terrain truth, rising swing only, goal-env reward term `zone`; strike / graze / trip events (term `strike`), crossing grades clean / low quality / failed; `zone` and `zone/*` metrics; never an input (user, 2026-11-29) | 2026-11-29 | experiment |
| `ACP_ZONE_STAGES` | `0:0:0:0,0.01:0.005:-4:1,0.02:0.01:-4:2,0.03:0.015:-4:3,0.04:0.02:-4:4,0.06:0.03:-4:4,0.08:0.04:-4:4` | default | stages `SX:SZ:W:S` (field widths in m, field weight, strike cost S in reward units per strike of severity 1; a trip costs S, a graze S/2; user 2026-11-29 "the strike and trip has to be penalized"); stage 0 = no penalty; live changes via `<run>/zone_stages.txt` | 2026-11-29 | experiment |
| `ACP_ZONE_STAGE` | 0 | 0 | stage at the first start (later starts resume from `<run>/zone_state.json`) | 2026-11-29 | experiment |
| `ACP_ZONE_AUTO` | 1 | 1 | stage controller on: advance when the guards hold, hold on a failed reading, step back after two | 2026-11-29 | experiment |
| `ACP_ZONE_STAGE_IT`, `ACP_ZONE_WIN` | 400, 150 | default (smoke: 80, 60) | minimum iterations per stage; iterations per guard reading | 2026-11-29 | experiment |
| `ACP_ZONE_TOL_SUCC`, `_TOL_STAIR`, `_TOL_LVL`, `_TOL_STILL` | 0.02, 0.03, 0.3, 0.01 | default | guard tolerances per stage (x1.5 against the stage-0 baseline): goal success, stairs-family success, stairs level, still share | 2026-11-29 | experiment |
| `ACP_STRIKE_PERT` | 0 | 1 in s3_v6z4 from the stage-2 boundary (ops/pert_gate.sh) | strike perturbation (acp/zones.py, env.py): on a qualifying strike (zones strike event, >= 1.2 cm below the top, foot into the face > 0.15 m/s, vz > -0.1 m/s, one per swing, 0.35 s refractory) the foot is held by xfrc_applied = -c v (z <= 0) capped at fmax for T s, every physics substep; user 2026-11-30 "this one works"; calibration eval/strike_phys.py | 2026-11-30 | experiment |
| `ACP_STRIKE_PERT_P` | 0.4 | default | share of qualifying strikes that fire (per strike c U(400,800) N s/m, fmax U(200,400) N, T U(0.05,0.45) s) | 2026-11-30 | experiment |
| `ACP_STRIKE_PERT_FAMS` | the 4x4 families, logs, corridor, blocks, ext_blocks | default | goal families whose faces perturb (beams / logs / boxes / blocks; not stair risers) | 2026-11-30 | experiment |
| `ACP_STRIKE_PERT_RISER` | 0 | off | also stair risers (families with "stair"), T at most 0.15 s; OFF (the eval hold on risers collapsed stair climbing) | 2026-11-30 | experiment, off |
| `ACP_APPROACH` | 0 | off | approach terms (acp/approach_terms.py, computed in acp/zones.py, goal reward in env.py): stance_near_face, face_contact_any_phase, planned_near_face, liftoff_distance, clearance, pace_near_obstacle; multipliers for stance gap / face-before-lift logged as approach/*; needs ACP_ZONE=1 (user 2026-11-30); sheet models/acp/approach_terms_sheet.md | 2026-11-30 | experiment, off |
| `ACP_APPROACH_W` | {} | - | JSON overrides of the base weights (W_BASE) | 2026-11-30 | experiment |
| `ACP_MAP_DELAY` | 0 | off | both height maps (planner, tracker) delivered 60-120 ms late per environment (acp/latency.py); OFF until the coordinator says otherwise | 2026-11-29 | experiment, off |
| `ACP_MAP_DELAY_STEPS` | `3-6` | - | delay range in 20 ms control steps | 2026-11-29 | experiment, off |
| `ACP_ARM_CMD` | 0 | off | arm command tracking in goal environments | 2026-11 | experiment, off by the run brief |
| `ACP_NO_ARMFIX` | unset | - | skip the armfix of the clip sets | 2026-11 | tool / debug |
| `ACP_DECODE_K` | 1 | - | planner decode option | 2026-11 | keep at default |
| `PLANNER_INIT` | unset | - | planner weights to start from | 2026-11 | tool |
| `ACP_SMOKE_PREFILL` | unset | - | smoke-test helper | 2026-11 | tool |
| `NJMAX` / `NCONMAX` | 450 / 64 | 450 / 64 | constraint and contact buffers per world (supervise.sh) | 2026-11 | keep; raise NJMAX at a restart (nefc overflow warnings) |
| `ACP_FOOT_RING` | 0 | (fresh run: 1) | ring of collision spheres per foot replaces the terrain foot box (config/sim_realism.yaml contact.foot_ring; gate-enforced) | 2026-11-30 | keep (user "Add them") |
| `ACP_BOX_SOLREF` | 0.01 with ACP_HF_FIX | (fresh run: 0.01) | solid boxes get the floor's contact stiffness | 2026-11-30 | keep (user "apply same as the floor") |
| `ACP_PAD_SIDEBACK` | 0 | (fresh run: 1) | side / back step phases in the pad routes (needs ACP_PAD_ROUTES); deploy node.py `--pad-sideback` maps the stick the same way | 2026-11-30 | experiment (judge on deploy-sim pad tests) |
| `ACP_POOL_Q` / `ACP_POOL_BATCH` / `ACP_POOL_ARCHIVE` | 0 | (fresh run: 1 / 1 / 1) | planner pool: per-route quality ranking, route batches rotated every 250 iterations, persistent per-route archive (docs/PLANNER_POOL_DESIGN.md; stage 3 only) | 2026-12-01 | experiment (user-approved for the Nebius run) |
| data cfg key `include_family` | absent | (fresh run stage 1-3 cfgs) | one harvested pickle split into equal-share sets by manifest family (acp/data.py load_sets) | 2026-11-30 | keep |

## Data import (tools/import_extended_v5.py; re-run the import after changing one)

| Switch | Default | What it does | Since | Status / clean-up |
|---|---|---|---|---|
| `ACP_TRACK_DIR`, `EXT5_DIR`, `EXT5_TRAIN_DIR` | node paths | where the track, extended_v5 and the training-only variants live | 2026-11 | tool |
| `SOLID_BOXES` | 1 | every box of a tile is a per-world solid box (docs/TROUBLESHOOTING_SIM.md 1) | 2026-11-28 | keep; delete the switch and the old raster path once settled |
| `STONES_AS_BOXES` | 1 | stepping stones as boxes (older, now covered by SOLID_BOXES) | 2026-11-28 | temporary: delete (SOLID_BOXES covers it) |
| `TURN_SHARE` | 0.3 | share of v2 ext routes that get a turn-in-place copy | 2026-11-26 | keep |
| `BEAM_TURN_SHARE` | 1.0 | share of 4x4-family routes that get a turn station next to a raised edge | 2026-11-28 | keep |
| `ROUTE_MAX_M`, `ROUTE_SPLIT_FAMILIES` | 5.0, slopes / gauntlet / loose debris / street front / corridor | long routes cut into pieces | 2026-11-28 | keep |
| `ROUTE_MAX_TIME_S` | 0 (off) | if set: routes whose episode time (length / 0.3 m/s + 2 s + 1 s per station) is longer are left out of training | 2026-11-28 | keep (matches ACP_REC_MAXT) |
| `SS_TURN_MIN_LEVEL` | 99 | stepping-stone turn-in-place routes below this level are left out (99 = none at any level) | 2026-11-28 | keep |
| `PICO1128` | 1 | add the Pico 2026-11-28 reference sets (14 sets, weight 0.30) | 2026-11-28 | keep |

## Offline data tools

The Pico recording, retarget, clip cutting and prop fitting tools are no longer in this repo: they live in terrain-park
(`capture/README.md`, `tools/pico/README.md`), with their own switches (`STONEFIT_*`, `TAG`, `SF_DIR`, `TURNS_PKL`, `H_FIX`,
`STONES_ONLY`, `X2_FOOT_SPACING`, `SKIP_TAKES`). Left here:

| Switch | Tool | What it does |
|---|---|---|
| `PA_ROBOT_DIR` | eval / renders | the X2 model folder |
| `RENDER_DEPTH_STYLE`, `REPLAY_FAMILIES`, `REPLAY_PER`, `REPLAY_LABEL` | eval/overlays.py, models/acp/replay_fault_walks.py | render options |
