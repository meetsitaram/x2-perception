# slab19: clean foot contacts on the user's 19 cm step (2026-12-05)

Goal (user, 2026-12-05): clean contact points on the 19 cm concrete-block step, for a real-robot test. "Right now style of walking is
of least important.. remove the anchor, let the model lose"; "learning just by a motion success is terrible.. we need quality metrics on
top of it"; "the arc learning is purely on the tracker side ... freeze the planner"; "we dont care what arc it does, but the toe has to
be at a height above the step even before arriving at the step"; "make it 15 cm above the edge of the slab". Evidence and targets:
`docs/findings/SLAB_19CM_INVESTIGATION_20261205.md` (sections 1-5), `docs/FINDINGS.md` X6-X11.

Two arms, both from pair 32,500 (`runs/gaitall_1gpu/ckpt_032500.pt`, the best near-start arc):
- **A `slab19_1gpu`** on acp2 (12,000 envs): a toe / heel rule miss ends the episode as a failure.
- **B `slab19B_1gpu`** on the desktop RTX 5090 (6,000 envs): the same, but a miss is a cost only (does ending the episode teach it
  to stall at the step?).
Start from 39,000 instead (one line): `START_CKPT=$B/runs/M_main_1gpu/ckpt_039000.pt START=39000` for `launch_slab19.sh`.

## Files
| file | what |
|---|---|
| `flags_slab19_block.env` | the block appended to `../M_main_1gpu/flags_M_main_v3.env` (later lines win); every switch below |
| `launch_slab19.sh` | acp2: `ARM=smoke` (20 its) or `ARM=run` (to END 35,000, export watcher); refuses without TESTS_OK / SMOKE_OK / code-tree hash / free GPU |
| `chain_slab19.sh` | acp2 waiter: free GPU -> smoke -> `smoke_check_slab19.py` -> run; status `dev/slab19/chain.status` |
| `smoke_check_slab19.py` | the gate: >= 15 rows, finite core and `slab/*` metrics, slab share > 90 %, iter_s <= 13 s, planner hash unchanged, realism gate passed, per-swing miss share at stage 0 under 90 % for the toe and for the heel. The gate-miss episode share is logged only (r2, coordinator 2026-12-06): a 20-iteration smoke is ~10 s of sim time, so only fast-failing episodes finish in it and the share reads ~0.99 whatever the swings do (smoke c: 0.99 with 38 % toe / 0.5 % heel swing misses, no episode reached the goal). |
| `code/` | the run code = acp2 `dev/q_stairs/code` (Q_stairs: SIG_PLANNED_C, fh/* logs) + the changes below (code tree hash `CODE_TREE` on the node) |
| `code/tools/build_slab19.py` | the slab tiles (CPU): `goal_tiles_v5zb_app_rs_v3c_slab19.json` (+640 tiles) and the data cfg `ft_s3_df_v5zb_app_rs_v3c_slab19.json` |
| `code/acp/slab19.py` | tracker swing rules, foothold sources, logs (`slab/*`) |
| `code/acp/foothold_clean.py` | foothold cleanup between planner and tracker, pure torch (map heights only), self-test `python -m acp.foothold_clean` |
| `code/acp/slab19_test.py` | CPU tests (flags off = unchanged, cleanup self-test, metrics finite, tile margins) -> `dev/slab19/TESTS_OK` |
| `reward_table.py` | the reward-hacking table (below) |
| `desktop_B/` | arm B: `install_B.sh` (systemd --user unit `slab19B`, MemoryMax 40G), `run_B.sh`, `export_pair_desktop.sh` |
| `scorer/` | desktop scorer (systemd --user unit `slab19-scorer`): block course per checkpoint, arcs; outputs `eval/out/slab19/` (A), `eval/out/slab19B/` (B) |

## Code changes (each behind a flag; all flags off = the Q_stairs code's behaviour)
- `acp/zones.py`: one hook after the crossing grades hands this step's geometry (strike / graze events, toe / heel rays, crossings,
  touchdowns) to `acp/slab19.py` when `ACP_SLAB=1`.
- `acp/env.py`: `ACP_SLAB` terms in the goal reward (`G`), `SlabQ` per-episode state, a gate miss as termination (`ACP_SLAB_GATE_FAIL`),
  foothold sources after the planner's decode (`ACP_SLAB_FH_MIX`, `ACP_SLAB_JITTER`), `ACP_PC_W` (track_planned_contact weight,
  default 1.5), `ACP_SLAB_CLEAN_HS` (extended clean-hindsight rule, off), foot-ring count 22 with the toe cap.
- `acp/train.py`: `slab/*` metrics per iteration; with `--freeze-planner` and `ACP_SLAB_PLOSS=1` the frozen planner's loss on one batch
  (no update).
- `gear_sonic/supermimic/assets.py`: `ACP_TOE_CAP=1` adds a blunt box toe cap per foot (front flush with the padded ring at x 0.168,
  4 cm deep, +-6 cm wide, bottom 4 mm above the sole, 5.6 cm tall; props / tile walls only), counted as a toe ring contact.

**Parity (flags off = old run), 2026-12-06 07:50 UTC, desktop CPU (MuJoCo Warp on the CPU, 32 envs, seed 0, from ckpt_032500, main-run
flags without the anchor, v3c cfg, realism gate stubbed for speed):** Q_stairs code vs this code, 2 iterations each: all 1,706 numeric
metric values per row identical (18 NaN on both sides), and the tracker + planner weights after iteration 32,502 hash-identical
(ba4a1a2465d6840b on both).

## Switches ON in the run (with weights)
| switch | value | what it changes |
|---|---|---|
| `ACP_FT_ANCHOR_W` / `_CKPT` | 0 / empty | no anchor (KL pull to 23,000 gone). Paper limits kept: stage-3 target KL 0.01, entropy 0.002, adaptive LR 1e-5..1e-2; std cap off. No other limit found that blocks learning (M_main's LR sat at 5-6e-5 only because the anchor KL kept the update KL above target; runs without the anchor kept 1e-4 and the std grew 0.22 -> 0.29-0.34, FINDINGS X10). |
| `ACP_TOE_CAP` | 1 | blunt toe cap (above) |
| `ACP_STRIKE_PERT` / `_RELEASE` / `_RISER` | 1 / 1 / 1 | strike hold on every riser class (stairs families by name, `ACP_STRIKE_PERT_FAMS` + slab19, slab19_stairs, apparatus); released when the foot slides up or the leg pushes up. Realism override `training_enabled=true,training_release=true` (config/sim_realism.yaml says off for the old ring run). |
| `ACP_GOAL_FAM_W` | every family 0, slab19 3, slab19_stairs 1 | every goal episode is a slab route (75 % platform, 25 % 3-step block stairs); reference envs unchanged (goal share 0.5) |
| `ACP_SLAB` | 1 | the slab terms / logs on |
| `ACP_SLAB_W_GATE` | 60 | toe gate (up) + heel gate (down) deficit, reward per second at a 10 cm deficit per foot |
| `ACP_SLAB_GATE_D` / `_H` | 0.10 / 0.10 | toe: within 0.10 m in front of a face (rise >= 0.08 m) and not over its top, toe bottom >= top + 0.10 m. A foot that lifts inside the zone may rise in place until it moves 1 cm closer |
| `ACP_SLAB_GATE_DOWN` (+ `_DN_D` / `_DN_H`) | 1 (0.10 / 0.10) | heel: after lift-off from a top, from 3 cm before the edge line to 0.10 m past it, heel (collision rear) >= top + 0.10 m |
| `ACP_SLAB_GATE_FAIL` | 1 (A), 0 (B) | a miss (deficit > `ACP_SLAB_GATE_TOL` 5 mm) ends the episode like a fall (no bootstrap, counted in goal_fall) |
| `ACP_OVERLIFT_M` | 0.15 | the ceiling: overlift (W 3, true-sole peak over the reference surface) charges a swing peak above top + 0.15 m. Its reference on a step-up approach is the next tread seen 0.25 m ahead (the slab top) and on the way down the tread being left (the look-back), so the gate and the ceiling use the same top. Band = top + 0.10 .. top + 0.15. |
| `ACP_SLAB_FH_MIX` | clean 0.8, script 0.2, raw 0 | foothold source per slab episode: frozen planner through the cleanup (user-approved 2026-12-05: the planner aims the step-up foothold astride the edge), scripted footholds (tile info: lift-off distances 0.05-0.45 m, step-ups heel >= 3 cm past the edge, step-downs toe 0.03-0.15 m before the edge, landing 0.16-0.45 m past it) |
| `ACP_SLAB_JITTER` | 0.05,0.03 | per-episode foothold offset (along, across) on raw-planner episodes only (none at this mix) |
| `--freeze-planner ckpt_start.pt` + `ACP_SLAB_FREEZE` + `ACP_SLAB_PLOSS` | 1 / 1 | planner weights fixed (hash checked by the smoke); `ACP_SLAB_FREEZE` lets train.py's fixed-eta-schedule assert accept a frozen planner (eta is already 1 here); its loss logged |
| `ACP_FH_LOG` | 1 | touchdown foothold miss per family (`fh/*`) |

Kept from the main run (not new): approach terms incl. stall / in-place 50 / s and face_contact_any_phase 88 / s, overlift W 3, stair
landing, gait style, arm terms, turn caps; `ACP_SIG_PLANNED_C=1.0` and weight 1.5 (unchanged).

## OFF / later variants (exist, weight 0 or unset)
- `ACP_SIG_PLANNED_C=0.25` (sharper foothold reward) and `ACP_PC_W=6` (proposed: at sigma 0.25 the 5 vs 20 cm miss difference is
  6 x (0.96 - 0.53) = 2.6 / s, 6.5 % of move2goal; standing at the targets pays at most 6 / s, far below walking's 40 / s). User,
  2026-12-05: "keep that sigma change as another variable to experiment on".
- `ACP_SLAB_W_FACE` (face / lip event cost), `ACP_SLAB_W_SUP` (landing support < 75 % / < 50 %), `ACP_SLAB_W_TDV` (touchdown speed over
  0.5 up / 0.8 down), `ACP_SLAB_W_RESTEP` (re-step / step-back / trip), `ACP_SLAB_W_GIANT` (feet > 0.55 m apart at a touchdown): all 0,
  all logged.
- `ACP_SLAB_CLEAN_HS` (planner labels from clean walks only): off, the planner is frozen; clean / bumped successes are logged
  (`slab/clean_success/*`).
- Raw-planner share (`raw` in `ACP_SLAB_FH_MIX`) and jitter: 0 now.

## Logs (`metrics.jsonl`, per family and `/all`)
`slab/gate_deficit_mean_cm`, `_p90_cm`, `_share`, `slab/gate_fail_share` (+ by lift-off bucket `_lift05_15` etc.),
`slab/gate_fail_episode_share`, `slab/down_gate_*` (heel), `slab/toe_over_top_at_10cm|05cm|face_p10/_p50_cm`,
`slab/peak_up_toe_p50/p90_cm`, `slab/peak_down_sole_*`, `_over_ceiling_share`, `slab/face_hits_per_crossing` (true size; `face_pad_*`
training size), `slab/toe_margin_p10/p50_cm`, `slab/land_support_mean`, `land_sup_lt75/lt50`, `slab/td_up_speed_mean`, `td_up_over_0.5`,
`td_dn_*_0.8`, `slab/restep_per_crossing`, `slab/giants_per100_touchdowns`, `slab/success`, `slab/clean_success`,
`slab/source_share_*`; `fh/td_miss_*`; `ppo/action_std`, `ppo/lr`, `ppo/kl`, `planner/loss_affordance`.

## Reward-hacking table (`python reward_table.py`, CPU)
| behaviour (5 s at the slab) | goal reward per s | <= clean crossing? |
|---|---|---|
| stand still at the slab foot | -28.7 | yes |
| step in place at the slab foot | -28.7 | yes |
| walk up, stall at the face | -21.6 | yes |
| refuse: turn / back away | -29.0 | yes |
| A: attempt, gate miss at 0.5 s (episode ends) | -0.1 | yes |
| B: crossing with a 10 cm gate deficit 0.2 s x 2 feet + 1 face hit | +30.8 | yes |
| clean crossing (step up, 1 s station, step down) | +37.4 | yes |
Refusing (-28.7 / s, the stall / in-place terms) pays less than failing in arm A (about 0, then the episode ends).

## Launch (acp2, done by the chain)
`tmux new -d -s slab19_chain "HOME=$NODE_HOME bash /mnt/filesystem-g4/tracks/acp/dev/slab19/chain_slab19.sh"`; arm B:
`bash desktop_B/install_B.sh`; scorer: `bash scorer/install.sh`.

## Launch record (2026-12-06)
- Object audit: no machine here has the extended_v5 sources, so `derive_objaudit.py` writes the slab file's stage-3 audit from the v3c
  file's cached real audit (source tiles checked byte-identical; slab families "n/a (not extended_v5)" as for blocks / stairs_up). Full
  realism gate then passed: objects stage3 dropped 0, slab19 / slab19_stairs 0 height-field tiles, riser_reach 0 of 13,494 past 3 cm.
- A: smoke 09:19-09:38 UTC OK (iter_s 10.0 s, planner hash 5046e5f27e68b021 unchanged, 184 slab/* keys finite, slab share 100 %);
  run started 09:39 UTC, 32,500 -> 35,000 (~7 h). B: smoke OK (iter_s 5.4 s, planner frozen), run started 09:27 UTC -> 35,000 (~4 h).
- Smoke readings (32,500, 20 its): toe-rule fail 93 % of gate swings (deficit 20 cm mean), heel-rule fail 99 %, 99.98 % of A's goal
  episodes end on a gate miss; toe over the top 10 cm before the face p50 -3.8 cm, at the face +10 cm.

## Open risks
- The 32,500 baseline fails the toe rule on 97 % of step-ups and the heel rule on every step-down (scorer, planner + cleanup), so in arm
  A nearly every early episode ends at the first step-up; learning has to come from the deficit cost and the few passes. Arm B answers
  whether termination is the better teacher.
- The heel rule (top + 10 cm until 10 cm past the edge) is strict: the policy steps down with the heel at top height today.
- Strike perturbation and the toe cap are new to this lineage (32,500 trained without them).
- Logging defects seen in the smoke (logging only, no reward weight): `slab/peak_up_toe_*` counts floor approach steps that never crossed
  (p50 0.5 cm), and `slab/td_*_speed_mean` reads 2.3-2.8 m/s (the robot's 1.3-1.6): fix before trusting these two.
- Arm B has half the envs of A (memory), so A vs B is not a clean single-factor comparison.

## Arm C `slab19C_1gpu` (user 2026-12-06, "Yes, both"; on acp2 per the coordinator, ~05:00 PT)
Why: B learned the step-up arc, but (a) before stepping off the standing feet overhang the far edge (scorer, B 33,500: toe p50 +8 / p90
+16 cm, 93 % over the edge; "lips can be slippery and hazardous in real world"), and (b) the trained step-down lands far out (heel p50
26 cm past the edge at 33,000 against 12 at 32,500): desc_land, the term that taught landing close to the riser, acted on stairs only.
Recipe = arm B (miss = cost only, no anchor, frozen planner, cleanup 0.8 / script 0.2 / raw 0, blunt toe, strike on risers, sigma 1.0,
ceiling 0.15, the same slab tiles and starts 0.02-0.95 m) from **B's ckpt_034000** (sha256 ee307993..., it 34000; first chosen 34,500, replaced 14:30 UTC because B regressed after 34,000: FK toe at
the face from 0.4 m +16 cm at 34,000 -> about 0 at 34,500 -> -10 at 35,000, coordinator), 2,000 iterations (to 36,000), 12,000 envs on acp2, plus:

| switch | value | what |
|---|---|---|
| `ACP_DESC_FAMS` | defaults + slab19, slab19_stairs | desc_land (+8 x lambda per step-down landing, 1/e at a 9 cm heel gap), desc_support, desc_nosing now act on the slab. CPU probe: the slab face behind a floor landing is found as "the riser behind" (heel gap = true gap - 0.5 cm), the far edge as the nosing (at_nosing true at -1 / 0 / +1 cm), no nosing ahead on the floor (desc_support 0). No geometry change was needed. |
| `ACP_SLAB_TOPSUP` / `_W_TOPSUP` | 1 / 100 | top_support (slab19.py): per control step and stance foot on a raised top (ground >= 8 cm lower within 0.6 m), cost clip((0.75 - share) / 0.25, 0, 1) x 100 / s; share = 2-D share of a 23 x 6 sole grid (1 cm along the foot) whose ground is at the foot's standing level (pitch-invariant: a toe-off is not charged). Logs `slab/top_support_share_p10/_p50`, `_lt75_share`, `_lt50_share`, `_stance_steps`. |
| `ACP_SLAB_GATE_PLANNED` | 1 | B's bug fixed: the toe / heel gates count planned step-up / step-down swings only (as A r2) |

Weight (reward_table_C.py): one foot half on the lip for one 0.5 s stance costs 50, 1.5 x one second of stall-free walking (33.4,
the price of one more short step back). 15 s episodes: refusing -631 < stall at the face -539 < step up and stay on the top -355 <
B's lip fault crossing +211 (+189 with a heel-hanging step-up) < crossing with 2 extra steps back +394 < clean +485. desc_land farming
(down, up, down again) +376 < clean.

Files: `desktop_C/` (flags_slab19C.env, smoke_check_C.py, parity_C.sh, and run_C.sh / install_C.sh for the 5090, not used: the
coordinator moved C to acp2), `acp2_C/` (launch_slab19C.sh, chain_slab19C.sh, parity_C_node.sh; on the node in dev/slab19C/),
probe_slab19C.py, reward_table_C.py. Scorer: arm C pairs `eval/pair_slab19C_1gpu_<it>` pulled from acp2 -> `eval/out/slab19C/`; new rows
for every arm: "top support before step-down" (toe past the far edge in each foot's last stance on top, median of the 0.2 s before
lift-off: p50 / p90, share over the edge, share > 5 cm) and "lift-off inside the zone" (step-ups from 0.02 / 0.05 m, judged at the face
line). Check on B 33,500: top support +8 / +16 cm, 93 % over; lift-off inside the zone n 16, toe at the face p10 / p50 +2.2 / +9.2 cm.

Deferred to the first restart (coordinator, 2026-12-06, building them would have delayed the launch > 30 min): back-and-forth slab
routes with 180 deg in-place turns (floor and top), flat_turns ~10 %, and the scorer's back-and-forth course and flat turn check.

Gates (2026-12-06): CPU tests (acp.slab19_test with the tiles) OK on acp2; flags-off parity on acp2 CPU (B's frozen run code vs this code,
B's flags, 32 envs, seed 0, 2 its from 34,500): 1,746 numeric values identical, 50 NaN on both, tracker + planner + value weights hash
ea63df6cccd0efc2 on both (a first desktop attempt put MuJoCo Warp on the 5090 beside arm B; stopped, CUDA now hidden in both scripts);
CPU probe (probe_slab19C.py on two slab tiles and the 3-step blocks) 36 / 36 after the top-support grid went from 2.75 to 1 cm (the 9-row
grid read a true half overhang as share 0.56, cost 0.78; at 1 cm 0.52, cost 0.91: one grid row on the edge line counts as on the top,
tolerance one row); reward table OK; realism gate and the smoke in the chain (smoke_check_C.py: the slab19 smoke gates + top_support logged
and finite + desc_land > 0 on the slab tiles). Regression watch: desktop unit slab19C-regress (scorer/regress_watch_C.sh), baseline B
34,000 (eval/out/slab19C/score_34000.json = B's score).

## slab19D `slab19D_1gpu` (user 2026-12-06: "narrow down the universe of motions"; on acp2, replacing slab19C)
Robot test plan behind it (user): 4x4s and the slab at home, the garage stairs at a transit station, then the NIST apparatus challenge.
Start: **slab19C ckpt_034500** (sha256 75a244a9...). Why: on D's broad eval (eval/out/slab19D/primary_ref.md) it beats B 34,000 on the
block-stairs descent (38/40 against 14/40 with 24 falls) and does not have B's X13 faults (stick-centred motion 61 vs 100/100, no
run-up, top-of-slab toe p50 -2.6 against +7.7 cm). It loses on the toe rule (30 % against 1 %), which D trains directly. C 35,000 is
worse on every row (toe misses 92 %). End: START + 3,000 (37,500), 12,000 envs, pairs every 500.

### Mix (goal episodes; `ACP_GOAL_FAM_W`, every other family 0; the reference envs are unchanged at goal share 0.5)
| family | share | routes (variants, starts) | why |
|---|---|---|---|
| slab19 (19 cm slab, blocks lane) | 16 % | 480: up-and-down 259 (near 112 / walking 147), back-and-forth with 180 deg turns on the top and the floor 105, start pause 66, face pause 50 | the home test; back-and-forth + turns (user); X12 pauses |
| slab19_stairs (block stairs up) | 8 % | 254: up 195, up-turn-down 59; near 38 % | the user's block stairs |
| slab19_stairs_down | 8 % | 226: from rest on the landing, toe 0.02-0.60 m behind the top edge | step-down landing (user: "too far out") |
| ext_single_beams + ext_beam_fields (4x4) | 9 + 9 % | 278 + 243 (the main run's 4x4 families) | the home 4x4 test |
| ext_blocks | 4 % | 142 (the blocks tile the slab now sits beside) | user: "add ... to the existing tile we have for blocks" |
| ext_app_nist | 4 % | 149 official NIST routes, straight as the eval drives them | the challenge |
| nist_curved | 8 % | 87 of the 149 as smooth gamepad-like curves (centripetal Catmull-Rom through the stations, pass-through points every 0.5 m, 0.3 m wall clearance and walkable-ground check; the other 62 failed the check and stay straight only in ext_app_nist) | user: "why can't we have [curves] on the apparatus and stairs?" |
| nist_stairs | 12 % | 240: up (near / 0.35-0.8 m), down from the landing, up-turn-down; 36 of them curved | user: "routes just to go up and down those stairs" |
| garage_up / garage_down | 6 + 6 % | 56 copies (28 up, 28 that descend in the source) / 56 reversed; 10 / 13 curved (round the landing) | the transit-station test; descents (user) |
| turn180 | 5 % | 120 flat in-place turns: 180 deg 55, 90 / 135 deg 65 | user: in-place turns must not be forgotten |
| flat_walk | 5 % | 120 flat 2-5 m walks with a bend | plain flat walking |
Stick-driven (pad) episodes: 60 % of the goal episodes on every D family and level (`ACP_PAD_SHARE` 0.6, `ACP_PAD_LEVEL_MAX` 9; B / C
had them only on levels 0-4, so their slab episodes (level 9) never saw the deploy stick or the stand: the broad eval drove untrained
behaviour). All pad episodes use the user's stick style (`ACP_PAD_STYLE=1`, pad_routes.py): forward stick held, right-stick pulses
of 0.2-0.6 s at raw amplitude 0.45-0.8 through deploy PadGoal (expo 2.0, dead 0.12, bearing-max 1.0, goal length 1.0, heading hold
between pulses) whenever the bearing to the route look-ahead is off by > 0.3 rad; the reward target follows the command. Stops: 40 %
start with a 1-3 s zero-goal stop, 50 % stop once 1-3 s beside a face, and every 1.5-4 s walk segment ends in a 1-3 s stop with
p 0.45 (else walk on; side / back steps 0.1 each); a stop ends in an in-place turn with p 0.35, driven by big pulses (raw 0.8-1.0,
0.6-1.5 s each scaled with the angle, 0.2-0.5 s gaps) to the route direction (15 %: 90-180 deg away). Kinematic test (30 s, quarter-
circle route): ~11 pulses / episode, 3.7 s stopped, 1.4 s turning in place per 30 s; so ~2-4 stops per 10-15 s route. No speed changes:
PadGoal has no speed channel. Moving during any stop costs (`ACP_SLAB_W_ZMOVE`, also on slopes). Near starts from rest at the obstacle (toe <= 0.45 m, ascents) are ~12 % of the
goal episodes; descents start from rest on the top (another 13 %); the rest are walking approaches.
Foothold sources (every D obstacle family): planner + cleanup 0.6, raw planner 0.3 (as the robot), scripted 0.1 (slab tiles; the
families without scripted footholds fall back to the cleanup, `ACP_SLAB_FH_NOFH=clean`); no jitter; planner frozen; sigma 1.0; no anchor.

Tile placement: the slab and block-stairs tiles sit in the extended map's blocks lane, in the flat strip y 15.8-17.6 between the 4x4
beam-field lane (y <= 15) and the blocks (x 42-57, blocks tiles L0-L2), checked flat in the scan raster; tile_id = the blocks tile at
that x (its blocks are physical walls). Images: eval/out/slab19D/tiles/. The block stairs model has **3** steps (rises 19 cm, treads
0.25 / 0.28 / 0.25 m, 1.0 m landing: the user's measurement "step height 19, tread 25, 28, 25", block_step_test "solid"); the user calls
it the "two step slab". If a 2-step model is meant, it is a one-line change in build_slab19.stairs_tile (not done: new box sizes add
prop slots).

### Switches (all behind flags; with `ACP_SLAB_D` unset and the D flags absent the code is the slab19C code: flags-off parity)
| flag | value | what | file |
|---|---|---|---|
| `ACP_SLAB_D` | 1 | turns on the D terms below and their logs (`slab/d_*`, `land_top_*`, `desc_heel_gap_*`, `centre_offset_*`) | slab19.py |
| `ACP_SLAB_GATE_H_LOW` / `_LOWRISE` | 0.06 / 0.12 | toe rule height over faces lower than 12 cm (4x4s, 8.9 cm): top + 6 cm; slab / risers keep top + 10 cm | slab19.py |
| `ACP_SLAB_GATE_OVER` | 1 | with the planned-swing gate, step-OVER swings count too (planned landing past the face), so the 4x4 face gets the toe rule | slab19.py |
| `ACP_SLAB_W_GATE` | 60 (kept) | toe / heel rule deficit cost, miss = cost only (`ACP_SLAB_GATE_FAIL=0`); ceiling 15 cm kept | slab19.py |
| `ACP_SLAB_CENTRE` / `_W_CENTRE` / `_OMAX` / `_FAMS` | 1 / 150 / 0.08 / ext_single_beams, ext_beam_fields | centred foot on 4x4 tops: per second per stance foot on a raised top, cost = (offset of the supported sole's centre from the sole centre - 2 cm dead zone `ACP_SLAB_CENTRE_DEAD`) / 6 cm (full off the top; probe: a centred foot reads 1.8 cm on the 1 cm grid x 4 cm raster); replaces top_support there | slab19.py |
| `ACP_SLAB_TOPSUP` / `_W_TOPSUP` / `_FAMS` | 1 / **200** (C: 100) / slab19, slab19_stairs, slab19_stairs_down, nist_stairs, garage_up, garage_down | >= 75 % of the sole on the top / tread in stance, full cost at <= 50 % | slab19.py |
| `ACP_SLAB_W_LANDSUP` | 50 | the same rule as an event at every landing (5 steps after touchdown) on a raised top / tread, up and down | slab19.py |
| `ACP_DESC_SUPPORT_W` | **0** | desc_support (10 cm of rear foot) off: replaced by the 75 % rule (user 2026-12-06) | approach_terms.py |
| `ACP_DESC_LAND_W` | **16** (8) | desc_land weight doubled (shape unchanged: free to 3 cm, 1/e at 9 cm) | approach_terms.py |
| `ACP_SLAB_W_DFAR` / `_G0` / `_G1` | 40 / 0.10 / 0.30 | far step-down landing: per landing, heel gap to the riser behind 10 -> 30 cm = 0 -> 40 (desc_land is a Gaussian: at C's 22 cm it pays 4e-5 of its weight, no gradient) | slab19.py, zones.py stash |
| `ACP_DESC_FAMS` | + slab19_stairs_down, nist_stairs, garage_up, garage_down, ext_app_nist, ext_captured_stairs | desc_land / desc_nosing / desc_far on every step-down family | next_terms.py |
| `ACP_SLAB_W_ZMOVE` / `_W_ZLIFT` / `_ZG_GRACE` | 40 / s / 10 per lift-off / 25 steps | moving while the goal is zero (pad stop or inside a route station's disc), after 0.5 s: pelvis speed over 5 cm/s or drift over 5 cm from the stop point (full at +15); lift-offs; also on slopes (holding position) | slab19.py, env.py hook |
| `ACP_SLAB_W_AWAY` | 20 | a touchdown that moved the foot > 5 cm back along the goal direction (not in pad side / back / turn phases) | slab19.py |
| `ACP_SLAB_W_LEAN` / `_LEAN0_DEG` / `_LEAN1_DEG` | 30 / 5 / 15 | torso_link pitch backward beyond 5 deg, full at 15 (sign checked on trajectories: B 34,000 p50 -6.8 deg) | slab19.py |
| `ACP_SLAB_W_WALL` | 30 | wall PROXIMITY in the map the policy reads (coordinator: train only on what can be seen): feet and pelvis within 25 cm (+ one 4 cm cell) of a cell > 45 cm above the sole; contacts not charged | slab19.py |
| `ACP_SIDEHIT` | 1 | foot side hits and knee / shin contacts (existing term, weight 10) | env.py |
| `ACP_ARM_WALL_FORCE` | off | arm_wall stays flat 2 / s (coordinator: arm contacts are above the camera) | next_terms.py |
| `ACP_PAD_START_STOP` / `_NEAR_STOP` | 0.4 / 0.5 | stop phases at the start / next to a face (above) | pad_routes.py |
| `ACP_PAD_STYLE` / `ACP_PAD_SHARE` / `_SIDE_P` / `_BACK_P` | 1 / 0.6 / 0.1 / 0.1 | the user's stick style and frequent stops (above) | pad_routes.py |
| logs | - | `slabpad/*/pad` and `slabpad/*/startstop`: every slab/* metric for pad episodes and for pad episodes that began with a stop | slab19.py, train.py |
| `ACP_SLAB_FH_MIX` / `_FH_NOFH` / `_JITTER` / `_JITTER_FAMS` | clean 0.6, raw 0.3, script 0.1 / clean / empty / every D obstacle family | foothold sources | slab19.py |
Unchanged from C: no anchor, frozen planner, blunt toe, strike on risers (+ the new families), sigma 1.0 (`ACP_SIG_PLANNED_C`), overlift
ceiling 15 cm, stall / in-place, face_contact_any_phase, top_support grid 1 cm.

### Gates (2026-12-06)
Flags-off parity (desktop CPU, slab19C code from acp2 vs D code, C flags, 32 envs, 2 its): desktop_D/parity_D.sh -> see agentic/state/acp2.md.
CPU probe: probe_slab19D.py (4x4 centred foot, tread support, desc_far, gate heights, step_d synthetic cases, pad stops).
Reward table: reward_table_D.py (every gaming path below its clean reference; see the table in the ledger row).
Realism gate: derived object audit (derive_objaudit_D.py: source tiles and walls byte-identical; new tiles reuse audited tile_ids
blocks_L0-2_v0, app_nist, garage_stairs_real_size_*), seen-height audit by acp.realism_gate. Smoke: desktop_D/smoke_D.sh (5090) and the
node smoke in acp2_D/chain_slab19D.sh, both through desktop_D/smoke_check_D.py. NIST data: the option-c build (v2 == v3c for app_nist:
tile walls md5 b2608c92, tiles 6cea385d, hmap NIST area identical).
Files: code/tools/build_slab19D.py, flags_slab19D.env, desktop_D/ (flags_D.sh, parity_D.sh, smoke_D.sh, smoke_check_D.py),
acp2_D/ (launch_slab19D.sh, chain_slab19D.sh), probe_slab19D.py, reward_table_D.py, derive_objaudit_D.py; scorer: scorer_D/.

## slab19E `slab19E_1gpu` (2026-12-07; on acp2, 1 GPU, 12,000 envs; coordinator "launch E" on the user's "Yes, launch E" / "Yes, add to E")
User: "we have to penalize any steps that end up under the nose.. i think we have 75% foot coverage good reward, and i guess it learned to get
more reward by putting the whole foot, but there is no penalty for going under the nose"; "toe tucks under the next tread -- never do that".
Evidence: NIST r3 stairs up, D 35,250 lands with the toe up to 3.1-3.5 cm past the next nose (broad eval nist det: 13 % of stair landings past
the nose, 32 % past nose - 2 cm; renders_stairs_35250 nup: 3.5 cm); teacher 32,500 8-11 % (student plan T5). r3: treads 26.7 cm deep, 23.5 cm
nose to nose (3.2 cm of each tread under the next nose, ~16.5 cm headroom). 4x4 (FINDINGS "4x4 toe scrape cause"): the toe gate charges only
after the toe moves 1 cm closer than its lift-off point, so step-overs lifting with the toe at the face (median 2.6 cm) paid ~0.
Start: **slab19D_8gpu ckpt_035250** (eval/out/slab19D/BEST: best pair 35,250), copied to runs/slab19E_start/ with the 8-GPU run's
approach_state / zone_state. End 37,500, pairs every 250 (eval/pair_slab19E_1gpu_<it>). Recipe = slab19D exactly (flags_D, NIST r3 data,
frozen planner, no anchor) + the switches below.

### Answer to the user's hypothesis (probe_slab19E.py U; numbers in ~/acp_local/slab19E/probe_E.json)
Yes. The reward's height function reads the top surface, so under the next tread's nose it returns that tread's top (20 cm higher); top_support
counts a sole point as support when the ground is >= standing level - 2.5 cm, so cells under the overhang count as support. On a NIST tread the D
share stays 1.0 with the toe 3 cm under the nose, and drops when the heel overhangs the tread's own front: moving the foot forward only gains.

### Switches (all behind flags; ACP_SLAB_E unset = the slab19D code, flags-off hash identical)
| flag | value | what | file |
|---|---|---|---|
| `ACP_SLAB_E` | 1 | turns on the E terms and logs (`slab/nose_*`, `slab/toe_past_nose_*`, `slab/toe_minus_nose_*`, `slab/faceline_*`); needs ACP_SLAB_D | slab19.py |
| `ACP_SLAB_OPEN_FAMS` | nist_stairs, nist_curved, ext_app_nist | open-riser families (the NIST flight; on ext_app_nist / nist_curved the rule also sees closed 8-30 cm faces: a toe within 2 cm of such a face is charged too, probe R counts it) | slab19.py |
| support cut | on for OPEN_FAMS | top_support (stance term and landing event): a sole point whose ground is 8-30 cm above the sole ("overhead"), or has overhead ground within 2 cm ahead along the foot, is not support. Usable NIST tread = 26.7 - 3.2 - 2 = 21.5 cm of the 22 cm sole box | slab19.py `top_support(cut=)` |
| `ACP_SLAB_W_NOSE` (+ `_NOSE_BACK` / `_FULL` / `_RISE` / `_HMAX`) | 60 per landing (0.02 / 0.03 / 0.08 / 0.30) | once per landing (5 steps after the touchdown) on OPEN_FAMS: toe tip (TOE_X 0.148 of the training foot box; eval toe 0.1505) minus the first overhead point along the foot's 3 toe lines; cost 0 at -2 cm, 1 at +3 cm | slab19.py `nose_past`, `nose_cost`, `_d_step` |
| `ACP_SLAB_W_FACELINE` / `ACP_SLAB_FL_H` | 200 per swing / 0.06 | 4x4 fix: once per sw_up / sw_ov swing, when the toe front reaches the face line of a LOW face (rise < 12 cm) or passes over it between two steps: cost max(0, top + 6 cm - toe) / 0.10, whatever the lift-off distance. The slab (>= 12 cm) unchanged. W 200 instead of the suggested ~100: at 100 the D 35,250 p50 scrape (47.8) paid less than stepping back and clearing (53.4); at 200 it sits 42.2 below | slab19.py (gate block) |
| `ACP_LEVEL_PIN` / `_P` | ext_single_beams:4, ext_beam_fields:6 / 0.3 | 30 % of the beam families' goal resets draw their route at the pinned level (8-9 cm beams, probe B); those episodes leave the curriculum alone | env.py |
| `ACP_FC_OPEN` / `_BACK` / `_MARGIN` | 1 / 0.06 / 0.01 | footholds: the padded cleanup footprint (32 cm) fits no NIST r3 tread (seen ~24 cm between noses), so D's cleanup FAILED on every tread and passed the raw planner target (probe F). Fallback when nothing fits: footprint from 6 cm behind the target to the padded front + 1 cm flat at the level and nothing higher -> toe tip 3 cm behind the seen nose (r3 raster test fc_r3_test.py: every tread 1-3, y 474.40 / .55 / .70, toe in +3 / 0 / -1 cm -> -3.0 cm; -4 cm unmoved). Scripted footholds exist only on the slab tiles (closed risers) | foothold_clean.py |

### Files
probe_slab19E.py (U unit test, F cleanup, R routes, B beam sizes), reward_table_E.py (D rows + NIST + 4x4 rows), fl_replay_E.py (face-line
event on arcs swings), flags_slab19E.env, desktop_E/smoke_check_E.py (D gate + E terms live, face-line events in the lift-off < 5 cm bucket
on both beam families), acp2_E/{launch_slab19E.sh, chain_slab19E.sh}, scorer_D/loop_E.sh (unit slab19E-scorer; compare_E_<it>.md),
analyze_D.py `nist_nose` (eval metric: per settled stance on the floor / treads 1-4 of the NIST flight, foot front minus the next nose),
report_D.py (the NIST nose line), arcs_D.py (NIST open-stair panel, cache VERSION 3).

### Gates (2026-12-07)
Unit test + probe: probe_slab19E.py -> PROBE_E_OK. Flags-off hash: `acp.pq3_alt_sim_smoke hash` 60 steps with the D flags on the E code =
the D hash 963e3fbb... (desktop) -> HASH_OK. Reward tables D (unchanged rows) and E. Face-line replay on D 35,250 / 32,500 arcs -> FLREPLAY_OK.
Realism gate: same cfg / goal file as slab19D (md5 checked by the chain), so the sha-keyed caches slab19D passed with are reused (listed in
dev/slab19E/chain.status). Node: acp.slab19_test, 20-iteration smoke -> smoke_check_E.py, then the run. Results: agentic/state/acp2.md.

### Status 2026-12-07 ~22:45 PT: HELD, not launched (coordinator: "stairs first, then unfreezing the planner, with the 4x4 later")
The stairs parts (ACP_SLAB_E support cut + ACP_SLAB_W_NOSE, ACP_FC_OPEN) go into "phase 2" on acp8; the 4x4 parts (ACP_SLAB_W_FACELINE,
ACP_LEVEL_PIN) are parked off in flags_slab19E.env (face-line not computed at weight 0). acp2 never ran E (dev/slab19E staged + HOLD file).
Check results: flags-off hash = D (963e3fbb, desktop); unit test: D share 1.0 with the toe 0 / +3 cm under the nose vs 0.78 at -5 cm (the
hypothesis holds), E share 0.87 / 0.74, nose cost 0 / 0 / 0.4 / 1.0 at -5 / -2 / 0 / +3 cm (the support cut alone costs only 0.04 at +3 cm: the
nose penalty does the work); clean placement (toe 3.5 cm behind) 0 / 960 charged; routes: nose cost > 0 off the flight on 1.2 % (nist_stairs),
2.8 % (nist_curved), 3.0 % (ext_app_nist) of centred-foot samples (closed 8-30 cm faces); reward table E OK; face-line replay OK; probe
B: single beams L4 = 11.7 cm (no single-beam level is 8-9 cm by this measure; fields L6 = 9.2): fix before the 4x4 run. The probe ran with a wrong
expectation for clean placements (share >= 0.95) and the cleanup without ACP_FC_OPEN: re-judged offline from probe_E.json, script corrected,
not re-run.

## slab19P2 `slab19P2_8gpu` = phase 2 (2026-12-07; acp8, 8 GPUs, 96,000 envs; user-approved, armed to start when slab19D_8gpu ends)
User 2026-12-06: after slab19D on 8 GPUs, "unfreeze and train planner first"; "keep the cleaner in the middle so tracker does better walks and
then those clean contact steps taken by the tracker go back to the planner"; "start at 100% cleaned and let those good steps be handed over to the
planner. the very next plan it will use these good steps"; metric "how close the planner proposed contact points are to the cleaned ones we send
downstream - this curve should slowly go down".
Recipe = slab19D_8gpu's (flags, NIST r3 cfg, sizes, train args) + slab19E's stairs parts (flags_slab19E.env) + flags_slab19P2.env. Code = slab19E
code (6dbaede4) + `acp/phase2.py` and hooks in slab19.py / planner.py (Recorder) / env.py / train.py (node CODE_TREE 95f6125e3e36f179, on E 6dbaede4 = with ACP_FC_OPEN). All behind
`ACP_P2=1`; unset = the E code (flags-off hash).
| change | flag | what |
|---|---|---|
| planner trained | no `--freeze-planner`, `ACP_SLAB_FREEZE=0` | Adam 1e-4, 10 updates of 4,096 per iteration (Table S5), hindsight replay as the main runs; the next plan uses the new weights |
| footholds | `ACP_SLAB_FH_MIX=clean:1.0` | cleanup on every family it covers (ACP_SLAB_JITTER_FAMS), no scripted, no raw |
| labels | `ACP_P2_LABEL=1` (`_NOSE_TOL` 0, `_HEEL_TOL` 0) | the planner's targets stay the executed footholds (Eq. 2); a foot landing that breaks a rule gets target weight 0 (**dropped**, not down-weighted; occupancy BCE unchanged). Graded 5 steps after touchdown (SlabQ._p2_grade, terrain truth): top support < 75 % on a raised top / tread (TOPSUP + open families; overhang cut on open risers; not on 4x4s, whose 8.9 cm top cannot hold 75 %), toe past the next nose (open risers), step-down heel rear not past the edge, face / lip contact of that foot in that swing. "Unsafe" landings and bad crossings keep the existing pq3 weight-0 rule (ACP_PQ3_FHW=1, W_BAD=0); min of the two. Recorder.flush maps each bad grade to the foot's contact onset (<= 8 steps back) = the target label_core uses |
| stairs (E) | flags_slab19E.env | overhang-free top support + toe-under-nose penalty (W_NOSE 60, -2 cm..+3 cm); foothold margin: `ACP_FC_OPEN=1` (E agent 2026-12-07: without it no padded footprint fits a ~24 cm NIST tread and the cleanup passed the raw target through; with it the toe ends 3 cm behind the nose, fc_r3_test.py) - doubly important here since cleaned footholds become planner labels. 4x4 face-line (`ACP_SLAB_W_FACELINE=0`) and level pin (`ACP_LEVEL_PIN=`) OFF |
| metric | `ACP_P2=1` | every iteration per family and group (slab, block_stairs, garage, nist_stairs, 4x4): `p2/<x>/dist_p50`, `dist_p90` (m, planner target vs cleaned target sent to the tracker, xy, every control step of the cleanup envs), `moved`, `failed`; label grades `graded`, `bad_share`, `bad_<ts|nose|heel|contact>_share`; recorder `p2/rec/{graded,bad,bad_matched}` |
| fade | `ACP_P2_FADE=0` (`_P90` 0.02, `_N` 200, `_STEP` 0.1) | off tonight: only `p2/<fam>/fade_ready_its` is logged. On: a family whose p90 stays < 2 cm for 200 iterations lowers its cleaned share by 0.1 (rest = raw planner); the share is rank-identical (computed from the reduced sums) |
Files: acp8_P2/ (flags_slab19P2.env, flagsP2.sh, gateP2.sh, smoke8P2.sh, launchP2.sh, armP2.sh, forwardP2.sh, desktop_smoke_P2.sh, smoke_check_P2.py,
probe_P2.py, test_p2_labels.py), scorer_D/loop_P2.sh + p2_metric.py. Node: dev/slab19P2 (status gateP2.status, chain.status, launch.log).
Gates: GATEP2_OK (node: code tree, r3 md5s, flags diff vs D8 = E / P2 keys only, realism gate, probe, synthetic label test, reward tables: D + E
stairs rows pass, **4x4 face-line rows fail at W 0 = the parked 4x4 fix, as in D**), desktop: flags-off hash = D's 963e3fbb (HASH_OK), smoke on the
5090 (planner sum changes, p2 metrics) + label test on a recorded episode (LABELS_OK); node smoke8P2 after D ends (8 ranks, planner sums equal on
ranks 0/3/7 and changing). Start: eval/out/slab19D/BEST once it covers every D8 pair incl. 37,500 (forwarded as START_PICK), else after 2.5 h the
best scored so far (logged as partial). End START + 3,000, pairs every 250 (pair_slab19P2_8gpu_<it>), scorer unit slab19P2-scorer.
**Heel over nose (user 2026-12-07, NIST r3 open stairs: run 24 cm < foot 24.4 cm)**, in flags_slab19P2.env: `ACP_SLAB_NOSE_BACK=0.0` (nose cost 0 with the
toe at / behind the next nose, full at +3 cm; also the top_support cut = overhead cells only), `ACP_FC_OPEN_MARGIN=-0.01` + `ACP_FC_OPEN_BACK=0.10`
(cleanup: toe 1.0-2.0 cm behind the next nose, real heel 1.4-2.4 cm over its own nose on the r3 seen map, 0 / 12 failed; E's 0.01 / 0.06 gave toe
3-4 cm behind and heel 3.4-4.4 cm over; BACK 0.12 finds nothing on the 4 cm raster). top_support share (22 cm training sole box, reward profile):
toe at the next nose 0.957, 1-2 cm behind 1.000 (>= 0.75); the box is 2.4 cm shorter than the real foot, so it does not see the real heel's 1-2 cm
overhang. Label rule nose: toe past the next nose (> 0). Reward table: "toe exactly at the nose" (+414) now pays more than the old "clean, toe 2-5 cm
behind" (+397): it is the intended placement under this rule, not a gaming row; toe under the nose (-169 every landing, +371 on one) stays below.
Checks: acp8_P2/heel_over_nose_P2.py (HEEL_OVER_NOSE_OK), probe_slab19E_P2.py (E probe with the nose / cleanup criteria taken from the flags).
**Coverage mix (coordinator 2026-12-07 overnight, without the user)**: slab19D 35,750 = 86/150 on the NIST r3 eval (stairs 86/86, 52 wedge failures,
12 flat falls; M_main 35,500 141/150) = forgetting from D's mix. `ACP_GOAL_FAM_W` in flags_slab19P2.env (relative, sum 104; mix_probe_P2.py):
stairs / slab 42 % (slab19 12, nist_stairs 10, slab19_stairs 6, slab19_stairs_down 6, garage_up 5, garage_down 5), apparatus 19 % (ext_app_nist 8,
ext_app_ours 6, nist_curved 6), 4x4 / blocks 14 % (beams 6 + 6, ext_blocks 3), wedges / ramps 10 % (ext_wedges, ext_wedge_field, ext_rs_wedges,
ext_rs_slopes, ext_slopes 2 each), turns / flat 14 % (turn180 8, flat_turns 2, flat_walk 5). No wedge reward change (user deferred). ext_app_ours,
wedges, ramps, turns are not cleanup families (raw planner targets, pq3 label weights only).

## slab19W `slab19W_1gpu` (2026-12-07; acp2, 1 GPU, 12,000 envs; coordinator brief "wedge experiment", user-approved start on acp2)
Why: slab19D_8gpu 36,000 = 100/150 on the full NIST r3 eval (32,500 134, M_main 35,500 141); 46 of 50 failures on the wedges.
Start: slab19D_8gpu ckpt_036000 (BEST pair; sha16 55ab8bbd, copied to runs/slab19W_start with the live run's approach / zone state), planner
FROZEN, END = START + 2,000, pairs every 250. Recipe = slab19E's (D flags, NIST r3 data, E stairs parts) with phase 2's heel-over-nose values
(NOSE_BACK 0, FC_OPEN_MARGIN -0.01, FC_OPEN_BACK 0.10), 4x4 face line / level pin OFF, + flags_slab19W.env (acp2_W/).

### What the data says (D 36,000, CPU; eval/out/slab19W; wedges_D/wedge_arcs.py, tools/fail_ctx2.py, fail_window.py, turn_rate.py)
- 49 failures: 36 while the route driver commands an IN-PLACE TURN on the wedges (B2 falls 13+, B1-side stalls 10 + falls 6, other wedge turns 6),
  11 walking falls on / after the wedges. M_main 35,500: 7 of 9 failures are B2 turn falls. Turn time on the wedges 31.7 s / trial (M 18.9 s),
  1,328 turn bouts (M 623: D's turns are re-commanded after drifting off the station, pelvis drift p50 0.15 vs 0.10 m).
- Face bumps (foot-solid contact, horizontal normal) in the 3 s before a failure 1.77 / s (back faces 1.50, side 0.21) vs 0.54 / s in successful
  turns (back 0.44, side 0.04): 3x, side faces 5x. Forward crossing clearance and landings are the same as M_main's (the 94 % policy): toe over a
  back face top p50 1.5 vs 1.4 cm, heel over a dropping back face 3.8 vs 2.7 cm, landings within 3 cm of a face edge 16 vs 25 %, foot tilted
  > 8 deg to its panel 37 vs 48 %, toe-only / heel-only stance 3 / 4 % vs 2 / 6 %.
- So: rules 1 + 2 (face clearance) are needed, but in the FOOT's direction of travel (the turn steps hit side / back faces the walk-direction
  rays never see); rule 7 (coverage: turns in place on wedges) is needed; rules 3 (step-down heel), 4 (one-panel landing), 5 (flat-on-slope),
  6 (wedge foothold cleanup) are NOT built: D = M_main on them (wedge families are raw-planner families, as in M_main).

### Switches (all behind flags; ACP_WEDGE unset = the E code, flags-off hash = D's)
| flag | value | what | file |
|---|---|---|---|
| `ACP_WEDGE` / `_W_FACE` | 1 / 100 per s | every control step, a foot in the air on a wedge tile: each of 24 sole-outline points looks 0-10 cm ahead along ITS OWN displacement since the last step (rotation counts); a face = a rise > 0.9 cm per 2.5 cm sample (> ~20 deg; the 15 deg panels are not faces), rise 1.8-30 cm; need = face top (<= 5 cm past it) + 10 cm (rise >= 12 cm) or + 6 cm (lower faces, the 2.4 cm lip); cost = max deficit / 0.10 per foot; a foot moving < 5 cm/s is not judged | acp/wedge19.py, hook in slab19.py |
| `ACP_WEDGE_FAMS` | ext_wedge_field, ext_rs_wedges, ext_wedges, wedge_turn | active everywhere on these, outside the NIST tile box | wedge19.py |
| `ACP_WEDGE_NIST_BOX` / `_WIN` | 41.0-53.0 x 473.9-476.6 / 45.60-48.14 x 473.97-476.50 | on any family, active inside the NIST wedge field window only (the NIST stairs keep D / E's rules) | wedge19.py |
| family `wedge_turn` | weight 14 of 112 | 1,230 copies of wedge routes (ext_wedge_field 238, ext_rs_wedges 498, ext_wedges 396, ext_app_nist 98 on its wedge field only; seen = physics ground and no box top at the turn point) with one in-place turn (90 / 135 / 180 / 270 deg, steps <= 90 deg) at a point on the wedges | tools/build_wedge_turn.py |
| mix | sum 112 | stairs / slab 36, 4x4 / blocks 13, apparatus 21 (ext_app_nist 10), wedges / ramps 30 = 27 % (wedge_turn 14, wedge_field 5, rs_wedges 4, wedges 3, slopes 2, rs_slopes 2), turns / flat 12 | acp2_W/flags_slab19W.env |
Logs: `raw/goal/wedge_face`, `slab/wedge_swing_steps|face_share|def_share|cost_per_step|hi_face_share|cost_per_face_step/<family>`.

### Checks (2026-12-07)
wedge19_test (synthetic 4 cm raster: panel 0, back face 0.69 at 2 cm / 0 at 12 cm, lip 0.78 at 1 cm / 0 at 11 cm, rotating toe at a side face
1.0, not moving 0, parallel 0, drop 0) -> WEDGE19_OK. Probe (wedges_D/probe_W.py, the rule on a 4 cm raster of the ray-cast eval geometry over
D 36,000's 150 eval trials, 29,163 swings): fires on 90 % of the swings that hit a face (mean cost 0.85) vs 25 % of the others (0.20) -> PROBE_W_OK.
Reward table (reward_table_W.py, W 100): crossing clean 397 > bumping (D now) 355 < extra-step 364 > stall -539 > in place -631; turn on wedges
clean 89 > bumping 61 < 2 extra steps 69 > refuse -101 > in place -144 -> W_TABLE_OK (D rows OK; E's 4x4 face-line rows fail at W 0 as in D / E / P2).
Flags-off hash and CPU sim smoke (acp.wedge19_simsmoke): see agentic/state/acp2.md. Data: NIST route check ROUTES_OK on the W goal file;
object audit derived (derive_objaudit_D.py: wedge_turn reuses audited tile_ids, no new solids); the realism gate computes the new goal
file's seen / solid audits at launch (no cache reused).
Files: acp2_W/ (flags_slab19W.env, launch_slab19W.sh, chain_slab19W.sh, smoke_check_W.py), reward_table_W.py, wedges_D/ (wedge_arcs.py,
probe_W.py, wedge_eps.py + offt_* routes with the in-place turns), scorer_D/loop_W.sh (unit slab19W-scorer).

## slab19WP `slab19WP_1gpu` (2026-12-07; acp2, 1 GPU; slab19W + pivot foot; coordinator brief "pivot foot" on the user's idea)
User: in a turn in place the turn-side foot stays in place (the other foot, which the waist camera sees better ahead of, makes the moves);
correction the same morning: "The foot that stays in place can still make small steps so it doesn't skate as it won't do good in real world".

### What the feet do now (wedges_D/pivot_probe.py on the NIST r3 eval, D 36,000 vs M_main 35,500; eval/out/slab19W/pivot/probe_summary.txt)
Turn bouts = route driver |yaw cmd| > 0.2 rad/s, |v| < 0.15 m/s. D: 920 wedge bouts (p50 2.6 s, 1.9 rad, pelvis drift 0.16 m), 240 flat.
- No pivot today: inner and outer feet behave alike. Wedges, per 180 deg: inner 8.5 lifts, landings p50 19 cm / p90 40 cm from its spot at
  the turn start (89 % > 6 cm, 78 % > 10 cm), max travel p50 29 cm; outer 8.1 lifts, 25 cm. Flat: inner 5.5 lifts, landings p50 15 cm.
- Skating: while loaded the feet rotate as much as their net turn (wedges: inner 1.16 x its net yaw turned while in contact, outer 0.97;
  flat 0.67 / 0.60), loaded slide p50 17 cm per bout (inner, wedges). M_main the same (1.19 / 1.23).
- These costs do not separate failed from successful trials (wedge bouts in failed trials p50 31 vs 33 in successful ones): the rule is
  a gait-quality / real-robot term, not a direct fix for the 36 wedge-turn failures (those are face bumps + drift: slab19W's terms).

### Rule (acp/pivot.py; hook in env.py's TURN_LOOK block; flags off = W)
| flag | value | what |
|---|---|---|
| `ACP_PIVOT` | 1 | needs ACP_TURN_LOOK=1 (uses its `turning`: station disc + heading error > 0.3 rad, or a pad turn phase) |
| inner side | | left turn (heading error > 0; pad: commanded yaw b > 0) -> left foot pivots; right turn -> right foot |
| `ACP_PIVOT_W` | 3 per landing | inner-foot landing: clamp((d - D0) / (D1 - D0), 0, 1), d = sole-centre distance from its spot at the turn start, D0 6 cm, D1 16 cm; lift-off free (small re-placing steps allowed) |
| `ACP_PIVOT_W_SKATE` | 6 per s per foot | both feet, loaded this and last step: edge speed = sole-centre speed + 0.08 m x yaw rate; clamp((edge - 3 cm/s) / 10 cm/s, 0, 1); rotating a loaded sole earns nothing and costs |
| `ACP_PIVOT_FAMS` | wedge families, wedge_turn, turn180, flat_turns | + any family with the inner foot in the NIST wedge window (ACP_WEDGE_WIN). Flat turns included (decided: one consistent habit; the coordinator's recommendation) |
| outer-foot bonus | not built | turn_alt / turn_prog already pay the stepping turn; the landing cost on the inner foot leaves the big steps to the outer one |
Logs raw/goal/pivot_land, pivot_skate, pivot_on (share of goal steps in a judged turn), pivot_lift_in, pivot_lift_out.
Weights from the probe: D's wedge turns would pay p50 33 / p90 113 per 180 deg, flat p50 18 / p90 32; reward_table_WP.py: clean pivot 87 >
D now p50 29 > D p90 -56 > refuse -101 > in place -144; skating pivot 71 and inner-walks-around 77 < clean -> WP_TABLE_OK.
Physical check: a 180 deg turn about a nearly fixed inner foot moves the pelvis ~0.1-0.2 m (half the stance width x 2); D drifts 0.16 m
p50 already and M_main 0.11; turn_drift and the 0.2 m station disc still price drift. Watch pelvis drift in the panel / NIST turns.

### Checks (2026-12-07)
pivot_test (side logic both ways incl. pad, costs, a 60-step sequence) PIVOT_OK; probe PROBE_P_OK; reward table WP_TABLE_OK; flags-off
rollout hash (desktop, ~/acp_local/slab19WP/hash) must equal 963e3fbb; CPU sim smoke pivot_simsmoke (desktop) PIVOT_SIMSMOKE_OK.
No separate GPU smoke: every launch rebuilds the route-seen maps (1,808 s), so a 20-iteration smoke would idle the GPU ~35 min more; the
smoke is the run's own first >= 22 iterations + the first latest.pt rewrite (planner check), smoke_check_WP.py = smoke_check_W.py's gates
+ pivot terms live; failure -> chain stops WP and launches slab19W unchanged from the same checkpoint (slab19Wb_1gpu) + ALERT_WP.
Data: none new (dev/slab19W/cfg; realism audits cached beside its goal file).
Files: acp2_WP/ (flags_slab19WP.env, launch_slab19WP.sh, chain_slab19WP.sh, smoke_check_WP.py), reward_table_WP.py, code/acp/pivot*.py,
wedges_D/pivot_probe.py. acp2: dev/slab19WP (chain tmux slab19WP_chain, chain.status). Pairs pair_slab19WP_1gpu_<it>, linked as
pair_slab19W_1gpu_<it> (> 36,250) for the desktop scorer loop_W.sh: its W rows above 36,250 are WP.

## slab19SA = stair alignment + stair nudge pulses (2026-12-07; built, NOT launched; CPU checks only)
User after the real garage stairs (S4 + slab19D_8gpu 36,000): straight climbs are clean, "minor turn corrections to keep it straight and not
bump into side rails" degrade quality, step-down is weaker; "we will need some reward to keep the orientation straight on stairs without
giving explicit turn correction commands". Code = phase 2's (slab19P2) + `acp/stair_align.py` + hooks in env.py / pad_routes.py, all behind
flags (stair_align/flags_slab19SA.env); unset = the P2 code. Files: stair_align/ (code/, flags_slab19SA.env, probe_SA.py, reward_table_SA.py,
plan_axis.py, slab19SA_vs_P2.patch). Desktop tree: ~/acp_local/slab19SA/code (results beside it).
| flag | value | what |
|---|---|---|
| `ACP_STAIR_ALIGN` | 1 | flights per goal tile found at env start on the cfg's scan raster (+ the tile's props: the block stairs are props) along the tile's route: >= 3 same-sign risers of 10-32 cm, nose lines traced across the tread (5 cm) and fitted, axis = perpendicular (up), centre line / hw from the tread's lateral extent. Training tiles: every slab19_stairs(_down), garage_up/down, nist_stairs tile has its flight(s); nist_curved: the 12 of 81 routes that climb the stairs (the rest never reach them). Axis = route direction, hw garage 0.47, NIST r3 0.37, block stairs 0.58 m |
| zone / gate | 1 m / 25 deg / 0.35 rad | pelvis within 1 m of the first / last nose, |lat| <= hw + 0.5; a walk (not in a station's arrival disc; pad phase WALK); route intent (waypoint / pad look-ahead, not the yaw) within 25 deg of the axis; pad pulse |b| >= 0.35 = a turn: off; smaller pulse: yaw part off while the stick is out |
| `_W_YAW` / `_DB_DEG` / `_FULL_DEG` | 12 / s, 4, 15 deg | cost clamp((|e| - 4) / 11) |
| `_W_LAT` / `_CLEAR` / `_LAT_FULL` | 12 / s, 0.30, 0.10 m | band = hw - 0.30 (NIST 0.07, garage 0.17, block 0.28 m), full 0.10 m beyond |
| `_HEAD` | 1 | turn_head (15 / s, facing the target) measures to the flight axis inside the gated zone: today it pays for holding whatever heading the pad's heading hold left (reward_table_SA: holding a 10 deg hold 770 > aligned 739 without SA) |
| `ACP_STAIR_PULSE` / `_P` / `_CORR` | 1 / 0.5 / 0.6 | half the pad episodes: in the gated zone a right-stick pulse every 1.5-4 s, 0.2-0.6 s, raw 0.37-0.55 (b 0.14-0.30 rad: above the dead zone, below the turn gate), 60 % corrective (toward axis / centre) else random side; heading hold re-anchors as on the pad |
Logs: raw/goal/stair_yaw, stair_lat, dbg_sa_zone, dbg_sa_eabs, dbg_sa_e4, dbg_sa_e15, dbg_sa_lat, dbg_sa_latx (divide by dbg_sa_zone).
Checks: acp.stair_align_test (garage / NIST / block flights, 13 synthetic pose rows, nudges) STAIR_ALIGN_TEST_OK; probe_SA.py on the broad
eval (D 36,000, P2 36,250); reward_table_SA.py SA_TABLE_OK; hashes ~/acp_local/slab19SA/hash/SUMMARY (D flags on SA code = 963e3fbb;
P2 flags on P2 code = on SA code; P2 + SA flags run). Merge onto slab19W / WP: pad_routes clean; env.py one trivial conflict (keep both the
`self.sa` and `self.pvq` init lines).
Update 2026-12-07 (user: "if the walk starts from a side close to the wall or rails, can it slowly steer away from them"): the yaw error is
measured to a desired heading = axis + up to 10 deg back toward the centre line (40 deg/m beyond 5 cm: 0.20 m off -> 6 deg), turn_head on the
flight uses it too, and the nudges correct toward it; `ACP_STAIR_ALIGN_SIDE_P=0.4` moves 40 % of the goal spawns of stair clips sideways to
0.5-0.8 hw (where the floor and rails allow: block stairs 254 / 254 tiles, NIST 223 / 240, garage 46 / 56); angled starts = the paper's reset yaw
+-0.4 rad, already on. Reward rows: 25 cm off and drifting back 759 > staying off straight 544 > hugging the rail 464 (garage).
Run: **slab19P2b_8gpu** (restart of phase 2 from its own checkpoint, END 39,000): stair_align/acp8_P2b/ (stageP2b.sh, launchP2b.sh,
switchP2b.sh, smoke_check_SA.py, export_watch_P2b_acp2.sh, forward_hash.sh); desktop scorer scorer_D/loop_P2b.sh + stair_align/sa_train.py.
State: agentic/state/acp8.md HOW TO RESUME (slab19P2b).
