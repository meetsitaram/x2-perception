# Turn-rate cap and arm symmetry for the next M_gait restart (2026-12-04)

Built behind flags that default off; nothing is live. M_gait (`runs/M_gait_1gpu` on acp, started 2026-12-04 01:35 UTC from the
31,000 baseline) was not touched. Work folder on the shared filesystem: `B/dev/turn_arm` (`B=/mnt/filesystem-g4/tracks/acp`).

## Why
From `docs/findings/RENDER_REVIEW_C_APP_20261203.md`:
- Turns: after the turn gate (15 deg / 8 s deadline, `acp/turn_gate.py`) station turns went from 0.40 rad/s mean (31,000) to
  1.1-1.4 rad/s (C_app 35,500), peaks 2.7-3.4 rad/s, 5.5 touchdowns per second. The gate rewards being faced soon and nothing limits
  how fast; the paid gamepad band is 0.4-0.8 rad/s.
- Right arm: since C 34,000 the right shoulder-pitch range is 2.3-4.4 x the left and the right hand is held 12 cm higher and
  15-25 cm forward on stairs. `ACP_ARM_SWING` pays only on level ground, `ACP_ARM_POSE` only charges pitch behind the Pico range.

## The two terms (`acp/turn_arm.py`; costs only, never inputs)
| flag | term (weight per second) | formula |
|---|---|---|
| `ACP_TURN_RATE_CAP=1` | `turn_rate_cap` (-6.0) | wf = low-pass (0.3 s) of the pelvis yaw rate; cost = min(relu(abs(wf) - 0.8) / 0.4, 3)^2; charged on goal envs at a station waypoint within 0.5 m of it |
| `ACP_ARM_SYM=1` | `arm_sym` (-3.0) | running mean m and sd s of each shoulder pitch (EMA 1.2 s); 0.5 x (zr^2 + zo^2), zr = min(relu(abs(sR - sL) / (sR + sL + 0.06) - 0.20) / 0.25, 2), zo = min(relu(abs(mR - mL) - 0.25) / 0.20, 2); every goal-env step, all terrain |
| `ACP_ARM_SYM=1` | `arm_fwd` (-3.0) | mean over the two arms of min(relu(-q_sp - 0.60) / 0.30, 2)^2 (negative shoulder pitch = forward / up); every goal-env step |

- The low-pass keeps the within-step pelvis swing out of the turn cost (31,000 has 2.3 rad/s raw peaks in turns at a 0.39 mean).
- Turn gate allowance: the uncharged rate is 0.8 rad/s; 180 deg takes 3.9 s, (180 - 15) deg to enter the gate 3.6 s, plus the 1 s
  hold = 4.6 s, inside the 8 s deadline (unit test `turn gate allowance`). Gamepad turn phases keep their own band (not charged here
  unless they are at a station waypoint).
- Dead-bands come from 31,000: range asymmetry 0.20 is a 1.5 x range ratio (31,000: 1.1-1.3 x); mean offset 0.25 rad (31,000 moving
  p90 0.13-0.21); forward limit -0.60 rad (31,000 reaches -0.47 at most on stairs; C_app -1.2 to -1.8).
- Log row per iteration (`turn_arm/*`): turn_yaw_rate_mean, turn_over_cap_share, turn_cost_per_s_turn, *_per_s_goal,
  sp_sd_ratio_R_over_L, sp_mean_R_minus_L.

## Numbers on the recorded replays (unit test `acp/turn_arm_test.py`, ours_v2 fixed 2005 / vary 2006, cost before the weight)
| checkpoint | turn cost inside turns | arm_sym whole run | arm_sym stairs | arm_fwd stairs |
|---|---|---|---|---|
| 31,000 | 0.003 / 0.015 | 0.096 / 0.065 | 0.002 / 0.001 | 0.000 |
| C_app 35,500 | 1.85 / 1.41 | 0.39 / 0.44 | 1.18 / 1.26 | 0.47 / 0.50 |
| C_app 36,000 | 1.24 / 1.99 | 0.78 / 0.73 | 1.85 / 1.38 | 0.97 / 0.87 |

At the proposed weights (6 / 3 / 3), per second: 31,000 loses 0.02-0.09 inside turns and 0.2-0.3 over the whole run; C_app 35,500
loses 8-11 inside turns, 3.5-3.8 (symmetry) + 1.4-1.5 (forward) on stairs, and 2.0-2.5 over the whole run.

## Share of the goal reward in the training env (`ta_smoke.py`, 400 steps x 64 envs, mix flat_turns 2 : stairs_up : corridor : single beams : ext_stairs, weights 6 / 3 / 3)
| checkpoint | positive goal reward / s | turn_rate_cap / s | arm_sym / s | arm_fwd / s | total share | yaw rate at stations | over the cap | cost / s inside turns | shoulder sd R / L |
|---|---|---|---|---|---|---|---|---|---|
| 31,000 | 54.6 | 0.16 (0.30 %) | 0.017 (0.03 %) | 0 | 0.33 % | 0.31 rad/s | 12 % of turn steps | 0.9 | 1.16 |
| C_app 35,500 | 55.2 | 1.79 (3.2 %) | 0.79 (1.4 %) | 0.036 (0.07 %) | 4.7 % | 1.25 rad/s | 57 % | 19.8 (36 % of the goal reward there) | 1.96 |

Proposed weights: turn cap 6, arm symmetry 3, forward excess 3 (as built). 31,000-like behaviour stays under 1 % (0.33 %);
C_app-like behaviour loses 4.7 % overall and about a third of the reward while spinning at a station. The forward term is small
in this mix (0.07 %) because few steps are on stairs; on the recorded stairs it is 1.4-1.5 / s. If the arm does not even out
after 500 iterations, double the two arm weights (still under 1 % at 31,000: 0.06 %).

## Reward-hacking check (rule of 2026-11-14)
| per second | turn_rate_cap | arm_sym | arm_fwd | move2goal |
|---|---|---|---|---|
| (a) standing or stepping in place at an obstacle foot, walking command | 0 (no yaw; not at a station) | 0 with level arms; the same cost as (b) for the same arm pose | same | 0 |
| (b) attempting / climbing | 0 | 0 to -12 (clamp); C_app-like on stairs -3.6 | 0 to -12; C_app-like -1.5 | up to +40 |

The three terms have no positive part and do not depend on progress, contacts or position (the turn cost only within 0.5 m of a
station, and only above 0.8 rad/s), so standing can never earn more from them than climbing; turning at or below 0.8 rad/s is free,
so there is no reason to stay out of a station disc. The unit test checks (a) = 0.

## Tests (`B/dev/turn_arm/run_tests_ta.sh` -> `tests_ta.txt`, `tlog/`, `TESTS_GREEN`)
All green, 2026-12-04 01:44-02:10 UTC, tree a2936e3f3a32e607, flags block 9976fac34a0b185d:
- `turn_arm_test` (recorded replays + synthetic cases + gate allowance + flags-off): ALL PASS.
- gait-style tests (`gait_style_test`, `pq_gstyle_rank_test`) and the 10 C suites: all pass.
- Flags-off hash (M_gait's flags, 60 steps from 31,000): new tree 4d4f1b87726a = current tree 4d4f1b87726a, identical. Flags on:
  3d4aef101b9c (differs, runs).
- Family smoke, flags on, 400 steps: no failures; all three terms non-zero at the C_app checkpoint; nothing charged outside goal envs.
- Realism gate dry run with the flags on: settings ok.

## Mirrored-clip coverage of the tracker's reference sets (data cfg `ft_s3_df_v5zb_nh_ns.json`; names only, data not changed)
Script `B/dev/turn_arm/mirror_cov.py`. Overall 2,061 clips; 797 carry a mirror tag.
| group | set (clips, sampling weight) | mirror |
|---|---|---|
| stairs | x2_chains_far_hs (96, 0.038) | none; the heaviest stair set |
| stairs | tp_stairs_x10_sh2_hs (88, 0.0077), tp_stairs_turn_v1_1_hs (12, 0.0026) | none |
| stairs | tp_stairs_all_v1_1_hs (44, 0.0077) | all 44 mirrored in a separate set at 2/3 of the weight (0.0051) |
| stairs | gst_v1_hs (113, 0.018) | 38 of 75 base clips have their mirror |
| stairs | gs2dn_v2_hs (57, 0.013), gs2lo_v1_hs (82, 0.013) | 30 and 39 clips are mirrored copies, but no clip has its own partner |
| ramps | tp_ramp_sh2_hs (264, 0.0089) | none here; 15 mirrored base clips in tp_ramp_base_x30_mir_hs (0.0038) |
| 4x4 crossings | tp_t4x4u_y20_hs (56, 0.020) | all 56 mirrored in a separate set at half the weight (0.010) |
| crossings | x2_loco_blocks_train_hold (351, 0.051) | 172 of 179 base clips |
| crossings / turns | pico1128 and pico1128c turns_4x4, turns_2x2, cross_flat, turns_flat | every clip has its mirror, equal weight |
| 2x2 | pico_2026-10-29_2x2_train_v1_1 (9, 0.0051) | all 9 mirrored at half the weight |
| flat | x2_loco_flat_train_hold (351, 0.028) | 172 of 179 base clips |

Stairs: of about 0.105 total sampling weight, about 0.022 (21 %) is a clip paired with its own mirror at equal weight; the largest
set (chains, 36 % of the stair weight) has no mirror at all. 4x4 crossings are mirrored, but two sets weigh the mirror at half.
This is a plausible source of a one-sided arm on stairs (the style library has the same gap: 57 of 156 base clips mirrored).
Not done (by instruction): no data change. Proposed for a later round: mirror chains_far and tp_stairs_x10 and give every mirror
set the weight of its original.

## Restart launcher (prepared, not run)
`B/dev/turn_arm/restart_M_gait_ta.sh`: resumes `runs/M_gait_1gpu` from its own `latest.pt` in the same run folder (pair names,
export watcher and eval watchers carry on), code = `dev/turn_arm/code`, flags = `flags_M_gait.env` + `flags_turn_arm.env`; the old
code folder is moved to `code_pre_ta_<it>`. It refuses while the trainer is alive (it does not stop it), without `TESTS_GREEN` for
the current tree and flags, or if the run's code is not the tree the patch was tested against. `DRY=1` runs the checks only.

## What went wrong while building
- The first synthetic arm case expected arm_sym > 1.5 and measured 1.39; the threshold was mine, not a defect (set to 1.0).
- The first dead-bands (range 0.15, offset 0.15) charged 31,000 0.2-0.28 while standing in holds (its arms rest 0.1-0.45 rad apart
  there); widened to 0.20 / 0.25 so 31,000 stays under 0.1.
- The fixed apparatus course (ours_v3) was not finished when the M_gait scorers were started, so they use ours_v2 (labelled).
