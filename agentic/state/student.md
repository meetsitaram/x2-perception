# Depth student, stairs retrain on the desktop RTX 5090 (started 2026-12-07 UTC)

User 2026-12-06: "Let's train student on local". Plan: docs/findings/STUDENT_STAIRS_PLAN_20261206.md. Teacher (user, relayed
2026-12-07 ~04:00 UTC): "With latest 8 gpu models" = the newest slab19D_8gpu pair in eval/out/slab19D/BEST (never an acp2 pair);
if BEST is stale (> 1 h older than the newest scored 8-GPU pair's score), the newest scored one. Picked per round by run_S.sh.
Nothing committed (student stays uncommitted until its closed-loop score is proven). NIST geometry and the route files stay local.


## SIM NOW ON S4 + 36,000 (user 2026-12-07 ~05:45 PT: "Get the round 4 ready for sim run with gamepad", "Spawn at apparatus")
- nist-pad-sim restarted 05:51 PT on `~/acp_deploy_bundles/student_S4_pair36000_20261207` (S4 + slab19D_8gpu 36,000), scene
  park_all_nist (NIST r3), spawn nist_start (62.743, -7.999). Checked: standing (pelvis 0.81 m), depth 25.0 Hz, student ~25 Hz, pad
  waiting. Checks: student ONNX parity PASS, tracker ONNX PASS, obs_check PASS, A1 parity on ours_v4 PASS.
- S4 + 36,000 scores 117/150 (78 %, CI 71-84) to the end, stairs 118/119, toe past the next nose 18.2 % (teacher 10.9 %), ramps 29.
- Switch back to S2 + 35,750 (120/150, toe 7.8 %), from the repo folder:
  `systemctl --user stop nist-pad-sim; deploy/hiking/sim/run_sim.sh --stop; systemctl --user reset-failed nist-pad-sim; systemd-run --user --unit nist-pad-sim -p MemoryMax=6G -p WorkingDirectory=$PWD --setenv=DISPLAY=:1 --setenv=XAUTHORITY=/run/user/1000/gdm/Xauthority --setenv=BUNDLE=$HOME/acp_deploy_bundles/student_S2_pair35750_20261207 bash deploy/hiking/sim/run_nist_practice.sh`

## MORNING NOTE (2026-12-07, written 02:45 PT, updated 05:00 PT)
**(until 05:51 PT; now S4, see above) Gamepad sim ran bundle `~/acp_deploy_bundles/student_S2_pair35750_20261207`** = depth student S2 (round 2 of the stairs
retrain, kit_S) + slab19D_8gpu pair 35,750; waist camera, pitch -2.0; scene park_all_nist (NIST r3, photo textures), spawn nist_start,
pad R2 turn mode as before. Unit `nist-pad-sim` (MemoryMax 6G), restarted 00:15 PT; checked: viewer up, robot standing at nist_start,
depth 24.9 Hz, student 24.7 Hz, pad waiting for a controller.

Scores, NIST r3 (ours_v4), official protocol, 50 seeds x fixed / vary / pad, to the end:
| run | to the end | fixed / vary / pad | NIST stairs up | toe past next nose (tread landings) | failures by section |
|---|---|---|---|---|---|
| **S2 + 35,750 (robot mode: noise, 60-120 ms delay)** | **120/150 (80 %, CI 73-86)** | 40 / 44 / 36 | 120/120 | 7.8 % | ramps 25, flat 3, 4x4s 2 |
| 35,750 on teacher maps | 86/150 (57 %, CI 49-65) | 27 / 32 / 27 | 86/86 | 7.5 % | ramps 52, flat 12 |
| S1 + 35,000 (robot mode) | 127/150 (85 %, CI 78-90) | 45 / 44 / 38 | 127/127 | 12.2 % | ramps 16, flat 6, 4x4s 1 |
| S3 + 36,000 (robot mode) | 109/150 (73 %, CI 65-79) | 41 / 37 / 31 | 109/109 | 18.6 % | ramps 36, flat 5 |
| S4 + 36,000 (robot mode; S4 = round 4 from S3) | 117/150 (78 %, CI 71-84) | 39 / 41 / 37 | 118/119 | 18.2 % | ramps 29, flat 2, stairs 1, landing 1 |
| S4b + 35,750 (robot mode; S4b = from S2 on rounds 1-4 data) | 108/150 (72 %, CI 64-79) | 35 / 41 / 32 | 108/108 | 11.0 % | ramps 40, flat 2 |
| 36,000 on teacher maps | 100/150 (67 %, CI 59-74) | 36 / 36 / 28 | - | 10.9 % | ramps 46, flat 3, stairs 1 |
| 12-03 robot bundle (32,500 + C_c_a) | 87/150 (58 %) | - | 88/104 (85 %) | 24.5 % | curbs 18, wedges 27, stairs 16 |
| 32,500 on teacher maps | 134/150 (89 %) | 47 / 48 / 39 | 134/137 | 9.1 % | - |
- **Weakness: the slab19D pairs fail on the wedges.** 35,750 on teacher maps loses 52 of 150 runs on the ramps (falls in the turn
  in place at B2, stalls toward B1); with the student it still loses 25 there. 32,500 (12-03 bundle's pair) is far better on the
  wedges (134/150 on teacher maps). Stairs are perfect for every slab19D pair and student (100 % of climbs).
- Gates: S2 passes G1-G4; G5 (toe past the nose <= teacher) misses by 0.3 points (7.8 vs 7.5 %); G0 (offline edge p90 <= 5 cm)
  fails for every student (likely unreachable with 20 cm risers; edge position p50 1.2 / p90 2.8 cm meets the plan). Not run yet:
  slab / block-step test, garage stairs route, extended_v5 routes.
- Why S2: best toe share of all students (7.8 %, teacher 7.5 %) with 80 % to the end; S1 (127/150) is not packaged and has 12.2 %;
  S3 / S4 / S4b gated lower (12:59 UTC). Pair 36,000 raises every student's toe share (S3: 24.9 % fixed with 36,000, 11.8 % with
  35,750). Round 5 (S2 lineage, 36,000) runs on acp2; its gate decides nothing for this morning.
- Second bundle (S2 + 32,500, for the wedges): `~/acp_deploy_bundles/student_S2_pair32500_20261207` (not gated with 32,500).

Switch the sim (each a single command; the robot is not involved):
- back to the 12-03 bundle (C_c_a + 32,500):
  `systemctl --user stop nist-pad-sim; deploy/hiking/sim/run_sim.sh --stop; systemctl --user reset-failed nist-pad-sim; systemd-run --user --unit nist-pad-sim -p MemoryMax=6G -p WorkingDirectory=$PWD --setenv=DISPLAY=:1 --setenv=XAUTHORITY=/run/user/1000/gdm/Xauthority bash deploy/hiking/sim/run_nist_practice.sh`
  (from the repo folder; no BUNDLE = the 12-03 default)
- to S2 + 32,500: the same with `--setenv=BUNDLE=$HOME/acp_deploy_bundles/student_S2_pair32500_20261207` before `bash`.

## Code (worktree, uncommitted)
- New folder `models/acp_depth/kit_S/`: run_S.sh (chain), gate_S.sh + gate_S.py (gates), t1_labels.py, t234.py, t6_norm.py,
  stairs_toe.py (T5), nist_routes.py, pull_old.sh, clip_rec.sh; *.orig.py = the files before this work.
- `models/acp_depth/train_fine.py`: flags --track-edge-w / --track-under / --grad-w / --track-sample / --stair-oversample / --select,
  env TRACK_W (node C_f) and TRAIN_DEV; stair-val edge-band metrics each epoch. Defaults = the old loss.
- `models/acp_depth/fine_student.py`: `track_nearest` (default False = bilinear as before).
- `models/acp_depth/collect.py`: type@folder (extended_v5_train), ACPD_NIST_ROUTES (NIST jobs = eval/harness.py on ours_v4 with
  APP_ROUTE, every gate on; seeds 7000 + 300 (seed % 60) + 2 i).
- Route files `eval/data/apparatus/ours_v4/route_stu_{stairs,curbs,wedges}_NNN.json` (120, seed 61; local, git-ignored folder).

## CPU prep results (2026-12-07 03:55-04:05 UTC)
- T1 labels: walls in the labels: homes / street_front 100 % of wall cells within 2 cm of the physical top, NIST r3 99.7 % (rest: a
  3 cm patch at a 1.65 m partition end). Nose: step-up x in the label vs the compiled model on 14 lines along the NIST flight, max
  1.0 cm (pass). No stamp needed. (t1_labels.json; t1_labels_v4only.json = the plain-ray run used for the nose number; the
  header-aware run mislabels the stair side rail as a header near y 0.93, nose max 4 cm there: a test artefact.)
- T2 sampling (true labels, 12,526 tracker points within 4 cm of a step): bilinear and nearest both p50 0.01 / p90 0.02 cm; under-read
  > 2 cm 2.3 % bilinear vs 0.7 % nearest. Tracker points sit on cell centres in x (half a cell in y), so bilinear never blends across a
  riser met head-on. Choice: bilinear (no model / deploy change). Structural cause 1 of the plan ruled out on true maps.
- T3 memory: on stair frames 65 % of tracker points had a depth return in the last 0.5 s, 71 % in 1.0 s; unseen in 0.5 s but seen
  in 1.0 s = 5.8 % (< 20 %): no lag change. Note 29 % are never seen within 1 s (under the feet).
- T4 loss: smeared riser vs sharp map: old loss x2.89, new x3.29, grad term x10.6 (pass); edge position metric reads a 1-cell shift as
  2.50 cm (pass); nearest export kept by TorchScript (pass); 8-step CPU training run with every flag (pass). Lags: not built (T3).
- T5 toe per tread landing (ours_v4, X19 runs): teacher 32,500 true maps 7.8 / 9.6 / 10.6 % (fixed / vary / pad), bundle S32
  20.7 / 25.7 / 28.0 %, planner-only 12.6 %, tracker-only 24.4 %. Gate G5 = student <= teacher pair.
- T6 normaliser slab19D 35,000 vs gaitall 32,500: tracker scan std ratio 0.99-1.00 (identical); planner graph has no scan
  normaliser (only h_mu / h_sd for proprio). No tighter targets needed.
- T7 chain: run_S.sh; collect smoke (SMOKE=1) see the log below.

## Decisions (mine, 2026-12-07)
- Old data: desktop disk had 9.9 GB free, so 150 seeded-random episodes of each of r1, d1, d2, e1, e2, e3 (~1.4 GB, pulled read-only
  from acp2 to ~/acp_local/student_S/old) instead of all ~9.7 GB. Init C_d last_state.pt (the chain's kept student).
- garage_stairs (tp_train) left out of training: the plan names the garage stairs route as G3's held-out stair check.
- NIST episodes use ours_v4 geometry (= app_nist r3) with own route files (random spawns / targets) and seeds 7000+, never the
  eval route or seeds 2000-2049. ours_v4 is then not fully held out for the student (plan section 2, as noted there).
- Round 1 = two collects (record with the pair, DAgger with C_d), ~303 courses x 2 seeds each, mix of plan section 2.
- Gate G3 here covers the ours_v4 sections only; slab / block-step test, garage stairs route and the extended_v5 routes are
  run after an ours_v4 PASS (not automated yet).

## Log
- 04:05 UTC collect smoke (3 tile routes + 1 NIST route, DAgger C_d): all 4 ok, 8 episodes; NIST job ran every harness gate
  (realism, riser_reach, eval_slope strict passed). The teacher check pattern did not match ("ACP slab19D_35000, iteration 35000" is
  the summary text): fixed to match that and require the pair's card to point at pair_slab19D_8gpu_<it>.
- 04:08 chain start; old subset pulled (6 x 150 episodes, ~1.35 GB). 04:10 collect data_s1r OOM-killed (12 workers, 30 GB cap)
  after 11 courses. Fix: 9 workers, 36 GB cap (peak 24 GB at 21 courses); restarted 04:11 from scratch (partial data removed).
  Rate ~7 courses / min -> data_s1r ~04:55, data_s1d ~05:45, train ~06:30, gates ~07:30 UTC.
- 04:45 data_s1r DONE 601 episodes 0.90 GB; 05:21 data_s1d DONE 601 episodes 0.87 GB. 2 + 2 courses refused by the realism gate
  (real_stairs tiles: height-field steps outside solid boxes / a riser box past 3 cm) and skipped, as designed.
- 05:21 train S1: 1,876 train episodes (839,262 frames, 9.9 GB in RAM), val 208. The stair flag marks 62 % of frames (any step up
  >= 5 cm within the tracker width, + 1.5 m before): broader than "stairs" (4x4s, blocks, walls count), so x3 oversampling is diluted.
  Epoch 1-2 on the new stair-weighted val: fine 4.6, terrain 15.0, track 2.4 cm; edge band |err| p50 1.5 / p90 15.3, edge position
  p50 2.5 / p90 10 cm (C_d's own val, old mix: fine 1.8, terrain 8.4, track 0.9). ~16 s / epoch -> trained ~05:50.
- 05:44 S1 trained (best = epoch 63 by stair-val edge p90; val fine 4.0, terrain 13.0, track 2.0 cm; edge band p50 1.29 / p90 13.5,
  edge position p50 2.4 / p90 10 cm). The training val band counts every step > 3 cm incl. walls and tall boxes, so its p90 is
  not the plan's stair number. Offline G0 on the 3 recorded NIST stairs clips (kit_S/g0_clip.py, steps 3-25 cm only, training noise /
  delay / mount error, same samples per student):
  | student | edge |err| p50 / p90 cm | bias | under-read > 2 cm | edge position p50 / p90 cm | never crossed |
  | C_d | 2.55 / 17.8 | -0.11 | 30.0 % | 2.34 / 6.71 | 7.0 % |
  | S1 best (ep 63) | 1.10 / 15.3 | +0.12 | 15.6 % | 1.24 / 2.77 | 0.5 % |
  | S1 last | 1.14 / 15.2 | +0.38 | 14.0 % | 1.09 / 2.69 | 0.5 % |
  Edge position now meets the plan (<= 1.5 / <= 3); point |err| p90 <= 5 cm is not met and likely cannot be with 20 cm risers (a
  point within ~1 cm of a nose reads either tread). Under-reads halved. 05:44 gate S1 started (waiting for the CPU lock).
- Disk: 61 GB free at 05:21 (space was freed by someone else); the guard stays on.

## Disk (coordinator 2026-12-07 04:20 UTC: root disk at 100 %)
- Estimate round 1: collects ~1.9 GB (1.5 MB / episode), student < 0.1 GB, gates ~1.2 GB (robot-mode maps kept only for S fixed;
  X19 kept them for every student run, 1.1 GB each); old subset already 1.3 GB. Round 2 would add ~2.1 GB.
- Unit stu-diskguard (kit_S/diskguard.sh): < 3 GB free -> freezes the chain's run-*.scope cgroups, logs "DISK GUARD" in status.txt;
  thaws at >= 3.5 GB. Collect refuses to start < 4 GB, gate < 3 GB. Nothing is deleted.

## Round >= 2 data on the shared filesystem (coordinator 2026-12-07 ~04:30 UTC)
- ~/acp_local/student_S/round_2.env (= kit_S/remote_round.env, also round_3.env): sourced by run_S.sh at the round start; collect
  moves episodes (> 1 min old, every 60 s, rsync --remove-source-files after verify) to acp2:/mnt/filesystem-g4/tracks/acp/students/
  student_S/data_s<k>d; train reads "acp2:<dir>" (train_fine.py fetch_remote: ssh + tar into memory). Tested on 2 episodes
  (student_S/test on acp2, 2 files, left in place: deleting is the user's call).

## Round 2 on acp2 (coordinator / user 2026-12-07 ~06:20 UTC: "train the student on acp2, then run evals on apparatus routes. get
## the sim stack ready by morning")
- Pair: slab19D_8gpu 35,750 (BEST at 06:25 UTC, "toe misses 18 %"); T6 vs 32,500: std ratio 0.99-1.01 (round_2_t6.json).
- acp2: kit /mnt/filesystem-g4/tracks/acp/students/kit_S (code synced by kit_S/node/sync_kit.sh: eval code without eval/out and
  without eval/data/apparatus, so no NIST r3 geometry or route files on the node; home_stairs copied to evalkit/assets/extended_v5_train).
  tmux studS2 runs kit_S/node/run_S2_node.sh: data_s2d (DAgger S1, 303 courses x 2, 16 workers, started 06:29, teacher check ok)
  -> waits for data_s2n.DONE -> trains S2 from S1 on full r1 d1 d2 e1 e2 e3 + s1r + s1d + s2d + s2n -> S2/TRAINED. Log status_node.txt.
  Data / outputs: /mnt/filesystem-g4/tracks/acp/students/student_S (S1 and round-1 data copied there by kit_S/push_r1.sh).
- Desktop unit stu-r2 (kit_S/run_r2.sh, log ~/acp_local/student_S/status_r2.txt): NIST r3 DAgger data (120 routes x 2, CPU ray-cast,
  no GPU) -> acp2 data_s2n -> waits for S2 -> pulls S2 -> gate_S.sh S2 with pair 35,750 (= the apparatus eval the user asked for:
  ours_v4, 50 seeds x fixed / vary / pad, teacher maps beside it).
- Desktop round-1 chain stops after the S1 gate (STOP file), so the 5090 is free except for gate depth renders.
- Bundle + sim (to do after the S2 gate): package on acp2 with kit_C/post_pkg.sh (student ONNX + tracker ONNX + parity), bundle as
  ~/acp_deploy_bundles/build_student_bundle_pair.sh does, then BUNDLE=<new> in the nist-pad-sim unit.

## Results
- S1 gate (pair 35,000, ours_v4 150 trials, 2026-12-07 08:06 UTC): FAIL on G5 and G0 only. G1 stairs up 127/127 (teacher 60/60);
  G2 to the end 127/150 (85 %) vs teacher 35,000 true maps 60/150 (40 %; ramps 85 failures); G3 sections student ramps 16 / flat 6 /
  4x4s 1; G4 tracker-only stairs 44/44, end 44/50 (teacher fixed 22/50); G5 toe past next nose 12.2 % (67/548) vs teacher 8.8 % (22/251)
  (bundle S32 24.5 %); G0 training-val edge p90 13.5 cm (metric counts walls; clip numbers above). Robot bundle reference 87/150.
- S2 gate = the user's apparatus eval (pair 35,750, ours_v4, 2026-12-07 09:20 UTC): to the end 120/150 (80 %, CI 73-86;
  fixed 40 / vary 44 / pad 36) vs 35,750 on teacher maps 86/150 (57 %, CI 49-65; 27 / 32 / 27) vs robot bundle 87/150. Stairs up
  120/120 (teacher 86/86). Toe past the next nose 7.8 % (43/550) vs teacher 7.5 % (28/375) (bundle 24.5 %): G5 FAIL by 0.3 points.
  Failures: ramps 25 / flat 3 / 4x4s 2 (teacher ramps 52 / flat 12). G4 tracker-only stairs 38/39, end 38/50. G1-G4 PASS.
  S1 per variant: 45 / 44 / 38 (127/150, CI 78-90) vs teacher 35,000 22 / 22 / 16 (60/150).
- Round 3 on acp2 since 07:53 UTC (pair 36,000 = BEST then): tmux studS3 (kit_S/node/run_S3_node.sh, status_node3.txt), desktop
  unit stu-r3 (kit_S/run_r3.sh, status_r3.txt).

## Bundles (2026-12-07 ~08:10 UTC)
- S2 packaged on acp2 (kit_C/post_pkg.sh on pkgsrc_S2 = S2/student.pt, the gated best-epoch student): student ONNX parity 2.9e-05 m
  PASS, tracker ONNX PASS, obs_check PASS ("CHECK FAILED" line = the planner pair recording is missing, as for earlier pairs); the
  deploy-core parity step failed on the node (kit_C repo has no eval/data/apparatus/ours/route.json): not run, to do on the desktop.
- ~/acp_deploy_bundles/student_S2_pair35750_20261207 and student_S2_pair32500_20261207 (kit_S/build_bundle_S.sh, layout of the
  12-03 bundle, SHA256SUMS). Packages in ~/acp_robot_candidates/pkg_S2_p35750, pkg_S2_p32500.

## Rounds 3 and 4 on acp2 (coordinator decisions 2026-12-07: no idle GPU)
- Round 3: pair 36,000 (BEST from ~07:50 UTC, "toe misses 4 %"), DAgger S2, node tmux studS3 (run_S3_node.sh), desktop stu-r3
  (run_r3.sh). S3 trained 09:12 UTC (val track 1.28 cm, edge p90 10.0); gate S3 with 36,000 started 09:12 UTC.
- Round 4: pair 36,000, DAgger S3, node tmux studS4 (run_S4_node.sh, status_node4.txt), desktop stu-r4 (run_r4.sh, status_r4.txt),
  started 09:19 UTC. Yields acp2 to slab19W when student_S/YIELD_ACP2 appears (collect killed + partial moved aside; or train_fine
  YIELD_FILE stop at an epoch end with last_state.pt saved); marker student_S/S4.YIELDED. Resume after the yield: same tmux command
  (the collect redoes, training restarts from S3; or use S4/last_state.pt as --init by hand).
- Gamepad sim: nist-pad-sim restarted 00:15 PT on student_S2_pair35750_20261207 (verified: viewer up, standing at nist_start, depth
  24.9 Hz, student 24.7 Hz, pad waiting). A1 deploy parity of S2 PASS on ours_v4 (kit_S/a1_parity_v4.py: deploy/acp/tests/
  test_a1_parity.py uses "ours", refused by COURSE_SLOPE_GATE).

## Round 5+ (generic, coordinator 2026-12-07 ~09:40 UTC: NIST collection may run on acp2)
- acp2 kit_S/repo/eval/data/apparatus/ours_v4 (+ route_stu_*) copied (canonical check OK; smoke: 1 NIST route ok, slope gate strict
  passed). kit_S/node/run_Sk_node.sh K: one collect (tiles + 120 NIST routes, seed 60 + 2K), train S<K> from S<K-1>, yield checks.
  Desktop kit_S/run_rk.sh K IT: wait, pull, gate. Start: $R/round<K>.pair = "<it> <node pair dir>"; acp2
  `tmux new -d -s studS<K> "bash /mnt/filesystem-g4/tracks/acp/students/kit_S/run_Sk_node.sh <K>"`; desktop
  `systemd-run --user --unit stu-r<K> --collect -p MemoryMax=2G bash <repo>/models/acp_depth/kit_S/run_rk.sh <K> <it>`.

## S3 diagnosis and S4b (2026-12-07 ~10:45 UTC)
- S3 + 36,000 gate: 109/150 (73 %, CI 65-79; 41 / 37 / 31), teacher 36,000 100/150 (36 / 36 / 28); toe past nose 18.6 % vs teacher
  10.9 %; ramps 36 / flat 5. Fixed variant only: S2+35,750 12.5 %, T35,750 2.7 %, S3+36,000 24.9 %, T36,000 13.9 %.
- Check queued (coordinator OK): S3 + 35,750 fixed, robot mode (unit stu-chk3, kit_S/check_S3_35750.sh, ~/acp_local/student_S/S3/
  x35750_fixed/STATUS). Rule (mine): toe share > 18 % => S3 itself (round 4 continues from S2: S4b); <= 15 % => S3 x 36,000 (S4 kept).
- Round 4 had already trained S4 from S3 (10:37 UTC; gate S4 + 36,000 queued). acp2 idle -> S4b started at once (no-idle rule):
  from S2/last_state.pt on all data of rounds 1-4 (14 sets), tmux studS4b, status_node4b.txt. First start listed data_s1d twice
  (glob in run_Sk_node.sh too, fixed in both), moved to S4b.aborted_dupdata, restarted 10:46.
- 11:03 UTC check result: S3 + 35,750 fixed: toe past nose 11.8 % (22/187) = S2 + 35,750's 12.5 % -> the high S3 share comes from
  S3 x 36,000, not S3 alone. Decision (mine, per the coordinator's rule): round 4 (S4 from S3, pair 36,000) is kept; its gate runs.
  S4b (from S2, all data, already training) is kept as an extra candidate and gated with 35,750 (unit stu-r4b, run_rk.sh 4b 35750),
  the pair of the sim bundle. Note S3 + 35,750 fixed reached the end 32/50 (S2 + 35,750 fixed 40/50), stairs up 32/33.

- 11:23 UTC round 5 on acp2 (coordinator): `PREV=2 run_Sk_node.sh 5` (DAgger + init S2, pair 36,000, NIST share on acp2, 363 courses
  x 2), tmux studS5, status_node5.txt; desktop stu-r5 (run_rk.sh 5 36000). Yield rule active. Bundle switch helper:
  kit_S/switch_sim.sh <S> <it> (SWITCH=1 restarts nist-pad-sim on it) if S4b / S4 / S5 gates better than S2.

- 11:54 UTC slab19W wrote YIELD_ACP2; round 5 had finished its collect (data_s5d: 720 episodes incl. NIST, 1.11 GB, 2 courses
  refused by the realism gate) and stopped training S5 at an epoch end at 11:59 UTC (S5/YIELDED; partial S5, not gated). acp2 is
  slab19W's now. To resume round 5 later: remove nothing; on acp2 `tmux new -d -s studS5 "PREV=2 bash .../kit_S/run_Sk_node.sh 5"`
  (collect is skipped, training restarts from S2 into S5/), desktop `run_rk.sh 5 36000`. Remove YIELD_ACP2 first (ask: it is
  slab19W's file).
- 12:59 UTC S4 / S4b gates: no better than S2 (see the morning note); the sim stays on S2 + 35,750 (checked 13:00 UTC: depth 25 Hz,
  student 24.8 Hz, standing, pad waiting).

## S5 = S4 recipe + teacher slab19P2b_8gpu 38,500, on node acp's GPU (coordinator 2026-12-07 ~16:20 PT; started 23:56 UTC)
- Recipe of S4 (run_S4_node.sh): DAgger with S4/student.pt, warm start S4/last_state.pt, D435 noise, same train flags / 100 epochs /
  --select edge, data = S4's 14 sets + data_s5p. Teacher pair /mnt/filesystem-g4/tracks/acp/eval/pair_slab19P2b_8gpu_038500.
- Mix change (coordinator ~16:00 PT, "fair share", user asked whether wedges were trained): tiles wedges 17->30, wedge_field 18->30,
  slopes 15->25; NIST wedge routes 20->40 (+20, seed 7207) and 40 new NIST ramp-station routes route_stu_wstation_* (B1/B2-like
  station + 3 x ~44 deg turn in place, kit_S/s5/nist_routes_s5.py); the rest as S4. Courses: S4 round 363 (ramps 19 %, apparatus 33 %,
  stairs 41 %), S5 458 (ramps 36 %, apparatus 39 %, stairs 32 %). Apparatus "ours" (pre-v4) stays out: refused by COURSE_SLOPE_GATE strict.
- Differences from S4 (why): node acp not acp2 (brief); NIST share collected in the same node collect (as run_Sk_node.sh) instead of
  on the desktop; collect python ~/acpd_cpu (acp_env's MuJoCo raised "unknown exception" in spec.compile on ours_v4, 3/3 smoke fails);
  nice 15; seed 72; no yield logic. Old round-5 S5 (from S2, yielded) moved to student_S/_trash/r5_yielded_S2lineage_20261207.
- Code: kit_S/s5/{run_S5P_node.sh, run_r5p.sh, post_pkg_acp.sh, build_bundle_S5.sh (+ release_hold.py), gate_teacher_only.sh,
  nist_routes_s5.py, nist_routes_s5.json}; node copies in /mnt/filesystem-g4/tracks/acp/students/kit_S.
- Smoke 23:54-23:56 UTC: 3 NIST routes (1 wedge, 2 station) ok, 6 episodes, teacher check ok.
- Went wrong: (1) acp_env collect failed (above), switched env. (2) Another agent's GPU job (stair_starts ss_eval.py on P2b 38,500)
  started on acp's GPU ~23:53 UTC; coordinator told. (3) I removed my own empty smoke marker data_s5p_smoke.DONE on the shared FS.

- 02:20 UTC S5 trained (62 min, best epoch 49: val track 1.48 cm, edge p90 10.7, terrain 9.7; S4: 1.53 / 11.3 / 9.2).
- Package (node, 02:21): student ONNX parity 5.2e-05 PASS, tracker ONNX PASS, obs_check PASS ("CHECK FAILED" = pair recording missing,
  as for every pair). A1 deploy parity on ours_v4: FAIL by the tool's bar on 1 planner-scan cell of 187 at 2 of 1000 steps (core 2.0000,
  clipped at 2.0, vs eval 2.0306); tracker scan 6.5e-06, action 3.7e-05; S4 student + P2b pair PASS and S5 student + 36,000 PASS.
  Read as a clip saturation, not a deploy defect (kit_S/s5/a1_dbg.py; note in the bundle's reference/checks.txt).
- Bundle ~/acp_deploy_bundles/student_S5_pair38500_20261207 built 03:45 UTC (coordinator: drive now, before the gate), same files as
  S4's incl. release_hold.py. Sim: switched to S5 03:48 UTC; first start went ASSIST -> SAFE (joint/IMU data 121 ms old, desktop loaded)
  and stayed DAMP; restarted 03:49 UTC. From 03:50 UTC the sim is the user's (coordinator): no stop / restart by me; switching only with
  deploy/hiking/sim/switch_sim_bundle.sh on the coordinator's or user's word (my kit_S/s5/pad_sim.sh is not to be used).

## 2026-12-08 04:00-04:45 UTC: S5 bundle fails in the gamepad sim -> cause is the P2b pair in the deploy loop (coordinator URGENT)
- Desktop rebooted ~03:55 UTC: S5 gate killed after S_fixed (41/50); not restarted (coordinator). Sim is the user's (S4 now).
- Tool: ~/acp_local/deploy_dbg (run_sim_dbg.sh = run_sim.sh in its own container x2dbg, own network namespace, no viewer, --cpus 8,
  scripted pad; matrix*.sh, ana.py; runs in run/<combo>_<test>[tag]). Combos a S5 bundle, b S4 bundle, c S4 student + P2b, d S5 student + 36,000.
- Results: ramps (walk on past B1 into the far end): P2b falls 6/6 (incl. true scans, strike off, 2 seeds), 36,000 0/6. True flat scene:
  all fine. Near the apparatus standing: P2b fell 1/3. Harness same scenario (teacher, route_dbg_b1push.json, 6 seeds): P2b 1/6 falls,
  36,000 3/6 -> harness does not reproduce the deploy-loop fragility.
- Bundle files = pair files (sha256); adapter_card differs only in path / iteration / label; tracker ONNX, obs_check, A1 pass.
- Lead (not proven): P2b trained with ACP_SLAB_FH_MIX=clean:1.0 (tracker saw only foothold-cleaned targets; slab19D 30 % raw); deploy
  node and eval adapter run the RAW planner (no foothold_clean anywhere in deploy/ or eval/adapters).
- Asked the coordinator: (b) S5 student + 36,000 bundle (stable in the deploy loop, ungated) and/or (c) foothold_clean in a deploy-core copy.

## Real depth study (user 10:58 / 11:10 PT via coordinator: baby steps outdoors with S4 + R3 38,000)
- Code kit_S/s6/realdepth/ (load.py, replay.py, replay_student.py, pitch_eval.py, floor_fit.py, ablate.py, sim_holes.py, legs.py, stride.py,
  stride_coord.py = the coordinator's metric, figure.py); outputs ~/acp_local/student_S/realdepth/ (legs_real_vs_sim.png, realdepth_verdict.png).
- Replays exact: planner on logged hist/goal/map = logged targets (6e-08); student ONNX on recorded depth + IMU/waist = logged maps (p50 0.3 cm).
- Legs: sim renders them as valid near depth (bottom third 49 % near, 0 % invalid); real gives holes (56 % invalid, 12 % near).
  Holes do not matter: offline (sim episodes, holes < 0.55 m) planner reach 0.40 m both; deploy loop (debug copy acp_depth_pub_holes.py
  --holes-min 0.62, rows 30-44 ~42 % invalid; run_sim_dbg.sh passes SIM_DEPTH_HOLES_MIN) flat 15 s at vx 0.4, 3 seeds: holes off 64.0-64.2 deg /
  1.95 steps/s / targets 0.5 m / 9.6 m; holes on 64.3-64.4 / 1.95-2.01 / 0.5 / 9.7-9.8 m. Robot walk 1: 42.5 deg / 2.26 steps/s / targets 0.2 m.
  4x4 test (park_all_nist spawn nist_4x4s): stuck in all 6 runs (< 1 m in 15 s, 24-38 deg) holes on or off -> not discriminating.
- Real map: ahead band (x 0.4-0.8) 38 % cells > +4 cm over its floor (sim student on flat 0.7 %), tilt 3.9 cm/m. Real depth vs flat-floor
  geometry: 0.89 at the top rows (11 cm nearer) at cam pitch -2; fits 1.00 at +4 deg (a ~6 deg pitch / attitude discrepancy). Student re-run
  at +4: tilt 0.3 cm/m, ahead bumps 19 %, planner reach still 0.20 m.
- Planner on the robot's proprio: robot map 0.20 m, ahead band -> floor 0.30, bumps clipped +3 cm 0.30, all floor 0.40 (sim deploy 0.5 m).
  -> the map ahead shortens the plan (0.2 vs 0.4 m); the rest is the robot's own short-step proprio history (self-reinforcing).

## S4 + R3 38,000 (coordinator 09:00 PT: bundle first for the user's sim review; gate on node acp + acp2 only, no desktop work)
- 17:00 UTC hand-over (r38_bundle_node.sh) -> package -> A1; desktop stu-r38-bundle (light) built student_S4_pair38000_20261208 at 17:04 UTC
  (09:04 PT; robot_bundles copy md5 match). obs_check PASS, tracker ONNX 1.7e-05 PASS. A1 action 9.05e-04 "FAIL": a1_dbg2 on node acp
  (student_S/a1dbg/S4_R3_38000.*): ONNX 6.3e-06; one feedback spike steps 248-275 through the history, max joint-target diff 2.8e-04 rad;
  same pattern as R 36,750 -> not a deploy defect.
- Gate: all three variants on node acp GPU (fixed + vary from 17:06, padall from 17:12 UTC); r38_gate_score.sh writes
  student_S/S4_R3_38000_gates.md + .GATE_DONE + a GATE line in student_S/status_r38.txt.
- RESULT 17:25 UTC (09:25 PT): S4 + R3 38,000 fixed 48, vary 48, padall 44 = 140/150 (S4 + R3 37,750 143; teacher R3 38,000 145).
  Fails: stairs falls 3, B2 falls 4 + stall 1, B1 stall 1, 4x4s fall 1. Score table copied into both bundle copies (reference/score_table.md).
- acp2: its acp_env MuJoCo fails spec.compile on ours_v4 ("unknown exception", as noted for S5) even with the evalpkgs overlay. Copying node
  acp's acpd_cpu venv (python 3.12.3 on both) to students/acpd_cpu_snap on the shared FS for later use at /var/tmp/acp2home/acpd_cpu;
  eval tree for acp2 at /var/tmp/acp2home/x2p_eval (env.sh patched: REPO, PA_ROBOT_DIR evalkit, PY=/var/tmp/acp2home/acpd_cpu/bin/python).
  17:25 UTC acp2 READY: venv installed at /var/tmp/acp2home/acpd_cpu; smoke S4 + R3 37,750 seed 2000 robot mode GPU = identical to node acp
  (success, 70.3 s, 605 steps), 43 s wall; only a harmless EGL renderer __del__ exception at exit. Run gates there with
  `cd /var/tmp/acp2home/x2p_eval; HOME=/var/tmp/acp2home PYG=/var/tmp/acp2home/acpd_cpu/bin/python bash $KN/gate_split.sh /var/tmp/acp2home/x2p_eval TAG STU PAIR VARIANT gpu`.

## S4 + R3 37,750 (user 07:45 PT via coordinator: "lets train student for it"; fast path as R2, no fine-tune)
- Started 15:49 UTC (07:49 PT). Node acp setsid kit_S/s6/r3_node.sh: hand-over -> pair_slab19R3_8gpu_037750/obs_full (R3 flags), gate fixed + vary
  (10 x 5 each, GPU), package pkg_S4_R3_37750 + A1; status student_S/status_r3.txt. Desktop unit stu-r3-desktop (r3_desktop.sh): padall only
  (10 parts, GPU, ~12 min, load ~+10 cores at nice 5; the user's sim unit left running), bundle student_S4_pair37750_20261208, score ->
  ~/acp_local/student_S/S4_R3_37750/gate/gates.md; status ~/acp_local/student_S/status_r3_desktop.txt. ETA ~08:15 PT.
- RESULT 16:02 UTC (08:02 PT): hand-over 410 s, obs_check PASS, tracker ONNX 1.5e-05, A1 PASS (action 9.4e-06). Gate S4 + R3 37,750:
  fixed 49, vary 49, padall 45 = 143/150 (S4 + R2 37,500 133; teacher R3 146: 50 / 48 / 48). Fails: B2 falls 4, landing 1, 4x4s 1, flat 1.
  Bundle ~/acp_deploy_bundles/student_S4_pair37750_20261208 (+ robot_bundles, md5 match, reference/score_table.md). Desktop padall took 9 min.
- acp2 (07:52 PT offer): not used for this gate (node vary would finish as fast as acp2 setup + run). Prepared: eval code snapshot
  /mnt/filesystem-g4/tracks/acp/students/x2p_eval_snap (x2p_eval without eval/out, + nist_v4 tools + ours_v2_build). acp2 python =
  env PYTHONPATH=/var/tmp/acp2home/evalpkgs /var/tmp/acp2home/acp_env/bin/python (kit_C/run_C.sh); env.sh paths need patching there.

## S4 + R2 37,500 (coordinator ~06:15 PT: new best teacher pair_slab19R2_8gpu_037500, NIST 141/150; same as S4 + R 36,750, no fine-tune)
- Started 14:18 UTC (06:18 PT). Node acp (setsid kit_S/s6/r2_node.sh): full hand-over -> pair/obs_full/obs_check.npz (dev/slab19R/export_code,
  R2 flags, route-seen cache), gate fixed + vary seeds s+2..s+4 (GPU), package pkg_S4_R2_37500 + A1; status student_S/status_r2.txt (PROGRESS
  every minute), marker S4_R2_37500.NODE_DONE. Desktop unit stu-r2-desktop (r2_desktop.sh): gate padall + vary seeds s, s+1 (GPU), bundle
  student_S4_pair37500_20261208 (build_bundle_R2.sh) + robot_bundles copy, score -> ~/acp_local/student_S/S4_R2_37500/gate/gates.md;
  status ~/acp_local/student_S/status_r2_desktop.txt, marker S4_R2_37500.DONE. ETA gate + bundle ~06:45 PT.
- RESULT 14:30 UTC (06:30 PT): hand-over 82 s, obs_check PASS (planner pair recording missing, as for every pair); A1 PASS (action 1.25e-05).
  Gate S4 + R2 37,500: fixed 47, vary 48, padall 38 = 133/150 (S4 + R 36,750 127: 45 / 49 / 33; teacher R2 141: 48 / 50 / 43).
  Fails: padall B2 5 falls + 5 stalls, vary B2 2 falls, fixed B1 1 fall; flat 2, stairs 2. Bundle ~/acp_deploy_bundles/student_S4_pair37500_20261208
  (+ robot_bundles, md5 match, reference/score_table.md). Nothing running.

## S4ft_R36750 = S4 fine-tuned for pair R 36,750 (user 05:35 PT via coordinator; started 13:32 UTC = 05:32 PT)
- ETA (PT): collect done ~05:47 (acpc ray shard is the long pole; chain waits for it at most until 06:02), fine-tune ~06:05, package + A1
  ~06:10, bundle student_S4ft_pair36750_20261208 ~06:12, gate (fixed / vary / padall in parallel on node acp GPU) ~06:35.
- Collect (DAgger, S4 drives, R 36,750, seed 74): node acp tiles 27 courses (stairs 6, nosed 5, real 6, home 4, blocks 6) DONE 13:35, 54 eps;
  node acp NIST 48 routes (fb_nist48.json: wedges 20, B1/B2 ramp stations 20, stairs 6, curbs 2); acpc wedges 20 (wedges 8, wedge_field 8,
  slopes 4; CPU ray cast) into student_S/fb_acpc/ (acpc's login is uid 1000 and cannot write student_S; symlinked as data_fb_wedges*).
- Fine-tune: train_fine.py --init S4/last_state.pt, lr 1e-4, 20 epochs, --max-gb 20, S4's flags; data = fb shards + data_s6r (74 courses,
  R 36,750) + s5p + s4d + s4n + s3d + s3n. Output student_S/S4ft_R36750.
- Went wrong: acpc shard first run failed all 20 courses in 3 s (wrong student path after redirecting the output root), relaunched 13:34;
  its stale DONE marker moved to fb_acpc/_trash. Desktop: no simulation (nist-pad-sim active); only stu-fb-desktop (ssh polls + bundle copy).
- RESULT 14:04 UTC (06:04 PT): collect 8 min (190 episodes: tiles 54, NIST 96, wedges 40), fine-tune 7 min (load 134 s, 2375 episodes, 12.5 GB;
  val plan 5.26 -> 5.07 cm, track 2.18 -> 2.05), A1 PASS (action 1.7e-05; the chain's first A1 call had a wrong path, rerun on node acp),
  gate on node acp (all three variants in parallel): fixed 46, vary 44, padall 18 = 108/150 vs S4 + R 36,750 127 (45 / 49 / 33).
  Padall failures: B1 stalls 15 (S4 + R 4), B2 falls 10 (8). VERDICT: worse; keep student_S4_pair36750_20261208. Bundle
  student_S4ft_pair36750_20261208 built and copied but marked NOT RECOMMENDED (reference/GATE_VERDICT.txt, both copies).
  Likely cause (not proven): 20 epochs at lr 1e-4 on a 12.5 GB subset dominated by the new short NIST drills moved the map on the ramps.
- HOW TO RESUME: status (one PROGRESS line a minute) student_S/status_fb.txt on the shared FS; chain = node acp setsid
  kit_S/s6/fb_chain_node.sh (log student_S/fb_chain.out), markers student_S/S4ft_R36750.{FAILED,GATE_DONE,CHAIN_END}, pkg_S4ft_R36750/A1_DONE;
  gate dirs node acp ~/x2p_eval/eval/out/nist_v4_app_20261206/S4ft_R36750_{fixed,vary,padall}. Desktop unit stu-fb-desktop (fb_desktop.sh):
  bundle + score -> ~/acp_local/student_S/status_fb_desktop.txt, ~/acp_local/student_S/S4ft_R36750/gate/gates.md.

## S4 + new pair R 36,750 (coordinator 04:40 PT: no S6, no 3 h cycles; S4 is the student on the robot, trained for D 36,000)
- S6 killed cleanly 12:38 UTC (kill -CONT + kill); data_s6r (74 courses) kept. Units stu-r6, stu-s4padall stopped.
- Robot-mode NIST r3 150, S4 + R 36,750, split 10 parts x 5 (kit_S/s6/gate_split.sh, gate_split2.sh for seed subsets), 12:39-12:57 UTC:
  fixed 45/50 (node acp GPU), vary 49/50 (node acp 30 + desktop 20 GPU; acpc CPU ray cast was ~400 s/trial, too slow, stopped),
  padall 33/50 (desktop GPU) = 127/150. Teacher R 36,750 true maps: 47 / 50 / 37 = 134. S4 + D 36,000 (old gate): fixed 39, vary 41, pad 37 = 117.
  Failures S4+R: ramps B2 falls 3 (fixed) + 8 (padall), B1/B2 stalls 1 + 7, flat falls 2, stairs fall 1. Teacher padall: B2 falls 3, stalls 9.
  -> gap to the teacher is 7 trials, mostly B2 falls on the wedges in pad-driven trials (student map on the ramps).
  Results: node acp ~/x2p_eval/eval/out/nist_v4_app_20261206/S4_R36750_{fixed,vary_g3}, desktop eval/out/nist_v4_app_20261206/S4_R36750_{padall,vary_g2}.
- Bundle ~/acp_deploy_bundles/student_S4_pair36750_20261208 (+ robot_bundles copy, contents identical; md5 list differed only by sort order):
  student = the robot's S4 student.pt (md5 match), tracker ONNX 1.8e-05 PASS, obs_check (obs_full) PASS, A1 deploy parity: scans 2.8e-05 /
  5.6e-06 m PASS, action 2.94e-04 > tool bar 1e-4 -> "FAIL" (S5 + 36,000 had 3.7e-05; not investigated). kit_S/s6/bundle_s4r.sh.
- A1 action "FAIL" diagnosed 13:10 UTC (kit_S/s6/a1_dbg2.py + run_a1dbg.sh, ~/acp_local/student_S/a1dbg/): ONNX vs numpy 5e-06; the gap
  enters through the proprio history (fed-back previous action): one transient at steps 822-861, x1.4/step to 2.9e-04, back to 3e-06 by
  875; max joint-target difference 7.6e-05 rad. S4 + D 36,000 1.6e-05 PASS, S5 + D 36,000 9.3e-06 PASS. Not a deploy defect (note in the
  bundle's reference/a1_action_note.txt, both copies).
- Fallback prepared, NOT started: kit_S/s6/fb_collect.sh (shards tiles 30 courses / wedges 22 / nist 38, DAgger S4 + R 36,750) and
  fb_finetune.sh (S4/last_state.pt, lr 1e-4, 20 epochs, max 20 GB). Estimate: collect ~12-15 min (acp GPU 2 shards + acpc ray), load ~6 min +
  20 epochs ~10 min, package + A1 + bundle ~15 min, split gate ~15 min -> bundle ~45 min, gated ~60 min after start.
- Desktop padall ran without the shared CPU lock (coordinator asked for speed).

## S6 = S5 recipe + teacher slab19R_8gpu 36,750 (coordinator 2026-12-08 ~04:15 PT; collect started 12:21 UTC, restarted 12:26 UTC)
- Pair /mnt/filesystem-g4/tracks/acp/eval/pair_slab19R_8gpu_036750 (teacher NIST r3 150 on true maps 134/150 = fixed+vary+padall, wedge fails 15).
  Exported without obs_check.npz; the coordinator's hand-over writes obs_full/obs_check.npz; the package step waits for it (2 h), never fakes it.
- Recipe = S5 (s5/run_S5P_node.sh): DAgger with S5/student.pt, warm start S5/last_state.pt, same mix (EXTRA + nist_routes_s5.json, 458 courses),
  same train flags / 100 epochs / --select edge; data = S5's 15 sets + data_s6r. Differences: seed 73, nice 10 (not 15), progress lines
  every minute, bundle BEFORE the gate (deadline), gate split desktop (fixed + padall) / node acp (vary + pad).
- Checked before start: slab19R trains without ACP_SEEN_TALL_WALLS and the teacher eval runs without EVAL_SEEN_TALL_WALLS -> the kit's older
  harness/seen_map (no tall walls) gives the same teacher map; desktop eval code = node x2p_eval (md5 of harness, x2, seen_map, notouch,
  nist_canonical, adapters). Adapter card label of the pair is stale ("interim: stage-1 tracker ...", meta copied from 36,250); cosmetic.
- Gate: new protocol fixed + vary + padall (teacher's 134) and old fixed + vary + pad (S4's 117). S4 + D 36,000 padall baseline run on the
  desktop (unit stu-s4padall, eval/out/nist_v4_app_20261206/S4_D36000_padall; the eval monitor's queued run was lost in the reboot).
- Went wrong: 12:24 UTC the collect died with its tmux session (node acp's tmux server was restarted at 12:24:40 by another session; the eval
  watcher evalR became evalR2). Restarted 12:26 UTC detached with setsid nohup (partial moved to student_S/_trash/data_s6r.partial_122625).
  Lesson: no tmux for long jobs on shared node acp; setsid nohup (or systemd) instead.
- 12:33 UTC decision: seed 73 draws more real_stairs courses that COURSE_SLOPE_GATE / realism refuses (5 refusals in the first 52 courses;
  S5 had 3 in all). Refusals are the solid-obstacle gate working, not collect failures, but count in the "> 10 failed" abort; cap raised to
  40 in the running script (same-length in-place edit, bash keeps reading by offset). Real failures (falls etc.) are checked at the end.
- Code: kit_S/s6/{run_S6_node.sh, post_pkg_s6.sh, gate_node_s6.sh, run_r6.sh, build_bundle_S6.sh, score_s6.sh, s4_padall_baseline.sh,
  wedge_split.py}; node copies in /mnt/filesystem-g4/tracks/acp/students/kit_S/s6.

## HOW TO RESUME (S6 PAUSED, 2026-12-08 12:40 UTC = 04:40 PT)
- User 04:33 PT "Stop the student data collection and get the eval first", 04:36 PT "pause student until we see decent results on training
  runs". Coordinator SIGSTOPped the collect. Do nothing until the coordinator says resume.
- Done: collect data_s6r 74 / 458 courses (~142 episode files, 5 realism refusals, 0 real fails) in 8 min of running.
- Stopped on node acp (state T, SIGSTOP): collect.py parent 413880 + 16 workers 416595 417617 417626 417671 417912 418059 418253 418323
  418872 418970 419028 419363 419661 419726 419777 420072. collect.py has no wall-clock timeout, so the pause is safe.
- Still alive, idle (only wait loops, no CPU): node acp run_S6_node.sh pid 413866 (parent of the collect; trains when the collect ends),
  gate_node_s6.sh pid 413867 (waits for S6/TRAINED); desktop unit stu-r6 (waits for S6/TRAINED). None can act while the collect is stopped.
- Stopped by me: desktop unit stu-s4padall (S4 + D 36,000 padall baseline; 2 of 6 parts done, kept; rerun skips them):
  `systemd-run --user --unit stu-s4padall --collect -p MemoryMax=2G bash <repo>/models/acp_depth/kit_S/s6/s4_padall_baseline.sh`.
- Continue: on node acp `kill -CONT 413880 416595 417617 417626 417671 417912 418059 418253 418323 418872 418970 419028 419363 419661
  419726 419777 420072` (or `pkill -CONT -f "collect.py --out .*data_s6r"`); the waiting chain then runs train -> package -> bundle -> gate
  unattended. Remaining time after resume: collect ~45-60 min, train ~62 min, package + A1 + bundle ~20 min, gate ~45 min.
- Restart instead (e.g. a new teacher pair): kill the collect + run_S6_node.sh + gate_node_s6.sh, edit student_S/round6R.pair, then
  `setsid nohup bash $K/s6/run_S6_node.sh > $R/S6_node.out 2>&1 < /dev/null &` and `setsid nohup bash $K/s6/gate_node_s6.sh ... &`
  (the partial data_s6r is moved to student_S/_trash automatically); restart stu-r6 on the desktop (its pair paths are R 36,750: edit IT/P/NP).

## HOW TO RESUME (S6, 2026-12-08 12:30 UTC; superseded by the PAUSED block above)
- Node acp (setsid, no tmux): run_S6_node.sh: collect data_s6r -> train S6 -> S6/TRAINED; status student_S/status_node6R.txt (PROGRESS line
  every minute), S6.FAILED on error. Restart: `setsid nohup bash $K/s6/run_S6_node.sh > $R/S6_node.out 2>&1 &` (a finished collect is skipped).
  gate_node_s6.sh waits for TRAINED, runs vary + pad in ~/x2p_eval/eval/out/nist_v4_app_20261206/S6_R36750_{vary,pad}; status
  student_S/S6_gate_node.txt, marker S6_GATE_NODE_DONE.
- Desktop unit stu-r6 (kit_S/s6/run_r6.sh): pull S6, package on node (pkg_S6_p36750), A1 parity, bundle
  ~/acp_deploy_bundles/student_S6_pair36750_<date>, copy to robot_bundles (md5), gate fixed + padall (CPU lock), wait node half, score_s6.sh
  -> ~/acp_local/student_S/S6/gate/gates_s6.md (copied to the bundle's reference/score_table.md). Status ~/acp_local/student_S/status_r6.txt;
  markers S6.{BUNDLE_DONE,GATE_DONE,DONE,FAILED}. Restart: `systemd-run --user --unit stu-r6 --collect -p MemoryMax=2G bash <repo>/models/acp_depth/kit_S/s6/run_r6.sh`.
- Expected (PT): collect ~05:30-05:50, train ~06:50, bundle ~07:15, gate ~08:00.

## HOW TO RESUME (S5, 2026-12-07 23:58 UTC)
- Node acp: tmux studS5 (kit_S/run_S5P_node.sh): collect data_s5p -> train S5 -> S5/TRAINED; log student_S/status_node5P.txt,
  S5.FAILED on error. Restart = same tmux command (a finished collect is skipped).
- Desktop: unit stu-r5P (kit_S/s5/run_r5p.sh): waits for S5/TRAINED, pulls to ~/acp_local/student_S/S5, gate_S.sh (pair copy
  ~/acp_robot_candidates/slab19P2b_038500), package on node (pkg_S5_p38500), A1 parity v4, bundle
  ~/acp_deploy_bundles/student_S5_pair38500_<date>, copy to robot_bundles, then stepdown checks; log status_r5P.txt, markers
  S5P.{GATE_DONE,BUNDLE_DONE,DONE,FAILED}. Teacher baseline (coordinator 01:25 UTC): the eval agent's P2b 38,500 NIST 150 on teacher maps
  (node acp x2p_eval/eval/out/p2_nist150, 126/150 = 44/45/37) copied to ~/acp_local/student_S/teacher_38500 (my partial desktop rerun stopped,
  moved to student_S/_trash/teacher_38500_partial_desktop).
- 01:18 UTC data_s5p DONE (906 episodes, 1.54 GB, 5 courses failed: 3 realism refusals, 2 runs); training S5 started 01:18 UTC.

## HOW TO RESUME
- State 2026-12-07 13:00 UTC: nothing of this track runs on a GPU. Running: nist-pad-sim (S2 + 35,750 bundle), stu-diskguard
  (idle guard, harmless; stop with `systemctl --user stop stu-diskguard`). acp2 belongs to slab19W. Nothing committed.
- Best student: S2 (+ 35,750): 120/150, toe 7.8 %. Bundles: ~/acp_deploy_bundles/student_S2_pair35750_20261207 (in the sim),
  student_S2_pair32500_20261207. Gates per student: ~/acp_local/student_S/S<k>/gate/gates.md.
- Open: G3 rest not run for any student (slab / block-step test, garage stairs route, extended_v5 routes 161 + 144); round 5
  resume; the toe rule G5 (0 % target) needs the policy-side change of plan 40(b).
- Chain: `systemctl --user status stu-chain`; `tail ~/acp_local/student_S/status.txt`; FAILED / DONE files there; STOP file stops it
  between steps. Restart = same command (finished collects / trained rounds are skipped):
  `systemd-run --user --unit stu-chain --collect -p MemoryMax=2G bash <repo>/models/acp_depth/kit_S/run_S.sh`
- Gates: `~/acp_local/student_S/S<k>/gate/{STATUS,gates.md,VERDICT}`; teacher runs cached in ~/acp_local/student_S/teacher_<it>.
- Pair per round: ~/acp_local/student_S/round_<k>.pair (+ round_<k>_t6.txt).
- Round 2: acp2 `tmux attach -t studS2`, `tail /mnt/filesystem-g4/tracks/acp/students/student_S/status_node.txt`; desktop
  `systemctl --user status stu-r2`, `tail ~/acp_local/student_S/status_r2.txt`. Restart: node `bash kit_S/run_S2_node.sh` (skips the
  finished collect), desktop `systemd-run --user --unit stu-r2 --collect -p MemoryMax=2G bash <repo>/models/acp_depth/kit_S/run_r2.sh`.
- Disk guard: `systemctl --user status stu-diskguard`; a frozen chain shows "DISK GUARD ... paused" in status.txt.
