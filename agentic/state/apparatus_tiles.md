# Apparatus goal tiles (helper phase, 2026-12-03)

Detail: `docs/findings/APPARATUS_TILES_20261203.md`. Build phase done; no training started; nothing committed.

## HOW TO RESUME
- Rebuild b done 2026-12-03 ~19:50 UTC (fixes 1 and 2 of the first build; details in docs/findings/APPARATUS_TILES_20261203.md,
  "Rebuild b"). Local output (git-ignored): `eval/out/app_tiles/build/` (goal_tiles_v5zb_app.json, both hmaps, build_report.json,
  counts.json, audit.json, routes_ext_app_{ours,nist}.png, sheet_*.png, review.html). Inputs: `eval/out/app_tiles/src/`.
- On node acp (`$T`): new `$T/data/goals/goal_tiles_v5zb_app.json`, `$T/data/clips/hmap_ext_v5zb_app_{,phys_}40mm.npz` (sha 36bafe87 /
  883c7741 / c9ac1378, = `eval/tools/app_tiles_manifest.json`); first build kept beside them as `*.prev_20261203a`. Cfg unchanged.
- Results: ours 124 routes, NIST 131. 4x4 crossing legs ours 125 (was 5; front 32, back 93; +x 77 / -x 48; 63-84 deg), NIST 182.
  Shortest gamepad route 4.02 m ours / 4.06 m NIST. Solid audit 0/0/0; check_routes re-run 0 blocked on all 255 routes.
- Realism gate: PASSED (EXIT 0, 2026-12-03 20:46 UTC, `$T/dev/app_tiles_gate/gate.log`; runs from the dev copy `$T/dev/app_tiles_gate/code`,
  C_amp snapshot untouched). Fixes: audit_objects.py accepts ext_app_ours / ext_app_nist only on a clean audit_app_tiles.py stamp for
  the current goal content + file shas (`$T/data/goals/goal_tiles_v5zb_app.json.app_solid_audit.json`; regression
  `eval/tools/audit_app_tiles_test.py BUILD_DIR` PASS); `"boxes": []` on every apparatus tile (seen_phys KeyError; solids stay in
  tile_walls, which seen_phys reads). Goal now sha 4f34ea53 (was 36bafe87, kept as *.prev_20261203b). Per stage and the apparatus-only
  seen_phys numbers: docs/findings/APPARATUS_TILES_20261203.md, "Gate fix". After any goal change: re-run audit_app_tiles.py, upload goal
  + stamp, move `$T/data/goals/goal_tiles_v5zb_app.json.{objaudit,seenaudit}_*` away, re-run
  `ssh <node> "systemd-run --user --collect -p WorkingDirectory=$T/dev/app_tiles_gate bash -c 'echo RUNNING > STATUS; bash run.sh; tail -1 gate.log > STATUS'"` (~25 min CPU).
- Note: the fine-tune code snapshot must contain the new tools/audit_objects.py (the C_amp snapshot has the old one and refuses).
- Rebuild: `python3 eval/tools/build_app_tiles.py eval/out/app_tiles/build eval/out/app_tiles/src` (~6 min CPU, seed 20261203), then
  preview_app_tiles.py and audit_app_tiles.py on the build dir, scp the three files up, update the manifest.
- 2026-12-03 22:00 UTC: **wall_slots 768** (the trainer refused 512: apparatus tiles hold up to 765 solids, all within 2 m of their routes; the 1 m
  audit rule had passed them). audit_app_tiles.py now uses APP_WALL_SLOTS (default 768) and counts tiles that exceed it. The re-run stamp is clean (0/0/0/0), goal 4f34ea53.
  The new stamp is on the node; the old one is kept as *.prev_ws512. The node data cfg has wall_slots 768 (*.prev_ws512 kept). Open item (c) is done: the EVAL.md note is applied.
- 2026-12-03: fine-tune C_app_1gpu runs on acp3 from C_tg 35,250 (apparatus 28.6 % of goal envs). See agentic/state/acp3.md, "Run C_app".
- **2026-12-04 wedge-slab fix** (docs/findings/APPARATUS_TILES_20261203.md, "Wedge slabs in the planner's map"): the scan raster took a tilted
  box's highest corner over its whole footprint, so the ramps were flat slabs in the map only. Now scan = max(physics raster, exact box tops).
  `python3 eval/tools/build_app_tiles.py eval/out/app_tiles/build --maps-only` (scan only; goal, routes, physics unchanged). Scan sha 883c7741 ->
  93633c2b (old `*.prev_20261204` locally and on the node); goal 4f34ea53. Sloped cells over 3 cm, map vs physics: nist 198 -> 0, ours 45 -> 0;
  map vs design: nist 217 -> 23 (physics lips of the eval's solid build), ours 46 -> 1.
- **Slope check** is part of audit_app_tiles.py (needs build_report.json and the scan raster in BUILD_DIR) and of the stamp; tools/audit_objects.py
  refuses a stamp without it. Limits: map vs physics 0.1 % of sloped cells over 3 cm, map vs design 1 %. Regular families: `python3
  eval/tools/slope_check.py regular BUILD_DIR <terrain-park>/terrains OUT.json` (wedges 0.12 %, wedge_field 0.54 %, slopes 0.33 % map vs
  physics, thin seam lines, no slabs; not changed). Plots: `python3 eval/tools/plot_app_slopes.py BUILD_DIR OUT_DIR`.
- Gate after the fix: PASSED (EXIT 0, 2026-12-04 01:58 UTC, CPU, nice 19) (`$T/dev/app_tiles_gate/gate.log`; rerun: the systemd-run line above, CPU only, nice 19).
- **Apparatus run paused (user, 2026-12-04 ~01:35 UTC: main run first).** C_app_1gpu (35,250 -> 36,180) trained on the slab map: not to be
  resumed, kept for comparison. **C_app2_1gpu is prepared, not launched**: `$T/runs/C_app2_1gpu` (code = C_app code + the 2026-12-04
  tools/audit_objects.py; flags_C_app2.env = C_app flags, `build/env_diff_vs_C_app.txt` shows only ACP_POOL_WALKLOG / ACP_POOL_PROBE_DIR).
  To launch when the GPU of the node is free: `ssh <node> "bash $T/runs/C_app2_1gpu/launch_capp2.sh"` with the node login's HOME. It
  refuses unless dev/app_tiles_gate passed, the scan raster is 93633c2b, no acp.train is alive and the GPU is free; it copies C_tg
  ckpt_035250 (b3dc558993ef), END 40000, tmux C_app2_train / _export / _watch / _gait100; the run's own realism gate runs first (about 30 min).
  Remove `NOT_LAUNCHED.txt` (coordinator's marker) when launching. `chain_capp2.sh` (wait for the gate, then launch) is not running.
- **To add the fixed tiles to another run:** data cfg `$T/data/cfg/ft_s3_df_v5zb_app.json` (copy it into the run's cfg/; it names goal file
  `data/goals/goal_tiles_v5zb_app.json`, sha 4f34ea53, scan `hmap_ext_v5zb_app_40mm.npz` 93633c2b, physics `hmap_ext_v5zb_app_phys_40mm.npz`
  c9ac1378, **wall_slots 768**, about 32.8 GB GPU memory at 12,000 envs); add `ext_app_ours:W,ext_app_nist:W` to ACP_GOAL_FAM_W (C_app: the 20
  v5zb families at 2 each, the two apparatus families at 8 each = 28.6 % of goal envs); the run's code must have the 2026-12-04
  `tools/audit_objects.py` (copy from `$T/dev/app_tiles_gate/code/tools/`), or the gate refuses the apparatus families; the stamp
  `goal_tiles_v5zb_app.json.app_solid_audit.json` must stay beside the goal file. The clip label cache is not affected (no clips on the apparatus rows).
- Open (a and c done 2026-12-03): (a) fine-tune snapshot needs the new audit_objects.py; (b) moving-carrot goal mode for tread weave (user decision); (c) EVAL.md note
  drafted in the findings doc ("Proposed EVAL.md note"), not applied; (d) ours back-4x4 crossings are all about 63 deg (door frame
  limits the angle); square crossings only on the front 4x4.
- Next: fine-tune launch brief with `--data $T/data/cfg/ft_s3_df_v5zb_app.json` and `ACP_GOAL_FAM_W=...,ext_app_ours:W,ext_app_nist:W`,
  (gate passed 2026-12-03).

## Ramp-stand routes (2026-12-04) - HOW TO RESUME
Detail: `docs/findings/RAMP_STAND_ROUTES_20261204.md`. Data and tests only; no training started; nothing committed; the move script
and M_main were not touched.
- New goal file `$T/data/goals/goal_tiles_v5zb_app_rs.json` (sha 98fed146; 7,388 routes = goal_tiles_v5zb_app.json + 970), its stamp
  `...json.app_solid_audit.json` and `...json.build_report.json`; cfg `$T/data/cfg/ft_s3_df_v5zb_app_rs.json` (only `goal_tiles.file`
  differs from ft_s3_df_v5zb_app.json). Rasters unchanged (scan 93633c2b, physics c9ac1378). Old files untouched.
- 970 routes, 1,089 stops of 3 s on 5-15.5 deg: new families `ext_rs_wedges` 533 (wedge field 416, wedges 117) and `ext_rs_slopes` 403
  (84 multi-stop, of them driveway 31 up + 33 down); `info.kind = ramp_stand` routes inside ext_app_ours 18 and ext_app_nist 16.
  Curb 0.3-1.0 m behind an uphill-facing stop: 157. A 3 s hold = three station waypoints in a row (env: 1 s inside the 0.2 m disc each).
- Checks: solid audit 0 / 0 / 0, slope check unchanged, whole-route step rule clean (worst 0.231 m), apparatus routes pass
  build_app_tiles.final_check + held-out rule, MuJoCo ray check 1,089 / 1,089 stops, robot-placed sample 38 / 38.
- Station time on slopes (main weights 2 / 8): 5.8 % before; 13.9 % with `ext_rs_slopes:1,ext_rs_wedges:1` (ramp-stand = 6.7 % of goal
  envs); 17.9 % at weight 2 (9.8 %).
- **Realism gate**: started 2026-12-04 11:56 UTC on the node's CPU (nice 19), `$T/dev/ramp_stand_gate` (run.sh = the app_tiles_gate
  run.sh with the new cfg and the two new families at weight 1; code = `$T/dev/app_tiles_gate/code`). Result: `STATUS` there
  (RUNNING, then the last line of gate.log; EXIT 0 = passed), about 25-30 min. Read it before using the cfg. Re-run:
  `ssh <node> "systemd-run --user --collect -p WorkingDirectory=$T/dev/ramp_stand_gate bash -c 'echo RUNNING > STATUS; bash run.sh; tail -1 gate.log > STATUS'"`.
- Rebuild (local, CPU, about 9 min, seed 20261204): `bash eval/out/ramp_stand/pipeline.sh` (build -> audit + stamp -> ray check of every
  stop -> robot sample -> previews -> stats; PIPE_DONE / PIPE_FAILED in eval/out/ramp_stand). Then scp the goal file, stamp and report to
  `$T/data/goals/`, move `goal_tiles_v5zb_app_rs.json.{objaudit,seenaudit}_*` away and re-run the gate.
- To put it in a run: `--data` the new cfg and append `,ext_rs_slopes:1,ext_rs_wedges:1` to ACP_GOAL_FAM_W. Before a launch check:
  ACP_GOAL_T_FAMS covers the new families (multi-stop routes need more than 15 s); ACP_GOAL_TURN_REPEAT is 1 (every 3 s hold reads as
  a turn route); the label cache under the new cfg name; the reward table (stand at the stop vs slide off) per the track rule.
- Open: render of the main run's newest pair on a wedge-field and a driveway route (no harness course for a goal tile of this file
  yet); a driveway-into-curb scene needs new solids; 3 of 10 driveway tiles gave no multi-stop route; pad-route stops on ext_slopes
  fall on a slope about half the time (52 % of route length), still not logged; pad code unchanged.

## In the main run since 2026-12-04 15:26 UTC (HOW TO RESUME)
- The apparatus tiles and the ramp-stand routes train in `$B/runs/M_main_1gpu` (acp2, from T_anchor 33,376; cfg ft_s3_df_v5zb_app_rs.json;
  ext_app_ours / ext_app_nist at 8 = 26.7 % of goal envs, ext_rs_slopes / ext_rs_wedges at 2 = 6.7 %, the 20 families at 2 = 3.33 % each;
  ramp-stand routes in total 10.2 %). Realism gate ok in the run (15:27:50 UTC).
- The four checks asked for the ramp routes: ACP_GOAL_T_FAMS = all (episodes 15.0-39.3 s); ACP_GOAL_TURN_REPEAT is 4 in the main recipe, kept
  (the ramp-stand families are all hold routes, so only the 34 routes inside the apparatus families gain: 10.2 % vs 9.8 %); label cache rebuilt
  under the new cfg name (the app cfg's cache has another frame count); reward per second: hold 59.3, slide 24.9, creep 49.4, dither 48.8.
- Detail, evals and how to read the run: the last HOW TO RESUME block of `agentic/state/acp8.md`; ledger row 2026-12-04 15:26 UTC.

