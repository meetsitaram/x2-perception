# Hiking deploy — status / how to resume (2026-11-15, afternoon)

## 2026-12-05 evening (PT): why the gamepad sim stumbles on the garage stair (docs/FINDINGS.md, same date; eval/out/pad_replay_20261205/)
- Cause 1, the sim model: the bridge scene keeps the pelvis - hip_roll_link hull contact the eval excludes (real parts never touch,
  user test 2026-11-12). In the eval harness the user's straight-climb sticks give 1.00 steps per tread, 0 re-steps for every model;
  with that contact on, the teacher gets 1.31-1.50 steps per tread, 3-4 re-steps, lateral p95 0.27-0.30 m/s (trail 172539: 1.12, 2,
  0.51). Fix prepared, not applied (live sim is the user's): scenes/park_all/scene.xml.hipfix (+2 excludes); swap at the next
  restart: mv scene.xml scene.xml.orig_hip && mv scene.xml.hipfix scene.xml, then re-drive the garage.
- Cause 2, pad goals on stairs: the eval's pad driver fails the up-turn-down route 0/5 for every model (falls descending after the top
  turn) where the waypoint goal passes 5/5; the user's turn-stick pushes while climbing degrade even the teacher. Training's pad routes
  never put turns at landings / top edges (mismatch list in FINDINGS). Until a model trains them: on stairs drive straight, turn only on
  the landing / top with the forward stick released, and release forward early before the top (pad.py ramps keep walking ~1 s).
- Tool: eval/tools/stair_quality.py (eval trajectories and trails; thresholds docs/EVAL.md). Replay harness: eval/out/pad_replay_20261205/tools/replay.py.

Work lives in the worktree `.claude/worktrees/funny-edison-4f12a2` (user: "lets work here"), uncommitted. The main checkout
still holds the morning's copies of hiking_deploy/ and tests/ (superseded; the model in its deploy/hiking/models is symlinked here).

## Run it
```
deploy/hiking/sim/run_sim.sh --scene park --pad gamepad      # or --pad keyboard (pygame window), --pad script:FILE, --no-viewer
deploy/hiking/sim/run_sim.sh --stop
```
Pad (SONIC's layout, user 2026-11-15): hold L1+L2+R1+R2 ~3 s then Y = stand (2.5 s ramp, then the policy holds it); hold L2
+ left stick = walk, right stick X = turn, release L2 = stop; L1/R1 speed -/+ 0.1 (starts 0.5); e-stop A+X + pump both
triggers. Xbox Series X pad works. `--pad keyboard` = keys in the launching terminal (Enter stand, arrows, Space stop).
The viewer shows the node state + next step top left; it takes no keys (its key callbacks arrive late and in bursts). Logs: deploy/hiking/logs/latest/{bridge,depth,deploy,viewer,pad}.log, pose.csv (ground truth),
summary.txt (script runs: per segment distance, speed, yaw rate).

## Pipeline (lightweight, user 2026-11-15: pad -> model -> robot msg queues; no teleop/replay)
One gr00t-x2sim container (host net, ROS_DOMAIN_ID 73 loopback):
- gwbc-x2 bridge, run unchanged via `sim/bridge_run.py` (run-time use; fixes its torso gyro to the body frame, mjOBJ_XBODY);
  `--imu-from torso` (as the robot), band at standing height (`--band-length -0.313`, pelvis 0.687 m), released 4.5 s after
  the first command.
- `sim/depth_pub.py`: mirrors the bridge state (ZMQ robot_pose + joint states) and ray-casts the trained chest depth,
  /x2_hiking/chest_depth 32FC1 64 x 36 raw metres at 50 Hz (5-8 ms per frame).
- `hiking_deploy/node.py`: WAIT -Y-> RAMP -> STAND (policy, zero cmd) -Y-> WALK; DAMP; SAFE (tilt > 60 deg, stale joint/IMU
  > 0.1 s, e-stop). Policy step 0.8 ms p50 / 1.5 ms p99. Writer timer 500 Hz in its own callback group.
- `sim/mirror_view.py`: viewer in its own process (the bridge's --viewer halved the sim speed on the park).
Host: `hiking_deploy/pad.py` (pygame; gwbc .venv python) -> UDP JSON :5690; `sim/pose_log.py` (ground truth).
onnxruntime for the image's python 3.10: `~/.cache/x2-hiking-pydeps` (pip --target, 1.20.1).

## Scenes (`sim/make_scene.py`, built in the container on first use, cached in sim/scenes/, git-ignored)
Robot = gwbc's x2_ultra.xml (motor actuators kept for the bridge; soles as the eval). Terrain from this repo's eval course
builders + `~/Projects/terrain-park` (cloned 2026-11-15, public). `park`: three 40 m lanes from a flat spawn tile, 8 m tiles
edge to edge; y=0: Hiking types row 2 slope_up, stairs_up, platform_up, gap; y=+8: boxes, small_boxes, rough, stairs_down;
y=-8: ext single 4x4, wedges, stairs up, our apparatus. Height field in 2 m chunks (one big field cost 80-230 ms per depth
frame). Also `flat` and any course name (hik_<type>_L<row>, ext_*, apparatus:eval).

### park_all: captured garage and home stairs lane (2026-12-05)
- User (2026-12-05 ~12:10 am PT): "add the captured garage and home stairs to the gamepad sim map" (to drive the main run's newest
  checkpoint there before the real stairs). make_scene.py takes tiles from terrain-park `extended_v5_train` with the course
  prefix `tp_train:<type>:<level>:<kind>` (dir: `PA_TERRAIN_V5_TRAIN`, else `extended_v5_train` beside `PA_TERRAIN_V4K`).
- New lane y = 56 m (tiles y 52..60), x from 4 m, 8 m tiles: garage real_size_wall x 4..12, garage real_size_rails_only x 12..20,
  home real_size_wall x 20..28, home real_size_rails_only x 28..36. Garage: rise 0.18 / run 0.31, 9 risers a flight, landing
  1.62 m, top 3.24 m; home: rise 0.18 / run 0.27, 7 risers, landing 1.26 m, top 2.52 m; both U-turn left, first flight +x.
  The other lanes keep their places (canvas grows in +y only; x0 / y0 unchanged).
- Named spawns (scene.json `spawns`, at the tile's own start = the foot of the first flight, facing +x): `garage_wall_foot`
  (5.75, 55.30), `garage_rails_foot` (13.75, 55.30), `home_wall_foot` (22.18, 55.40), `home_rails_foot` (30.18, 55.40).
  spawn_page.py: "Named spot..." list + green dots on the map; run_sim.sh: `BRIDGE_SPAWN=garage_wall_foot` (a name is looked up).
- Geometry and looks as the tiles: every box solid as in the training (stairs, nosing strips, walls, posts, rails, guard panels);
  handrails / bars with box_shape 1 are MuJoCo cylinders along the box's own x (half length half[0], radius half[1], as
  eval/x2.py since 2026-12-05; the old disc-box path about z was wrong but no extended_v5 tile had fixed cylinders);
  `appearance_only_labels` (garage pickets, home bars) drawn only, their `collision_surface_label` panel collides (faint, as the
  tiles say); the `floor:*` slab is the floor raster's material. Materials from extended_v5_train/materials.json (`tpt_*`):
  worn concrete with ochre nosing strips, sage-green steel, block wall (garage); oak treads / risers, white body and wall, black
  bars (home). Walls / stair bodies / risers use a cube texture tiled to scale (a 2D texture streaks on vertical box faces).
- Scene build (scenes/park_all; old scene kept as scenes/park_all_prev_20261205; built as the old one: PARK_ALL_APP=apparatus:eval,
  APPARATUS_MODEL=cad, PA_APPARATUS_DIR=models/acp_depth/runs/park_app): sim realism gate ok, 0 uncovered height-field steps,
  2027 source objects all with collision geoms and rotation (garage 298, home 173), 40 colliding handrail cylinders in the lane,
  0 last-resort cells in the lane; test_scene_gate.py 6 passed.
- Scripted pad walks (deploy sim stack in its own network namespace, M_main_036000 teacher + --truth-scans, route_pad.py from
  each named spawn up the first flight to the landing, turn, back down past the spawn): garage wall 4/4 in 26 s, garage rails
  4/4 in 25 s, home wall 4/4 in 21 s, home rails 4/4 in 21 s, no falls (pelvis up to 2.30 m garage, 1.93 m home).
  Logs and tools: deploy/hiking/logs/captured_stairs_20261205/ (walk.sh, all.sh, routes.py, lane_map.py, stills.py).
  Stills: deploy/hiking/sim/renders/captured_stairs_20261205/.
- Not done: the nosed_stairs training variant with side supports (12 guarded + 12 walled tiles of extended_v5_train
  nosed_stairs, `support` field) as two more lanes (`tp_train:nosed_stairs:<level>:<kind>` works; adds ~24 tiles to the scene);
  park_all_v1 / park_all_v2 get the lane on their next rebuild.

### park_all_v2: the eval's apparatus ours_v2 in the park (2026-12-03, not yet live)
- User (2026-12-03): "the spiky artifacts from height maps at station 3 are not fixed"; also stuck at station 4, and a grey copy of the
  stair flight beside the wooden treads. Cause: park_all's apparatus is `apparatus:eval` from `models/acp_depth/runs/park_app/eval`
  (the old CAD-export raster). Its post / bracket / panel tops under 0.5 m became grey concrete riser boxes (eval/solid_course.py),
  2-16 cm wide and up to 0.43 m tall, 0.5-1.0 m from stations 1-4 (52 thin ones over the apparatus), drawn and colliding beside the
  CAD meshes; on the stairs 5 such boxes sit 0.19 m over the CAD treads (the grey strip). Height field itself: 0 single-cell spikes.
- Fix (make_scene.py): every park's apparatus is `PARK_ALL_APP` (default `apparatus:ours_v2`, read from eval/data/apparatus whatever
  PA_APPARATUS_DIR says); a scene with ours_v2 forces APPARATUS_MODEL=eval (the park_app CAD is the other apparatus); ours_v2's deck
  pieces and solids are plywood (terrain-park texture), walls cedar. Scene names: park_all_v2 (always ours_v2), park_all_v1 (old).
  spawn_page.py labels the tile "APPARATUS (ours_v2)". The cached scenes/park_all is untouched (the running sim's files).
- Checks on scenes/park_all_v2: sim realism scene gate ok; apparatus height field max 0.19 m above the deck (was 1.12), 0 cells > 5 cm
  above all neighbours, 0 thin concrete boxes (was 52), stair + landing: 0 doubled treads (was 5). Stills, before | after:
  logs/stills_park_all_v2_20261203/*_before_after.png (st1-st5, stairs_top / from_below / from_landing; st6, st7 after only).
- Not the same apparatus: ours_v2 is the organisers' CAD (7 station regions, crossing ramps, no valve / button panels of ours).
- Restart (coordinator, on the user's go): `sed -i 's/--scene park_all /--scene park_all_v2 /; s/scene=park_all /scene=park_all_v2 /'
  logs/acp_pad_sim.sh && systemctl --user restart acp-pad-sim`; spawn page: run spawn_page.py with `--scene park_all_v2`.

## Milestones
- M0 (SONIC under the pad): still no gamepad on this PC. Superseded in practice by our own stack under the pad; needs a pad.
- M1 DONE: `tests/test_m1_parity.py` passes: obs and action error 0, pelvis gyro 4e-15, gravity 2e-15, depth 0 over 550
  closed-loop steps (waist up to 0.38 rad). The earlier failure was the test's (xmat one substep stale after mj_step).
- M2 partly: depth runs in the sim. Expected-depth check: ours vs expected_depth_hiking.npy differs (median 0.10 m, top rows
  1.75 vs 2.2 m) BUT my check put the pelvis upright; the expected image has soles flat (torso 7.4 deg back). Redo from the
  live stand (depth_pub output) before calling it.
- M3 partly (scripted pad): flat: stands, walks 0.48 m/s at 0.5, turns +1.08/-0.93 rad/s at +-0.8, stops, no SAFE trips.
  Park lane y=0: 18.4 m at 0.47 m/s through slope_up and down/up the stairs_up pit, pelvis 0.60-0.72 m above terrain, no
  falls. Still to do: 60 s stand, 0.3/0.8 m/s 20 m, scripted M3 suite, user drive with a pad.

## Findings
- Hiking's default pose does not stand under PD alone (fell forward 1 s after the band released). Nothing but the policy may
  hold the robot after the ramp, on the robot too (after MC hands over).
- The bridge's in-loop viewer runs the park at 0.56x real time; headless 1.00x. The deploy runs on wall clock, so a slow sim
  means a policy too fast for its physics. Keep the viewer out of the bridge.
- MuJoCo viewer hides geom groups 3-5 by default; the terrain (4) and walls (5) must be switched on.
- gwbc bridge torso gyro used mjOBJ_BODY (inertial frame) — patched at run time in bridge_run.py.
- Real IMU mounting vs torso_link frame still unverified (M5).

## Next
1. User drives the park (keyboard now; gamepad when plugged in). 2. M2 depth check from the live stand. 3. M3 scripted suite
(pad_scripts/), then M4 scenes (10 deg slope, single 4x4, latency/noise). 4. Show the diff for commit approval.

## Update 13:45 — floor start like the robot (user: "launch it right on the floor like we would launch on the robot")
- Bridge starts in gwbc's `stand_settled` init pose (MC-handover joint angles measured on the real X2, feet on the floor, no
  band) and holds it frozen until the first command (stands in for MC). `BRIDGE_START` env overrides.
- A 2.5 s PD ramp to Hiking's default pose fell over without the band (0.8 m forward, down). So the node now starts the
  policy straight from the measured pose on Y, targets blended in over 1 s (`--ramp-s 0` default, `--blend-s 1.0`). Same
  sequence planned for the robot after MC hands over (check in the gantry first, M5).
- Flat test: stands, walks 0.48 m/s at 0.5, stops, no SAFE. Open: 0.84 m of drift in the first 7 s of standing (settling
  steps after takeover) — measure and compare with the training's stand behaviour.
- `--stop` also stops the pad (PID file); a leftover pad from an earlier launch fought the next one.

## Update 14:30 — terrain park, reset, HUD, textures
- `--scene park` is now terrain-park's extended map (`extended_v4k`, what the policies trained on; user: "where is our extended
  home terrain ... are you even using the terrains from our terrain park?"): all nine types (single_beams, beam_fields, blocks,
  wedges, tight_spots, log_corridors, homes, street_front, stairs) along +x at levels 2 / 5 / 8 in lanes y = 0 / 8 / 16 (stairs
  straight / L / U), plus lane y = -8: Hiking paper types + our apparatus. Physics = floor raster + boxes/meshes not in the
  raster (README rule); raster props drawn visual-only by label (wood beams/treads/rails/furniture, plaster walls, concrete
  blocks, lawn, paving, red cars, rocks). The old layout is `--scene hiking_park`.
- Surfaces: grass / concrete / dirt / wood / plaster / asphalt / indoor floor generated (tileable noise), plywood from
  terrain-park. Floors are never wood (user: "everything is brown").
- Reset (sim): View/Back held 1 s -> node WAIT, then bridge_run puts the robot in the stand pose where it fell, on the nearest
  flat 0.5 m patch within 2.5 m, same heading, frozen until the next stand (user: "reset only where it falls").
- HUD: pad inputs (sticks, triggers, held buttons, vmax, ignition) bottom-left in the viewer; state + next step top-left.
- Camera follows the robot (mj_comPos in the mirror; the tracking camera uses subtree_com).

## Update 15:10 — apparatus physics, open door, viewer isolation
- Apparatus: the robot walked through drawn rails. The eval's wall boxes (`apparatus/ours/eval/cad_walls.json`, source
  loco-manip-apparatus `scene_x2_env_mobility.xml`) do not match terrain-park's CAD export `apparatus/ours/sim/apparatus.xml`:
  377 of 437 tall CAD parts had no wall box within 8 cm. In the sim the CAD model is now the apparatus physics (boxes,
  cylinders, spheres, group 5 so the depth sees them; meshes drawn only) and the eval walls are dropped on that tile.
  OPEN (for the eval owners, docs/FINDINGS.md): which of the two is the apparatus as built? If the CAD is, the apparatus
  eval's walls are stale.
- Door and both entrance gates drawn open at 90 deg (eval door open_deg 90; gates are not in the eval walls).
- Viewer in its own container (`x2hiking_view`, shares the stack's IPC for Fast DDS shared memory; reopens after a crash);
  a viewer crash took the whole stack down twice. `exits.log` records every process exit.
- Pad HUD drawn (pad_hud.py): rounded pad, sticks with lit direction triangles, triggers, L1/R1, ABXY, View, vmax, ignition.

## Update 2026-11-16 08:30 — RealSense on PC2 (M5 started, read-only so far)
- PC2 = `run@<PC2_IP>` on the lab Wi-Fi (its name is in the memory note, not here) (hostname `agi`, Orin NX, L4T R36.4.3 / JetPack 6.2; <PC2 internal IP> is its
  internal address). The back USB-C port is NOT on PC2 (3-minute USB watch: no change). The ports the user found (2 USB-A,
  2 USB-C) are: D435i (8086:0b3a) enumerates on PC2 behind its VIA USB-C hub, **but at USB 2 (480M)**: cable or seating.
- First frames grabbed via V4L2 (librealsense bypassed): depth Z16 /dev/video11 (640x480 @30 max on USB 2), color YUYV
  /dev/video15; garage roof at 2.5 m, 88% valid. Renders: sim/renders/pc2_d435_{color,depth}.png.
- librealsense on PC2: ros-humble-librealsense2 2.56.4 installed, but `rs-*` fail "bad optional access" (V4L backend vs the
  JetPack 6 kernel without the UVC patches). Fix = librealsense with the RSUSB backend (install: ask first). pyrealsense2 absent.
- PC1 (two internal addresses from PC2) not accessed: the session's permission guard blocked it; the user decides.

## HOW TO RESUME (2026-11-16)
- Sim: `deploy/hiking/sim/run_sim.sh --scene park --pad gamepad` (Xbox pad; `--depth flat` = fake flat-floor depth from IMU +
  joints, works in sim, paused by the user). Stop: `--stop`.
- Robot (user turned it off 08:35): the D435i port is the one the user found on PC2 (not the back USB-C).
  Next: 1) get it to USB 3 (seat / flip / other USB-C port / Intel cable; check `lsusb -t` shows 5000M);
  2) with approval: librealsense RSUSB build on PC2 (or V4L2 direct + nominal intrinsics);
  3) PC2 publisher: 848x480 (or 640x480 on USB 2) depth -> trained 64x36 z-depth on /x2_hiking/chest_depth;
  4) mount on the bracket, measure the pose; 5) node robot mode (EM/MC handover, 500 Hz writer timing on the Orin);
  6) IMU frame check standing; 7) gantry dry run. Sim M2-M4 suite still to run headless.
- Uncommitted: everything in deploy/hiking/ of this worktree + .gitignore (models symlink, sim/scenes). No commit without the
  user's approval of the diff.

## Update 2026-11-16 — live chest depth (camera on the chest, PC2 USB-C)
- `deploy/hiking/tools/d435_live.py`: live D435 depth on this PC via ssh + v4l2-ctl (no install on PC2; frames via a FIFO:
  v4l2-ctl prints progress on stdout). 15 fps at 640x480 (still USB 2). Floor ahead reads 1.08 m (bracket design: camera
  1.09 m above the floor), the toes in view as in training, 90% valid.
- Finding: whole policy cells (64x36 min-pooled) that are all stereo holes (toes inside the ~0.3 m min range, occlusion
  shadows beside the feet) became "far" (3 m, the training rule for no return) right at the toes. `fill_holes` (min of finite
  8-neighbours, up to 3 cells) removes them; large no-return areas stay far. To carry into the PC2 publisher; test the
  policy's sensitivity with / without it in M4 (holes + noise).
- Open: 640x480 is narrower than the trained 87 deg (use 640x360 on USB 2 or 848x480 on USB 3); nominal intrinsics only.

## Update 2026-11-16 — chest camera mount calibration (capture logs/d435/cal_1116_0737, robot in MC stand, 4x4 at ~0.305 m)
- Leg calibration (`tools/calib_legs.py`, user: "use the leg positions to calibrate first"): the robot's own legs/feet in the
  real depth vs the sim robot in the measured pose (joint states + torso IMU). Best fit: the camera **8.25 deg further down**
  than the trained mount (69.8 vs 61.6 deg from the torso) and **rolled -3.5 deg**; IoU 0.67 (trained mount 0.07), clear peak.
- Consistent in direction with the floor-plane fit (+12.6 deg, sensitive to the nominal FOV) and the 4x4 rows (~+7 deg).
  Camera height 1.05 m (trained pose 1.085 m). Intrinsics still nominal (87 x 58): librealsense calibration will refine.
- Tools: `tools/compare_mount.py` (plane + rows; fixed an 80 GB full SVD that froze the desktop: run capped, ulimit -v 6 GB),
  `tools/calib_legs.py`.
- Next: check how the bracket sits; shim or reprint ~8 deg shallower and fix the roll; re-run calib_legs (1 min, robot still).
- 2026-12-05 ~5:17 pm PT: sim camera on the GPU (25 Hz); viewer: R1 + right stick sets a camera angle that the chase keeps; walls between camera and robot fade (mirror_view.py). Sim restarted with C39 + 39,000 at garage_wall_foot.
