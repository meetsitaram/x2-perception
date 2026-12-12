# Waist camera mount for the AgiBot X2 Ultra (on the robot)

Holds the Intel RealSense D435 that ACP's depth student reads: on the front of the waist ring, on the wall between its two
vent windows, 65 deg below horizontal. Three printed parts (a body and two jaws whose fingers go into the vent windows), 4 M3
screws into heat-set inserts. No tape, no drilling. On the robot since 2026-12-08; it walked the NIST challenge on 2026-12-09.

![mount](waist_mount_cad_v2.png)

## Camera pose

| | |
|---|---|
| Frame | waist_yaw_link (x forward, y left, z up): turns with the waist yaw joint; origin 67.1 mm above the pelvis origin |
| Optical axis | 65 deg below horizontal |
| Depth origin (left imager) | 88.4, +22.0, +18.06 mm in waist_yaw_link; 88.4, +22.0, +85.16 mm in the pelvis frame at zero yaw (`waist_mount_summary_v2.json`; `deploy/acp/acp_deploy/core.py` uses it to 0.1 mm) |
| Measured on the robot (2026-12-08, `calib_waist.py`) | pitch 0.0, roll -1.0 deg against the trained pose: run the node with `--cam-pitch 0.0 --cam-roll -1.0`. Re-run the calibration after refitting the mount or a hard fall (`docs/findings/WAIST_CAMERA_MISALIGNMENT_20261208.md`) |

## Design

Why this shape (user, 2026-12-05): "the side holding parts we have right now have enough gap on top and bottom, may be
1 or 2mm enough to cause the wiggle"; "those teeth are weak as well. we need to make them more wider"; "make the tooth as separate
on both sides instead of one". A wiggling camera tilts the depth map's floor and moves the step reading by about 1.5 cm, so the
fingers fill the vent window's height and the teeth are separate, replaceable jaws.

What the robot model shows (fine ray scan of the waist_yaw_link mesh; `ring_map.npz` is too coarse and read 12.5 mm): each vent is
a window **13.0 mm tall** (z 29.6 .. 42.6 mm) in a skin about 2.5 mm thick, with a taller cavity behind it down to the fins
(r 48.1 mm). The window's near wall is at 23.4 deg (left) / 23.65 deg (right); its corners are rounded (about 4 mm).

| | |
|---|---|
| Parts | body (seat + saddle, no teeth) + left jaw + right jaw (mirror images), 2 x M3 x 8 each into heat-set inserts in the body: a broken tooth means reprinting one 10.3 cm3 jaw |
| Finger width | **17.0 mm**, the same along its length (first draft 8.75 mm) |
| Finger depth (tip) | r 49.5 (14.2 mm from the root): 1.4 mm off the fins, at least 1.3 mm from every cavity wall (ray check) |
| Finger height | `SLOT_H - 0.2` = 12.9 mm with the measured `SLOT_H` 13.1 (one constant at the top of the script) |
| Crush ribs | 6 per face (2.2 mm apart), top and bottom, 0.45 mm high, 1.0 mm base, 0.3 mm crest, along the insertion direction where the finger meets the skin: +0.35 mm interference per side |
| Root | 1.5 mm fillet (top, bottom, outer side; the wall side is flush) |
| Section (no ribs, no fillet) | 210 mm2; bending strength in the table below |
| Vent window left open | 46.8 % left / 46.3 % right (user: "we need wider more than deeper": the widest finger that leaves about 45 % open) |
| Clamp | screws pull straight into the window's near wall: the finger's flat face presses on it; the wall's reaction pulls the mount back onto the ring (the dovetail, kept) |
| Tooth in print | each jaw prints lying on the finger's wall face: the tooth's bending stress runs along the layers (0 deg); no support |
| Camera pose | seat, pocket and camera from `build_waist_mount.py`; the build asserts 0.04 mm to the deployed pose |

Width against airflow (window 32.8 mm wide; open share of each window seen at the skin, robot model; bending = section modulus against the first, 4.6 mm finger):

| Finger width | Window open | Section | Bending, vertical / sideways load |
|---|---|---|---|
| 8.75 mm (first draft) | 73.5 % | 103 mm2 | x2.3 / x3.6 |
| 14 mm | 56 % | 171 mm2 | x4.0 / x9.8 |
| 16 mm | 50 % | 197 mm2 | x4.6 / x13.0 |
| **17 mm (built)** | **46.5 %** | **210 mm2** | **x4.9 / x14.8** |
| 18 mm | 43 % | 222 mm2 | x5.3 / x16.7 |

Rebuild at another width with `FINGER_W=<mm> python build_waist_mount_v2.py` (ribs, jaw thickness follow).

Not added: a vertical preload screw or wedge. The ribs give the preload once `SLOT_H` is the measured height; a screw would have to
bear on a 2.5 mm skin edge. If the jaws still move, rebuild with `SLOT_H` 0.1 mm larger.

### Measurements (the user, 2026-12-05)

The window measured 13.1 mm tall and 32.8 mm wide (calipers); built with `SLOT_H` 13.1. Optional, for print shrink: if a printed
finger (drawn 12.9 mm) measures 12.9 - d, rebuild with `SLOT_H` 13.1 + d.

### Files to print

| File | Part | Size (mm) | Volume | Orientation (as exported) | Support |
|---|---|---|---|---|---|
| `waist_mount_body_v2_print.stl` / `.3mf` | body: camera seat and saddle, 4 insert holes | 35.6 x 66.0 x 26.0 | 23.6 cm3 | upside down, flat top on the bed (19.5 cm2) | none expected: 1.3 cm2 faces down, all ceilings of the horizontal insert holes and the camera-screw head bores |
| `waist_mount_jaw_left_v2_print.stl` / `.3mf` | left jaw | 26.0 x 33.0 x 18.8 | 10.3 cm3 | on the finger's wall face (4.7 cm2 on the bed) | none (0 cm2 faces down) |
| `waist_mount_jaw_right_v2_print.stl` / `.3mf` | right jaw (mirror of the left; print both files, do not mirror in the slicer) | 26.0 x 33.0 x 18.8 | 10.3 cm3 | on the finger's wall face | none |

All three: 44.2 cm3, about 55 g of solid PLA. The assembly is 101 mm across the jaws' outer faces (camera: 90 mm). `*_ascii.stl` are the same parts as text STL. `*_v2_robot_frame.stl` are for renders
and checks only. Print checks (`print_check_v2.py`, PASS): walls under 1.6 mm on 0.05 % of the body's surface away from edges, none on the
jaws (the ribs are thinner by design); plastic round the inserts 1.65 to 3.28 mm (target 1.5), round the camera screws 2.9 / 6.6 mm and
under the jaw screw heads 3.3 / 4.0 mm (target 2.4). The jaw screw counterbore is 15.5 mm deep: use a long hex key.

### Screws and inserts

- 2 x M3 x 8 socket head through the seat into the D435's back (holes 45 mm apart), 5.5 mm of plastic under each head.
- 4 x M3 heat-set inserts (M3 x 5.7 x 4.6, hole 4.0 x 6.5 mm) in the body's two flanks, 2 per side.
- 4 x M3 x 8 socket head, 2 per jaw, through a 3.5 mm clearance hole (3.0 mm of jaw under the head, one slot-shaped counterbore for
  both heads) across the 1.2 mm gap into the inserts: 3.8 mm of thread engagement. Two per jaw so the body cannot pivot on a jaw.

### Fitting order

1. Press the 4 inserts into the body's flanks (soldering iron).
2. Screw the camera to the body (2 x M3 x 8); they cannot be reached later.
3. Push each jaw's finger into its vent window, flat face against the window's near wall (the one towards the robot's centre),
   straight in along that wall. The ribs press in tight; the jaws stay in place by themselves.
4. Slide the body with the camera straight back onto the wall between the windows, its flanks between the two jaws.
   (The jaws cannot go in after the body: the camera is in their path. Checked in CAD.)
5. Drive the two M3 x 8 on each side, alternating, until snug. To remove: the reverse.

### Checks done (CAD and model only)

- Ring: 0.20 mm smallest gap to the ring surface outside the windows (all three parts); inside the windows no finger point outside
  the scanned window of the robot model (13.0 mm; the finger is 12.9 for the measured 13.1, so 0.05 mm per side in the model and
  0.1 on the robot), in the rounded corners too. Behind the skin: at least 1.33 / 1.42 mm (left / right) from the finger to the
  cavity's walls, roof and fins.
- Field of view: none of 1,395 rays over the 87 x 58 deg depth view hits the mount (`waist_fov_view_v2.png`).
- Screw access: the jaw screws' drivers run along the ring's tangent, nothing in the way (`eval_fit_v2.json`).
- Motion clearance (`eval_fit.py`, 27,352 frames of `x2_loco_flat_test.pkl` + `x2_hard300v3.pkl`): the jaws are touched by a hand in
  0.14 / 0.15 % of frames, the body and camera in 0.95 / 0.99 %; all of it hands crossing the
  waist in dance clips. `waist_fov_view_v2.png` prints "legs 0 mm": a false reading of MuJoCo's mesh distance (its witness points
  are 60 mm apart); the hulls are at least 61 mm apart in that pose (waist yaw -0.6 rad, legs straight).

Build and checks:
`PYTHONPATH=<manifold3d, trimesh> [SLOT_H=13.0] python build_waist_mount_v2.py` (STLs, `waist_mount_summary_v2.json`, with the
robot model also the exact window check and open fraction); `python export_print_formats.py body_v2 jaw_left_v2 jaw_right_v2`;
`python print_check_v2.py`; `MUJOCO_GL=egl python render_cad_v2.py`; `python render_waist_fov.py`;
`python eval_fit.py CLIPS.pkl ...`.

## Other files

- `build_waist_mount.py`: the camera seat, pocket, saddle and pose that `build_waist_mount_v2.py` imports, and
  `waist_mount_summary.json` (the same pose). Run only `build_waist_mount_v2.py`.
- `print_check.py`: the print rules `print_check_v2.py` uses.
- `measure_ring.py` (`ring_map.npz`): the waist ring's surface from the robot model.
- Camera checks on the real robot: `box_check.py`, `measure_block.py`, `sim_vs_real_objects.py`; coverage in sim:
  `eval_coverage.py`, `eval_feet_view.py`. Chest vs waist camera: `docs/findings/camera_mount_comparison/`.
- `d435_envelope_robot_frame.stl`: the camera's outline at its pose, for renders.
