# Waist-ring depth-camera mount for the AgiBot X2 Ultra

**Current design: v2 (2026-12-05), below. Built with the measured window: SLOT_H 13.1 mm (user, calipers: 13.1 tall, 32.8 wide; the robot model reads 13.0 tall, about 32.6 wide at the skin), finger 12.9 mm. Ready to print.**
v1 (2026-11-27, printed and fitted) follows after it; its files keep their names, v2's carry `_v2`.

## v2 (2026-12-05): a body with no teeth and two separate jaws

![v2](waist_mount_cad_v2.png)

Why (user, 2026-12-05, after v1 on the robot): "the side holding parts we have right now have enough gap on top and bottom, may be
1 or 2mm enough to cause the wiggle"; "those teeth are weak as well. we need to make them more wider"; "make the tooth as separate
on both sides instead of one. they are easy to break, but we dont have to print multiple parts for the main mount piece in the
middle". The wiggle rocked the camera: the depth map's floor tilted and the step reading jittered by about 1.5 cm.

What the robot model shows (fine ray scan of the waist_yaw_link mesh; `ring_map.npz` is too coarse and read 12.5 mm): each vent is
a window **13.0 mm tall** (z 29.6 .. 42.6 mm) in a skin about 2.5 mm thick, with a taller cavity behind it down to the fins
(r 48.1 mm). v1's finger was 11.9 mm, so it had 1.1 mm of play before any print shrink, and it bore on the window only over the skin's
thickness. The window's near wall is at 23.4 deg (left) / 23.65 deg (right); its corners are rounded (about 4 mm).

| | v1 | v2 |
|---|---|---|
| Parts | body with the left jaw + loose right jaw, 1 x M3 | body (seat + saddle, no teeth) + left jaw + right jaw (mirror images), 2 x M3 x 8 each into heat-set inserts in the body: a broken tooth means reprinting one 10.3 cm3 jaw |
| Finger width | 4.25 deg = 4.6 mm at the skin (3.9 at the tip) | **17.0 mm**, the same along its length (first draft 8.75 mm) |
| Finger depth (tip) | r 53 (10.7 mm from the root) | r 49.5 (14.2 mm from the root): 1.4 mm off the fins, at least 1.3 mm from every cavity wall (ray check) |
| Finger height | 11.9 mm, fixed | `SLOT_H - 0.2` = 12.9 mm with the measured `SLOT_H` 13.1 (one constant at the top of the script) |
| Crush ribs | none | 6 per face (2.2 mm apart), top and bottom, 0.45 mm high, 1.0 mm base, 0.3 mm crest, along the insertion direction where the finger meets the skin: +0.35 mm interference per side |
| Root | sharp inside corner | 1.5 mm fillet (top, bottom, outer side; the wall side is flush) |
| Section (no ribs, no fillet) | 51 mm2 | 210 mm2 (x4.1); bending strength x4.9 for a vertical load, x14.8 for a sideways load (section modulus, same load); against the 8.75 mm draft x2.0 / x2.2 / x4.1 |
| Vent window left open | 85 % | 46.8 % left / 46.3 % right (user: "we need wider more than deeper": the widest finger that leaves about 45 % open) |
| Clamp | screw along y | screws pull straight into the window's near wall: the finger's flat face presses on it; the wall's reaction pulls the mount back onto the ring (the dovetail, kept) |
| Tooth in print | body printed upside down | each jaw prints lying on the finger's wall face: the tooth's bending stress runs along the layers (0 deg); no support |
| Camera pose | 88.40, +22.00, +18.06 mm in waist_yaw_link, 65 deg down | the same: seat, pocket and camera code imported from v1; the build asserts 0.00 mm difference to v1 and 0.04 mm to the deployed pose (deploy/acp/acp_deploy/core.py rounds to 0.1 mm) |

Width against airflow (window 32.8 mm wide; open share of each window seen at the skin, robot model; bending = section modulus against v1):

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
v1 finger (drawn 11.9 mm) measures 11.9 - d, rebuild with `SLOT_H` 13.1 + d.

### Files to print (v2)

| File | Part | Size (mm) | Volume | Orientation (as exported) | Support |
|---|---|---|---|---|---|
| `waist_mount_body_v2_print.stl` / `.3mf` | body: camera seat and saddle, 4 insert holes | 35.6 x 66.0 x 26.0 | 23.6 cm3 | upside down, flat top on the bed (19.5 cm2), as v1 | none expected: 1.3 cm2 faces down, all ceilings of the horizontal insert holes and the camera-screw head bores (v1: 1.1) |
| `waist_mount_jaw_left_v2_print.stl` / `.3mf` | left jaw | 26.0 x 33.0 x 18.8 | 10.3 cm3 | on the finger's wall face (4.7 cm2 on the bed) | none (0 cm2 faces down) |
| `waist_mount_jaw_right_v2_print.stl` / `.3mf` | right jaw (mirror of the left; print both files, do not mirror in the slicer) | 26.0 x 33.0 x 18.8 | 10.3 cm3 | on the finger's wall face | none |

All three: 44.2 cm3, about 55 g of solid PLA. The assembly is 101 mm across the jaws' outer faces (camera: 90 mm). `*_ascii.stl` are the same parts as text STL. `*_v2_robot_frame.stl` are for renders
and checks only. Print checks (`print_check_v2.py`, PASS): walls under 1.6 mm on 0.05 % of the body's surface away from edges, none on the
jaws (the ribs are thinner by design); plastic round the inserts 1.65 to 3.28 mm (target 1.5), round the camera screws 2.9 / 6.6 mm and
under the jaw screw heads 3.3 / 4.0 mm (target 2.4). The jaw screw counterbore is 15.5 mm deep: use a long hex key.

### Screws and inserts (v2)

- 2 x M3 x 8 socket head through the seat into the D435 (as v1), 5.5 mm of plastic under each head.
- 4 x M3 heat-set inserts (M3 x 5.7 x 4.6, hole 4.0 x 6.5 mm, as v1) in the body's two flanks, 2 per side.
- 4 x M3 x 8 socket head, 2 per jaw, through a 3.5 mm clearance hole (3.0 mm of jaw under the head, one slot-shaped counterbore for
  both heads) across the 1.2 mm gap into the inserts: 3.8 mm of thread engagement. Two per jaw so the body cannot pivot on a jaw.

### Fitting order (v2)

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
- Field of view: none of 1,395 rays over the 87 x 58 deg depth view hits the mount (v1 also 0); coverage is unchanged because the
  camera pose is (`waist_fov_view_v2.png`).
- Screw access: the jaw screws' drivers run along the ring's tangent, nothing in the way (`eval_fit_v2.json`).
- Motion clearance (`eval_fit.py`, 27,352 frames of `x2_loco_flat_test.pkl` + `x2_hard300v3.pkl`): the jaws are touched by a hand in
  0.14 / 0.15 % of frames (v1's loose jaw: 0.15 %), the body and camera exactly as v1 (0.95 / 0.99 %); all of it hands crossing the
  waist in dance clips. `waist_fov_view_v2.png` prints "legs 0 mm": a false reading of MuJoCo's mesh distance (its witness points
  are 60 mm apart); the hulls are at least 61 mm apart in that pose (waist yaw -0.6 rad, legs straight).

Build and checks (v2):
`PYTHONPATH=<manifold3d, trimesh> [SLOT_H=13.0] python build_waist_mount_v2.py` (STLs, `waist_mount_summary_v2.json`, with the
robot model also the exact window check and open fraction); `python export_print_formats.py body_v2 jaw_left_v2 jaw_right_v2`;
`python print_check_v2.py`; `MUJOCO_GL=egl python render_cad_v2.py`; `WM_V2=1 python render_waist_fov.py`;
`WM_V2=1 python eval_fit.py CLIPS.pkl ...`.

# v1 (2026-11-27, printed and fitted; superseded by v2)

The camera mount chosen by the user on 2026-11-27 ("waist cam"); it replaces the pelvis-front block
(`../pelvis_camera_mount/`, superseded). An Intel RealSense D435 sits on a two-part clamp on the waist ring, on the wall between
the ring's two front slots, looking 65 deg below horizontal. No tape.

![mount](waist_mount_cad.png)

## Camera pose (from `waist_mount_summary.json`)

| | |
|---|---|
| Frame | waist_yaw_link (x forward, y left, z up): turns with the waist yaw joint; origin 67.1 mm above the pelvis origin |
| Optical axis | 65 deg below horizontal |
| Depth origin (left imager) | 88.4, +22.0, +18.06 mm in waist_yaw_link; 88.4, +22.0, +85.16 mm in the pelvis frame at zero yaw (corrected 2026-12-05: this table said 92.8, +17.5, +17.2, from before the seat moved 4 mm closer and the camera 4.5 mm left; the summary and the deployed pose were right) |

## Files to print

| File | Part | Size (mm) | Volume | Orientation (as exported) | Needs support |
|---|---|---|---|---|---|
| `waist_mount_body_print.stl` | body: camera seat, saddle on the wall, left jaw | 51.8 x 61.4 x 24.5 | 28.4 cm3 | upside down: its flat top face (18.5 cm2) on the bed | 1.1 cm2 (a 0.5 cm2 flat ceiling 5.3 mm up, the rest small curved edges) |
| `waist_mount_jaw_print.stl` | loose right jaw | 26.3 x 11.5 x 24.5 | 3.2 cm3 | as it sits on the robot | 0.56 cm2 |

Both together: 31.6 cm3, about 39 g of solid PLA. The STLs are in millimetres and sit on z = 0; print them as exported.
The body printed the way it sits on the robot would need 14.3 cm2 of support; flipped it keeps the same layer direction.
The jaw could lie on its side with no support, but that puts the clamp screw's pull across the layers, so it stays upright.
The `*_robot_frame.stl` files are the same parts in the robot frame, for renders and checks: do not print those.

Suggestions only (not tested): PETG or PLA, 0.2 mm layers, 4 walls, 40% infill or more; let the slicer add supports only
where it flags them (touching the build plate only).

## Screws

- 2 x M3 x 8 socket head through the seat into the D435's back (holes 45 mm apart), fitted before the part goes on the ring;
  5.5 mm of plastic stays under each head. They cannot be reached once the mount is on the robot.
- 1 x M3 x 8 socket head through the loose right jaw (3.5 mm clearance, counterbore, 3.0 mm under the head) across a 1.2 mm gap
  into an M3 heat-set insert in the body (hole 4.0 x 6.5 mm), driven from the robot's right (after the first print, 2026-11-27;
  first drawn as an M3 x 16 self-tapping screw).

## Fitting order

1. Screw the camera to the body (the two M3 x 8).
2. Hook the body's left jaw into the left slot.
3. Swing the body onto the wall between the two slots.
4. Put the right jaw into the right slot and tighten the M3 x 16 until the clamp is snug.

Each jaw grips only the near edge of its slot; 85% of each slot stays open.

## Open checks on the robot (the user)

- The clamp holds without tape (walking, and a light tug on the camera).
- Both slots stay clear: they look like vents (fins behind them in the user's photo), so nothing may block them.
- The shirt hem over the ring: does it cover the camera's view or snag on the mount?
- The USB cable exit from the camera, and its route without pulling on the mount when the waist turns.

Build: `PITCH=65 PYTHONPATH=<dir with manifold3d and trimesh> python build_waist_mount.py` (writes the STLs and
`waist_mount_summary.json`); renders: `render_cad.py`, `render_waist_fov.py`; coverage: `eval_coverage.py`, `eval_feet_view.py`.
