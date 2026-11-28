# Waist-ring depth-camera mount for the AgiBot X2 Ultra (2026-11-27, not yet printed or fitted)

The current camera mount, chosen by the user on 2026-11-27 ("waist cam"); it replaces the pelvis-front block
(`../pelvis_camera_mount/`, superseded). An Intel RealSense D435 sits on a two-part clamp on the waist ring, on the wall between
the ring's two front slots, looking 65 deg below horizontal. No tape. **Checked against the robot's model only
(`ring_map.npz`, `measure_ring.py`); it has not been printed or fitted to the robot yet.** The depth student must be retrained
for this camera pose before the robot can use it.

![mount](waist_mount_cad.png)

## Camera pose (from `waist_mount_summary.json`)

| | |
|---|---|
| Frame | waist_yaw_link (x forward, y left, z up): turns with the waist yaw joint; origin 67.1 mm above the pelvis origin |
| Optical axis | 65 deg below horizontal |
| Depth origin (left imager) | 92.8, +17.5, +17.2 mm in waist_yaw_link; 92.8, +17.5, +84.3 mm in the pelvis frame at zero yaw |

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
- 1 x M3 x 16 self-tapping (or a heat-set insert) through the loose right jaw into the body, driven from the robot's right
  (pilot 2.6 mm in the body, 3.4 mm clearance in the jaw, 1.2 mm gap between the parts to close when tightening).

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
