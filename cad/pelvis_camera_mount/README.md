**Superseded by `../waist_camera_mount/` (user, 2026-11-27: this position was rejected). Kept for reference; print the waist mount instead.**

# Pelvis-front depth-camera mount for the AgiBot X2 Ultra (2026-11-26, not yet printed or tested)

A lower camera position than the chest mount (`../chest_camera_mount/`), asked for by the user: closer to the ground, and not
blocked by things the robot carries. One printed block taped to the pelvis front below the panel seam; an Intel RealSense D435
screws to it. **The depth student must be retrained for this pose before the robot can use it** (it knows only the chest view).

![mount](pelvis_mount_view.png)

## Camera pose (pelvis frame: x forward, y left, z up)

| | |
|---|---|
| Depth origin (left imager) | 91.3, +17.5, -28.8 mm |
| Optical axis | 60 deg below the pelvis's forward axis, no roll or yaw |
| Lens height, standing | 0.65 m (chest mount: 1.09 m) |
| Rigid with | the pelvis, as the robot's IMU is: no waist joints between the IMU and the camera |

The camera body is centred on the robot (the chest mount centres the left imager instead): offset to the right, a raised right
thigh hit the camera body in the sim. Centred, the legs stay 38 mm or more away with the hips not rolled or turned, and about
9 mm at the worst combination tried (thigh raised over 57 deg, hip rolled in 0.25 rad and turned 0.4 rad).

## Why 60 deg, and what it sees (`eval_coverage.py`, `coverage_vs_chest.png`)

Share of ACP's scan points ahead of the pelvis that the camera sees (planner 17 x 11 / tracker 9 x 7, 0.1 m grid, up to 0.8 m
ahead), sim, flat floor:

| Pose | Chest 61.6 deg (trained) | Pelvis 55 | Pelvis 60 | Pelvis 65 |
|---|---|---|---|---|
| Standing | 67% / 57% | 67% / 57% | 76% / 67% | 76% / 67% |
| Mid-swing | 65% / 53% | 57% / 49% | 62% / 55% | 62% / 55% |
| Stepping up 20 cm | 52% / 37% | 49% / 43% | 60% / 55% | 60% / 55% |
| Standing, carrying a 35 x 30 x 25 cm box | 0% / 0% | 67% / 57% | 76% / 67% | 76% / 67% |

On the tracker's points, standing: z-depth 0.70 m (chest 1.10 m); height error from stereo noise 1.6 mm RMS (chest 4.3 mm;
D435 at 848 x 480, 0.08 px); 30 student pixels (80 x 45 input) per 10 cm cell (chest 13). The nearest floor seen is 0.2 m ahead
of the pelvis (chest 0.3 m). The lifted thigh hides up to a quarter of the image on its own side.
Not measured here: stairs seen from below (a lower lens sees fewer treads ahead), real depth quality at 0.3-0.6 m, the arms.

## Printing and fitting

- `pelvis_mount_print.stl`: 43 x 104 x 38 mm, 43 cm3 (about 53 g solid PLA). Already oriented: the flat top face on the bed
  (31 cm2), no supports. PLA or PETG, 4 walls, 30% infill.
- Camera first: two M3 x 8 socket-head screws through the block's top face into the camera's back (45 mm apart); 5.5 mm of
  plastic stays under each head. Snug only; if a screw bottoms out, use a washer or M3 x 6. They cannot be reached once the
  block is on the robot.
- Then tape: 3M VHB 1.1 mm on the whole curved back (31 cm2: a 16 mm band across the width plus three feet between the lower
  panel's slots). The block's top face sits 2 mm below the panel seam, centred side to side. Clean with isopropyl alcohol,
  press 30 s, wait 24 h before walking.
- The block is on the lower pelvis panel. If that panel has to come off for service, the mount comes off with it.
- Positions come from the robot's visual mesh (`pelvis_shell_map.npz`: seam at z = 0, vent holes from z = +6, slots at
  y = +-16 and +-56 mm below z = -19). Dry-fit before taping; if the feet do not sit between the slots, tell the coordinator.

Build: `PYTHONPATH=<manifold3d> python build_pelvis_mount.py`, then `render_pelvis_mount.py` (numbers in
`pelvis_mount_summary.json`).
