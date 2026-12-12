# Chest camera vs waist camera on the X2 (RealSense D435)

What changed when the depth camera moved from the chest (torso) to the waist ring, with measurements from the real robot and the
simulator. Written 2026-11-27 for anyone choosing or reviewing a camera mount for terrain perception (ACP depth student, Hiking,
SSR). The waist mount itself: [`cad/waist_camera_mount/`](../../../cad/waist_camera_mount/); the chest mount: [`cad/chest_camera_mount/`](../../../cad/chest_camera_mount/).

## Summary

| | Chest (torso_link) | Waist (waist_yaw_link ring) |
| --- | --- | --- |
| Where | front of the torso shell, 131 mm forward, 259 mm up from the torso origin, on centre | front of the waist ring between the two vent pockets, 88 mm forward, 22 mm left (left imager), 18 mm up from the waist-yaw origin |
| Tilt (mount) | 61.6 deg below the torso's forward axis (Hiking's trained pose) | 65 deg below the waist's forward axis (SSR used 50; 75 was tried first) |
| Moves with | the torso: waist yaw, pitch and roll all swing it | the waist yaw joint only (rigid with waist_yaw_link; waist pitch / roll above it do not move it) |
| Camera height, robot standing (sim) | 1.09 m | 0.76 m (real: 0.72-0.73 m) |
| Optical axis below horizontal, standing (sim) | 54 deg | 58 deg in the model's standing pose; 66-68 deg measured on the real robot today (its standing pose leans back less) |
| Floor in view, standing (sim, pelvis frame) | 0.21 to 2.39 m ahead | 0.12 to 1.47 m ahead (real, as it stood today: to about 0.95 m) |
| Range to a spot 20 cm in front of the toes | 1.13 m | 0.82 m |
| One depth pixel on the floor there (848 px over 87 deg) | 2.1 x 2.0 mm | 1.6 x 1.5 mm |
| Expected depth noise there (Intel RMS formula: z^2 x 0.08 px / (f x 50 mm)) | 4.6 mm | 2.4 mm |
| Measured floor noise, one frame | 6.7 mm (16 Nov) | 2.9 mm (27 Nov) |
| Real mount vs the trained / designed pose | 11-14 deg further down than trained (16-26 Nov): a taped block sagging about 11 deg; held in place it was within +1.3 deg | within 2 deg pitch, 1 cm height, 0.3 deg roll (printed clamp, no tape) |

**In short:** the waist camera sees the ground in front of the feet about twice as precisely (half the range, so roughly a quarter
of the stereo error, and finer pixels), and the printed clamp holds its angle. The price is a shorter view ahead and very little
of anything tall (next section).

## The same paver seen by both cameras (real robot)

A concrete paver (30 x 9-10 x 7.5-8 cm) in front of the feet; measured from the depth alone by
[`cad/waist_camera_mount/measure_block.py`](../../../cad/waist_camera_mount/measure_block.py) (floor plane fitted in the depth, heights above
it, the object's top face).

| | Chest, 16 Nov (paver on its edge: 9-10 cm tall) | Waist, 27 Nov (paver flat: 7.5-8 cm tall) |
| --- | --- | --- |
| Height measured | 9.9 cm | 7.7 cm (one frame and 10-frame median alike) |
| Top face measured (true) | 22.7 x 5.0 cm (30 x 7.5-8) | 27.8 x 8.8 cm one frame, 26.9 x 8.3 cm 10-frame median (30 x 9-10) |
| Depth points on the top face | 1,137 | 8,975 |
| Floor noise beside it | 6.7 mm | 2.9 mm |
| Gap from the toe tips to the paver (true 19-20 cm) | not measurable (toes at the image edge) | 19.4-20.0 cm |

Heights are right with both cameras; the waist camera's outline of the paver is much closer to the truth (the chest camera loses
about a quarter of the paver's length and a third of its width at the edges) and it sees the toes, so it can measure how far a step
is. The user's own words on seeing the waist view: "much clear depth view. in the past that same paver was much blurrier".

| Chest | Waist |
| --- | --- |
| ![chest paver colour](chest_paver_colour.png) | ![waist paver colour](waist_paver_colour.png) |
| ![chest paver depth](chest_paver_depth.png) | ![waist paver depth](waist_paver_depth.png) |

10-frame median (waist): [`waist_paver_depth_10frames.png`](waist_paver_depth_10frames.png). A tall box (18.4 cm) measured 18.4 cm
from the waist camera as well (`docs/FINDINGS.md`, 2026-11-27).

## The downside: tall things and the view ahead

A large movers box in front of the robot (real waist camera, 27 Nov): its front face 0.54 m ahead of the lens. The camera sees
only the strip 11-32 cm above the floor, along the top edge of the image (7 % of the picture). Anything above 32 cm is outside the
view, so a 35 cm box and a 2 m wall look the same: "at least 32 cm tall".

![movers box, waist camera](waist_movers_box.png)

- **Visible height of an obstacle grows with its distance:** the top edge of the image is (axis - 29) deg below horizontal; at a
  distance x the highest point seen is height - x tan(that). Waist, as measured today (axis 66 deg, top edge 37 deg down, 0.72 m up):
  about 32 cm at 0.54 m, 50 cm at 0.3 m. Chest as designed (axis 54 deg, top edge 25 deg down, 1.09 m up): about 84 cm at 0.54 m.
- **First sight of a wall is late:** the waist camera's top edge meets the floor about 0.95 m ahead (real pose today; 1.47 m in the
  model's standing pose). A wall is invisible until it is closer than that. The chest camera sees floor to about 2.4 m.
- **Consequences for the policy:** the height map must remember what was seen earlier (the student keeps seen cells as memory, and
  the renders grey out remembered cells), and the planner must treat "taller than the camera can see" as a wall. Both are trained
  with this camera geometry, so the student sees the same limits in simulation; turning in place near walls and tall props is where
  the short view will show first.
- **The robot's own head camera covers this blind spot:** the built-in Orbbec Gemini 335 (`/aima/hal/sensor/rgbd_head_front/depth_image`,
  1280 x 720, 86 x 55 deg; mounted upside down, so rotate its images 180 deg) sat 1.16 m up, 44 deg down on 27 Nov: floor from
  0.39 m to beyond 1.9 m in view, and the whole movers box (front face and its top, about 40 cm) at about 1 m; at 0.7 m ahead it
  sees up to about 0.95 m above the floor. Using it would mean head-camera depth in the simulator and training on both.
- **Possible mitigations, not done:** less tilt (55-60 deg) sees further but loses the feet; a second, forward-looking camera for
  walls; keeping the chest camera for range and the waist camera for footholds.

## Field of view on the robot (simulator)

![field of view, chest vs waist](fov_chest_vs_waist.jpg)

Student renders, chest vs waist camera (same walk, seen cells vs remembered cells):

![student renders chest vs waist](student_render_chest_vs_waist.jpg)

## Calibration against the simulator (real robot, standing)

[`deploy/hiking/tools/compare_mount.py`](../../../deploy/hiking/tools/compare_mount.py) puts the simulated robot in the measured
pose (joint angles + torso IMU read on PC2), renders the trained camera, and compares the floor plane and the image rows with the
real depth. Use it after every remount; give it a card for the mount (the waist card: `body waist_yaw_link`, origin and tilt from
`cad/waist_camera_mount/waist_mount_summary.json`).

| | Chest, 16-26 Nov | Waist, 27 Nov |
| --- | --- | --- |
| Optical axis below horizontal, real vs sim | 76.3 vs 63.7 deg (sagging block); 62.9 deg mount when held | 68.1 vs 69.9 deg; with the box in view 68.0 vs 70.2 |
| Height, real vs sim | 1.05 vs 1.085 m | 0.729 vs 0.737 m |
| Roll | about -2.5 deg | +0.3 deg |
| Depth rows (64 x 36 student input), real vs sim | off by the tilt | within 2 cm on every row |

| Chest, 16 Nov | Waist, 27 Nov |
| --- | --- |
| ![chest real vs sim](chest_real_vs_sim_1116.png) | ![waist real vs sim](waist_real_vs_sim.png) |

`deploy/hiking/tools/calib_legs.py` (fits pitch and roll to the robot's own legs) worked for the chest camera (IoU 0.67) but not
for the waist camera (IoU 0.16 even for the designed pose: few leg pixels and clutter); use the floor and row comparison above.

## Hardware notes

- **Chest:** a printed block on two tape joints sagged about 11 deg under the camera's weight; the printed angle itself was right.
- **Waist:** a printed clamp in two parts (body + loose jaw) gripping the solid strip between the waist ring's two vent pockets,
  one M3 x 8 into a heat-set insert, so it can come off for the shipping box; the camera sits in a 1 mm pocket that lines up its
  screws. 85 % of each vent stays open. Details, print checks and fit checks: [`cad/waist_camera_mount/`](../../../cad/waist_camera_mount/).
- **USB:** the D435 enumerated at USB 2 (480 Mb/s) on PC2 with both mounts; 640 x 360 or 848 x 480 depth at 15 fps works.
  On the waist, the USB-C port is on the robot's right; a straight plug's cable loop can be brushed by the right hand in big arm
  swings (0.13 % of frames in replayed motions), a right-angle plug running back along the mount stays clear.
- **What each camera moves with:** the chest camera swings with every waist joint (the planner sees the view tilt when the torso
  leans); the waist camera turns with waist yaw only, so its view is steadier when the torso pitches or rolls.

## Depth student results

The bar set by the chest student (`fine_v3`, 50 seeds): 41/50 clean depth, 46/50 with D435 noise
([`models/acp_depth/RECIPE.md`](../../../models/acp_depth/RECIPE.md)). Waist-camera student results are added there as they land.

## Data

Real captures (desktop, not in the repo): `~/x2_waist_captures/` (cal_1127_162413 standing, box_1127_162858 tall box,
block2_1127_163651 paver, movers_1127_164114 movers box), `deploy/hiking/logs/d435/` (chest, 16 and 26 Nov). Each capture: one
depth frame (or ten), one colour frame, the joint state and IMU, read on PC2 over ssh without starting or stopping anything there.
