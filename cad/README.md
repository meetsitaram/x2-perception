# Printed parts for the robot

Parts we added to the AgiBot X2 Ultra. Each folder has the files to print (`*_print.stl`, and `.3mf` where a printer needs it), the
same part in the robot's frame for renders (`*_robot_frame.stl`, do not print), the script that builds it and a README with
screws, print settings and fitting order.

| Folder | What | Status |
|---|---|---|
| [`waist_camera_mount/`](waist_camera_mount/) | RealSense D435 on the waist ring (body + two jaws, 4 x M3) for ACP's depth student | **on the robot** since 2026-12-08 |
| [`usbc_plug_retainer/`](usbc_plug_retainer/) | clip that holds the D435's USB-C plug in (2 x M2 + zip tie) | for the waist camera |
| [`chest_camera_mount/`](chest_camera_mount/) | D435 on the chest shell (VHB tape) at the pose the Hiking and SSR policies were trained with | for Hiking / SSR, not on the robot |
| [`pelvis_camera_mount/`](pelvis_camera_mount/) | D435 on the pelvis front | rejected 2026-11-27 for the waist position; kept for reference |

Why the camera moved from the chest to the waist: `docs/findings/camera_mount_comparison/`.
