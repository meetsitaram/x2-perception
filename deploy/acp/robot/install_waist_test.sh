#!/bin/bash
# Desktop -> PC2: install the waist-camera depth student and the deploy changes for a robot test (2026-11-27, user: "get the model
# ready to try on the robot with the waist cam"). Copies files only: nothing on the robot is started or stopped (the user starts the
# stack with the gamepad ritual). Every file it replaces is first copied to ~/x2p_backup_<time>/ on PC2.
#
#     bash deploy/acp/robot/install_waist_test.sh [run@<PC2 IP>]          (default: the address saved in ~/.x2_pc2_host, else asks)
#
# What goes over:
#   models/student.onnx           <- models/acp_depth/runs/fine_w3/student.onnx (waist cam 65 deg; apparatus 40 / 46 of 50 clean / noisy,
#                                    routes 261 / 306; trained with the released ACP in release/ckpt/acp, the robot's models/acp)
#   deploy/acp/acp_deploy/core.py  camera pose by mount (X2P_CAM_MOUNT, waist default: waist_yaw_link, origin from the mount summary)
#   deploy/acp/acp_deploy/node.py  depth topic /x2_acp/depth
#   deploy/acp/robot/{d435_pub.py, gate.py, perception_view.py, face_depth_capture.py, face_depth_feed.sh, ritual_start_x2perception.sh}
#                                  topic rename, Turbo height colours on the face screen, waist offsets (-2.0 / 0.0 deg) by default
# Check after: the ritual's deploy log says "camera waist" and the student loads; the face screen shows "height above floor".
set -euo pipefail
cd "$(dirname "$0")/../../.."
HOST="${1:-$(cat ~/.x2_pc2_host 2>/dev/null || true)}"
[ -n "$HOST" ] || { echo "usage: $0 run@<PC2 IP>"; exit 1; }
SSH=(ssh -i ~/.ssh/id_ed25519 -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=10 "$HOST")
X2P=/home/run/x2-perception
STU=models/acp_depth/runs/fine_w3/student.onnx
FILES=(deploy/acp/acp_deploy/core.py deploy/acp/acp_deploy/node.py deploy/acp/robot/d435_pub.py deploy/acp/robot/gate.py
       deploy/acp/robot/perception_view.py deploy/acp/robot/face_depth_capture.py deploy/acp/robot/face_depth_feed.sh
       deploy/acp/robot/ritual_start_x2perception.sh)
[ -f "$STU" ] || { echo "missing $STU (export: models/acp_depth/export_onnx.py)"; exit 1; }
for f in "${FILES[@]}"; do python3 -c "import ast,sys; ast.parse(open('$f').read())" 2>/dev/null || [[ $f == *.sh ]] || { echo "syntax: $f"; exit 1; }; done
bash -n deploy/acp/robot/ritual_start_x2perception.sh
B=x2p_backup_$(date +%Y%m%d_%H%M%S)
echo "backup on PC2: ~/$B"
"${SSH[@]}" "mkdir -p ~/$B && cd $X2P && cp --parents -p models/student.onnx ${FILES[*]} ~/$B/ 2>/dev/null; ls ~/$B | head; md5sum models/acp/*.onnx models/acp/actor.npz 2>/dev/null"
echo "released ACP on the desktop (must match the robot's models/acp above):"
md5sum release/ckpt/acp/*.onnx release/ckpt/acp/actor.npz 2>/dev/null || md5sum ~/projects/x2-perception/release/ckpt/acp/*.onnx ~/projects/x2-perception/release/ckpt/acp/actor.npz
tar cf - "${FILES[@]}" | "${SSH[@]}" "cd $X2P && tar xf -"
scp -q -i ~/.ssh/id_ed25519 -o IdentitiesOnly=yes "$STU" "$HOST:$X2P/models/student.onnx"
"${SSH[@]}" "cd $X2P && md5sum models/student.onnx && grep -c 'X2P_CAM_MOUNT' deploy/acp/acp_deploy/core.py deploy/acp/robot/ritual_start_x2perception.sh"
md5sum "$STU"
echo "installed. Undo: ssh $HOST 'cd ~/$B && cp -r --parents . $X2P/'"
