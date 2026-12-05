# Paths this repo's scripts use, in one place (desktop and PC2). Source it:  . "$X2P_ROOT/config/x2p_paths.sh"
# Every value can be set beforehand in the environment (that wins). Defaults: this repo's own copies; if a copy is
# missing, the SONIC paths used until 2026-12-05 (so nothing changes on a machine that has not run setup/ yet).
#   X2P_STANDALONE  1 = use this repo's copies. Default 1, except on PC2 (where /home/run/gear-sonic exists) until the
#                   switch-over marker ~/.x2p_standalone exists (deploy/acp/robot/STANDALONE_SWITCH.md): the robot keeps
#                   running exactly as before until the user switches it, and deleting the marker rolls back.
#   X2P_VENV        Python env. ~/x2p_venv when it passed setup/{desktop,pc2}_env.sh (has .x2p_ok), else SONIC's:
#                   PC2 /home/run/gear-sonic/venv, desktop ~/Projects/gwbc-x2/.venv
#   X2P_PY          $X2P_VENV/bin/python
#   X2P_ROBOT_DESC  X2 robot description (mjcf/x2_ultra.xml + urdf/x2_ultra/...): third_party/x2_robot_description
#                   (setup/fetch_x2_description.sh), else ~/Projects/gwbc-x2/gear_sonic/data/assets/robot_description.
#                   PA_ROBOT_DIR (what the Python code reads) defaults to it.
#   X2P_FACE        face screen script: third_party/sonic/pc2/x2_face.sh, else /home/run/gear-sonic/interact/x2_face.sh
#   X2P_ROBOT_ENV   file with PC1_HOST (PC2 only): config/robot_env.env, else /home/run/gear-sonic/robot_env.env
X2P_ROOT="${X2P_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
_x2p_sonic_pc2=/home/run/gear-sonic
_x2p_gwbc="$HOME/Projects/gwbc-x2"
if [ -z "${X2P_STANDALONE:-}" ]; then
  if [ -f "$HOME/.x2p_standalone" ] || [ ! -d "$_x2p_sonic_pc2" ]; then X2P_STANDALONE=1; else X2P_STANDALONE=0; fi
fi
if [ -z "${X2P_VENV:-}" ]; then
  if [ "$X2P_STANDALONE" = 1 ] && [ -f "$HOME/x2p_venv/.x2p_ok" ] && [ -x "$HOME/x2p_venv/bin/python" ]; then X2P_VENV="$HOME/x2p_venv"
  elif [ -x "$_x2p_sonic_pc2/venv/bin/python" ]; then X2P_VENV="$_x2p_sonic_pc2/venv"
  else X2P_VENV="$_x2p_gwbc/.venv"; fi
fi
X2P_PY="${X2P_PY:-$X2P_VENV/bin/python}"
if [ -z "${X2P_ROBOT_DESC:-}" ]; then
  if [ -f "$X2P_ROOT/third_party/x2_robot_description/mjcf/x2_ultra.xml" ]; then X2P_ROBOT_DESC="$X2P_ROOT/third_party/x2_robot_description"
  else X2P_ROBOT_DESC="$_x2p_gwbc/gear_sonic/data/assets/robot_description"; fi
fi
PA_ROBOT_DIR="${PA_ROBOT_DIR:-$X2P_ROBOT_DESC}"
if [ -z "${X2P_FACE:-}" ]; then
  if [ "$X2P_STANDALONE" = 1 ] && [ -f "$X2P_ROOT/third_party/sonic/pc2/x2_face.sh" ]; then X2P_FACE="$X2P_ROOT/third_party/sonic/pc2/x2_face.sh"
  else X2P_FACE="$_x2p_sonic_pc2/interact/x2_face.sh"; fi
fi
if [ -z "${X2P_ROBOT_ENV:-}" ]; then
  if [ "$X2P_STANDALONE" = 1 ] && [ -f "$X2P_ROOT/config/robot_env.env" ]; then X2P_ROBOT_ENV="$X2P_ROOT/config/robot_env.env"
  else X2P_ROBOT_ENV="$_x2p_sonic_pc2/robot_env.env"; fi
fi
export X2P_STANDALONE X2P_ROOT X2P_VENV X2P_PY X2P_ROBOT_DESC PA_ROBOT_DIR X2P_FACE X2P_ROBOT_ENV
unset _x2p_sonic_pc2 _x2p_gwbc
