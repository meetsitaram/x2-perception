#!/bin/bash
# Build this repo's own desktop Python env (evals, renders, MuJoCo sims) - no SONIC checkout needed.
#   bash setup/desktop_env.sh [VENV_DIR]        default ~/x2p_venv (X2P_VENV)
# Python 3.10 with the packages pinned in setup/requirements-desktop.txt (frozen from the env the evals ran in until
# 2026-12-05). Uses uv when present (fast), else python3.10 -m venv + pip. Ends with an import check and writes
# <venv>/.x2p_ok, which config/x2p_paths.sh requires before it prefers this env over the SONIC fallback.
# Then fetch the robot model once: bash setup/fetch_x2_description.sh
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(dirname "$HERE")"
VENV="${1:-${X2P_VENV:-$HOME/x2p_venv}}"
REQ="$HERE/requirements-desktop.txt"
if [ -x "$VENV/bin/python" ]; then echo "venv exists: $VENV (delete it yourself to rebuild)"; else
  if command -v uv >/dev/null; then
    uv venv --python 3.10 "$VENV"
    VIRTUAL_ENV="$VENV" uv pip install --python "$VENV/bin/python" --index-strategy unsafe-best-match -r "$REQ"
  else
    python3.10 -m venv "$VENV"
    "$VENV/bin/python" -m pip install --upgrade pip
    "$VENV/bin/python" -m pip install -r "$REQ"
  fi
fi
# Import check: the packages our eval, render and sim code uses.
"$VENV/bin/python" - <<'EOF'
import mujoco, numpy, torch, onnxruntime, cv2, yaml, scipy, matplotlib, zmq, pygame  # noqa: F401
print("imports ok: mujoco", mujoco.__version__, "numpy", numpy.__version__, "torch", torch.__version__)
EOF
date -u +%FT%TZ > "$VENV/.x2p_ok"
echo "desktop env ready: $VENV (export X2P_VENV=$VENV, or keep the default ~/x2p_venv)"
