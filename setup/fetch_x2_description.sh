#!/bin/bash
# Build the X2 robot description this repo's evals, renders and sims load (PA_ROBOT_DIR), from AgiBot's X2_URDF v1.3.0
# package (meshes; MIT per its package.xml) plus the model files in this repo (third_party/sonic/x2_description_variants:
# the X2 MJCF / URDFs of the user's SONIC port, byte-identical to the ones the ACP training run loads).
#
#   bash setup/fetch_x2_description.sh [--zip PATH | --url URL] [--force]
#
# Source of the zip (no meshes are kept in git):
#   --zip PATH  a local copy (default: ~/Projects/GR00T-WholeBodyControl/agibot-x2-references/X2_URDF-v1.3.0.zip)
#   --url URL   download it first. NO default URL: as of 2026-12-05 AgiBot no longer serves v1.3.0. The old docs link
#               (x2-aimdk.agibot.com/en/latest/_downloads/2ffc9785.../X2_URDF-v1.3.0.zip) redirects to a 403; the docs now link a
#               newer X2_URDF.zip (90 MB, 2026-11-23) and github.com/AgibotTech/agibot_x2_urdf (Mulan PSL v2) holds
#               X2_URDF-v1.3.0/ with 4 of 45 meshes different (torso, lidar, both wrist_hand links) and X2_URDF-v1.4.0/.
#               Neither matches what the policies were trained on; see third_party/agibot/x2_description/README.md.
# Checks: the zip's sha256 (below); if it differs (a re-packed zip), the 45 meshes are checked one by one against
# third_party/agibot/x2_description/MESHES.sha256 and the build stops on any mismatch.
#
# Output (both git-ignored):
#   third_party/agibot/x2_description/X2_URDF-v1.3.0/   the unpacked AgiBot package
#   third_party/x2_robot_description/                   PA_ROBOT_DIR: mjcf/x2_ultra.xml, mjcf/x2_ultra_hipexclude.xml,
#                                                       urdf/x2_ultra/{x2_ultra,x2_ultra_sphere_feet,..._cams_calibrated}.urdf
#                                                       + urdf/x2_ultra/meshes/*.STL (copies, so docker bind mounts work)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ZIP_SHA=e3e14a9631054a14659a2fb9445c4cec8224d88bd489b071bc9ea97853918bf0   # X2_URDF-v1.3.0.zip, 48,134,733 bytes
ZIP="$HOME/Projects/GR00T-WholeBodyControl/agibot-x2-references/X2_URDF-v1.3.0.zip"; URL=""; FORCE=0
while [ $# -gt 0 ]; do case "$1" in
  --zip) ZIP="$2"; shift 2 ;; --url) URL="$2"; shift 2 ;; --force) FORCE=1; shift ;;
  -h|--help) sed -n 2,24p "$0"; exit 0 ;; *) echo "unknown argument $1" >&2; exit 2 ;; esac; done
AG="$ROOT/third_party/agibot/x2_description"; VAR="$ROOT/third_party/sonic/x2_description_variants"
TR="$ROOT/third_party/x2_training_robot"; OUT="$ROOT/third_party/x2_robot_description"
if [ -f "$OUT/.built" ] && [ "$FORCE" = 0 ]; then echo "already built: $OUT (--force to rebuild)"; exit 0; fi
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
if [ -n "$URL" ]; then echo "downloading $URL"; curl -fSL --retry 2 -o "$TMP/x2.zip" "$URL"; ZIP="$TMP/x2.zip"; fi
[ -f "$ZIP" ] || { echo "zip not found: $ZIP (pass --zip PATH)" >&2; exit 1; }
SHA="$(sha256sum "$ZIP" | cut -d' ' -f1)"
mkdir -p "$TMP/u"; (cd "$TMP/u" && unzip -q "$ZIP")
PKG="$(dirname "$(find "$TMP/u" -path '*/meshes/pelvis.STL' | head -1)")/.."
[ -d "$PKG/meshes" ] || { echo "no meshes/pelvis.STL in $ZIP" >&2; exit 1; }
if [ "$SHA" = "$ZIP_SHA" ]; then echo "zip sha256 ok ($SHA)"; else
  echo "zip sha256 $SHA != $ZIP_SHA: checking the meshes one by one"
  (cd "$PKG/meshes" && sha256sum -c --quiet "$AG/MESHES.sha256") || { echo "mesh mismatch: not the v1.3.0 meshes the model was trained with" >&2; exit 1; }
fi
rm -rf "$AG/X2_URDF-v1.3.0"; mkdir -p "$AG/X2_URDF-v1.3.0"; cp -a "$PKG/." "$AG/X2_URDF-v1.3.0/"
rm -rf "$OUT"; mkdir -p "$OUT/mjcf" "$OUT/urdf/x2_ultra/meshes"
cp "$VAR/mjcf/x2_ultra.xml" "$TR/x2_ultra_hipexclude.xml" "$OUT/mjcf/"
cp "$VAR"/urdf/x2_ultra/*.urdf "$OUT/urdf/x2_ultra/"
cut -c67- "$AG/MESHES.sha256" | while read -r m; do cp "$AG/X2_URDF-v1.3.0/meshes/$m" "$OUT/urdf/x2_ultra/meshes/"; done
(cd "$OUT/urdf/x2_ultra/meshes" && sha256sum -c --quiet "$AG/MESHES.sha256")
python3 - "$OUT" <<'EOF' || true
import sys, pathlib
try:
    import mujoco
except ImportError:
    print("mujoco not importable here: skipped the load check"); sys.exit(0)
m = mujoco.MjModel.from_xml_path(str(pathlib.Path(sys.argv[1]) / "mjcf/x2_ultra.xml"))
print(f"MJCF loads: {m.njnt} joints, {m.nmesh} meshes, {m.ngeom} geoms")
EOF
date -u +%FT%TZ > "$OUT/.built"
echo "built $OUT ($(du -sh "$OUT" | cut -f1)); set PA_ROBOT_DIR=$OUT or source config/x2p_paths.sh"
