#!/usr/bin/env bash
# robot_status.sh: one read-only health check of the x2-perception stack on PC2 (starts / stops nothing, no sudo).
#   bash robot_status.sh [ROBOT_IP]        (no address: find_robot.sh finds it)
# Needs SSH key login to PC2 (docs/DEMO_TROUBLESHOOTING.md, "Set up the new PC"). ROBOT_USER defaults to run.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
IP="${1:-$(bash "$HERE/find_robot.sh" | head -1)}"
[ -z "$IP" ] && exit 1
U="${ROBOT_USER:-run}"
ssh -o ConnectTimeout=8 -o HostKeyAlias="${ROBOT_HOSTKEY_ALIAS:-x2-pc2}" "$U@$IP" 'bash -s' <<'REMOTE'
X=~/x2-perception; L=$X/log
echo "== PC2 $(hostname)  up since $(uptime -s)  robot clock $(date +%T)"
echo "== internet (robot voice needs it): $(timeout 3 bash -c "</dev/tcp/google.com/443" 2>/dev/null && echo yes || echo NO)"
echo "== disk free: $(df -h ~ | awk "NR==2{print \$4}")"
echo "== stack sessions (want: x2p_voice x2p_depth x2p_rec x2p_pad x2p_relay x2p_deploy x2p_face)"
tmux ls 2>/dev/null | cut -d: -f1 | tr "\n" " "; echo
echo "== start log (last 6)"; grep -av RTPS $L/ritual_fired.log | tail -6
echo "== node state (pad.log last line)"; tail -1 $L/pad.log | cut -c1-150
echo "== gamepad"; for d in $(bluetoothctl devices Paired | awk "{print \$2}"); do echo "  $(bluetoothctl info $d | grep -E "Name|Connected" | tr -d "\t" | tr "\n" " ")"; done
echo "== depth publisher (last 4)"; grep -aE "Hz, valid|no depth|depth back|capture attempt|did not|never" $L/depth.log | tail -4 | cut -c1-140
echo "== depth stalls in this boot: $(awk -v b="$(date -d "$(uptime -s)" +%s)" -F"[][]" "/no depth for/ && \$4>b" $L/depth.log | wc -l)"
echo "== voice (last 6 notes)"; grep -aE "say \[|tts (ok|FAILED)" $L/voice.log | tail -12 | paste - - | cut -c1-150 | tail -6
echo "== recording: $( [ -f $L/rec_off ] && echo "OFF (D-pad up turns it on)" || echo on ); last: $(grep -aE "^segment" $L/cam_record.log | tail -1 | cut -c1-100)"
echo "== model files (sha256, first 12)"; cd $X && sha256sum models/acp/actor.npz models/acp/planner_attn.onnx models/acp/tracker.onnx models/student_waist.onnx 2>/dev/null | cut -c1-12,65-
REMOTE
