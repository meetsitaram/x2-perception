#!/bin/bash
# User 2026-12-05 ~12:15 am PT: "once both are done, you can restart the main run with the updated maps". Waits for the student
# chain to hand back the GPU (marker STUDENT_DONE + no GPU process), then runs restart_v3.sh (v3b maps, to 39,000) once.
for i in $(seq 1 1440); do
  if [ -f /mnt/filesystem-g4/tracks/acp/students/STUDENT_DONE ] && ! nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q . && ! nvidia-smi | grep -qE "python|acp"; then break; fi; sleep 30; done
[ -f /mnt/filesystem-g4/tracks/acp/students/STUDENT_DONE ] || { echo "$(date -u +%FT%TZ) after_student_restart: no STUDENT_DONE after 12 h, not restarted"; exit 2; }
sleep 30; echo "$(date -u +%FT%TZ) after_student_restart: student done ($(head -c 200 /mnt/filesystem-g4/tracks/acp/students/STUDENT_DONE)); launching restart_v3.sh"
HOME=/var/tmp/acp2home bash /mnt/filesystem-g4/tracks/acp/dev/m_main_1gpu/restart_v3.sh
