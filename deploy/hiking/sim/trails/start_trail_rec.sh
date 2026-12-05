#!/bin/bash
# Start (or restart) the trail-recorder supervisor: follows sim restarts on its own. Stop: systemctl --user stop acp-trail-rec
HERE="$(cd "$(dirname "$0")" && pwd)"
systemctl --user stop acp-trail-rec 2>/dev/null; systemctl --user reset-failed acp-trail-rec 2>/dev/null
systemd-run --user --unit acp-trail-rec -p MemoryMax=512M --collect bash "$HERE/trail_rec_supervisor.sh"
