#!/bin/bash
# stop this agent's own stair-starts audit / eval processes (matched by their exact script paths)
for p in $(pgrep -f "acp.realism_gate --data /mnt/filesystem-g4/tracks/acp/dev/stair_starts/") $(pgrep -f "/mnt/filesystem-g4/tracks/acp/dev/stair_starts/code/ss_eval.py") $(pgrep -f "bash code/run_(audit|eval).sh"); do
  [ "$p" != "$$" ] && kill $p 2>/dev/null && echo killed $p
done
