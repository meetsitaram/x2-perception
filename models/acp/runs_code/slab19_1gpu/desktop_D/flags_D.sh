#!/bin/bash
# prints the slab19D flags: M_main v3 + flags_slab19_block.env + ACP_SLAB_GATE_FAIL=0 (arm B) + desktop_C/flags_slab19C.env (arm C) +
# flags_slab19D.env (later lines win). Usage: flags_D.sh [KIT_DIR] [MM_FLAGS]
K=${1:-$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)}; MMF=${2:-$K/../M_main_1gpu/flags_M_main_v3.env}
grep -v "^#" $MMF; echo; grep -v "^#" $K/flags_slab19_block.env; echo; echo "ACP_SLAB_GATE_FAIL=0"; grep -v "^#" $K/desktop_C/flags_slab19C.env; echo
grep -v "^#" $K/flags_slab19D.env
