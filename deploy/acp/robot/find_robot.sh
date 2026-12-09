#!/usr/bin/env bash
# find_robot.sh: find the X2's PC2 on the local network (its address changes on every boot / network) by scanning the /24
# for SSH and matching PC2's host key. Read-only. Prints the address.     bash find_robot.sh [SUBNET_PREFIX e.g. 192.168.1]
FP="SHA256:SNyDIalux2A2SViHWMovaDb/E2N38AUF+1XEZbLgM9A"      # PC2's ED25519 host key (ssh-keygen -lf of its host key)
IF=$(ip -4 route show default 2>/dev/null | awk '{print $5; exit}')
NET="${1:-$(ip -4 -o addr show "$IF" 2>/dev/null | awk '{print $4; exit}' | cut -d/ -f1 | cut -d. -f1-3)}"
[ -z "$NET" ] && NET="$(ipconfig getifaddr en0 2>/dev/null | cut -d. -f1-3)"     # macOS
[ -z "$NET" ] && { echo "cannot tell the local network; pass the first three numbers: bash $0 <a.b.c>"; exit 1; }
echo "scanning $NET.0/24 for PC2 ..." >&2
tmp=$(mktemp)
for i in $(seq 2 254); do
  ( timeout 1 bash -c "</dev/tcp/$NET.$i/22" 2>/dev/null &&
    ssh-keyscan -T 3 -t ed25519 "$NET.$i" 2>/dev/null | ssh-keygen -lf - 2>/dev/null | grep -q "$FP" && echo "$NET.$i" >> "$tmp" ) &
done
wait
if [ -s "$tmp" ]; then cat "$tmp"; rm -f "$tmp"; else rm -f "$tmp"; echo "PC2 not found on $NET.0/24 (robot off, still booting, or on another network)" >&2; exit 1; fi
