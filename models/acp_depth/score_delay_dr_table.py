"""Tables from score_delay_dr.sh:  python3 models/acp_depth/score_delay_dr_table.py <student dir> [<student dir> ...]"""
import csv
import glob
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
for S in sys.argv[1:]:
    O = os.path.join(S, "dr")
    print("== %s" % S)
    for tag in ("clean_d0", "noisy_d0", "noisy_d60-120", "rel_noisy_d60-120"):
        r = [t for f in sorted(glob.glob("%s/%s_2*/results.json" % (O, tag))) for t in json.load(open(f))]
        if r:
            print("  apparatus %-18s %2d / %2d success, %2d clean" % (tag, sum(bool(t["success"]) for t in r), len(r), sum(bool(t.get("clean")) for t in r)))
    for pair in ("new", "rel"):
        for d in (0, 80, 120):
            D = "%s/log_%s_d%d/train/acp_log_L2" % (O, pair, d)
            if not os.path.exists(D + "/results.json"):
                continue
            r = json.load(open(D + "/results.json"))
            hit = {e["seed"] for e in csv.DictReader(open(D + "/events.csv")) if e["kind"] == "foot_side" and e["class"] == "4x4"}
            print("  4x4 log, pair %s, delay %3d ms: %2d walks, %2d success, %2d clean, %2d with a 4x4 foot strike, penalty %.2f"
                  % (pair, d, len(r), sum(bool(t["success"]) for t in r), sum(bool(t.get("clean")) for t in r), len(hit),
                     sum(t.get("stumble_penalty", 0) for t in r) / max(len(r), 1)))
    dirs = [d for d in ("%s/shadow_d%d/maps" % (O, d) for d in (0, 80, 120)) if os.path.isdir(d)]
    if dirs:
        for d in dirs:
            out = subprocess.run([sys.executable, os.path.join(HERE, "shadow_error.py"), d], capture_output=True, text=True).stdout.strip()
            print("  %s: %s" % (d.split("/")[-2], " ".join(out.split()[1:])))
