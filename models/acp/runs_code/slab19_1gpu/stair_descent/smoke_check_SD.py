"""slab19SD in-run smoke (the run's own first 30-40 iterations, 1 GPU): smoke_check_SD.py RUN START_IT. Pass =
- no Traceback / nan in train.out; >= 30 metric rows after START_IT;
- "[stair_align] N clips with M flights" with N > 0; "[phase2]" line; raw/goal/stair_yaw and p2/all/dist_p90 in the last rows;
- descent terms live: raw/goal/sd_over, sd_share, sd_stall, dbg_sd_n, dbg_sd_edge logged; dbg_sd_n > 0 and dbg_sd_edge > 0 in some of
  the last 30 rows (landings judged, the edge timer runs); p2/all/bad_dsup_share logged;
- no NaN / inf in any logged value of the last rows;
- if latest.pt is newer than the start, its planner differs from ckpt_start.pt (planner trains)."""
import json
import math
import re
import sys

import torch

R, S = sys.argv[1], int(sys.argv[2])
bad = []
txt = open(R + "/train.out", errors="replace").read()
if "Traceback" in txt:
    bad.append("Traceback in train.out")
if re.search(r"\bnan\b", txt):
    bad.append("nan in train.out")
m = re.search(r"\[stair_align\] (\d+) clips with (\d+) flights", txt)
if not m or int(m.group(1)) == 0:
    bad.append("no [stair_align] clips line")
if "[phase2]" not in txt:
    bad.append("no [phase2] line")
rows = [json.loads(x) for x in open(R + "/metrics.jsonl") if x.strip()]
rows = [r for r in rows if r.get("it", 0) > S]
print("metrics rows after start:", len(rows))
if len(rows) < 30:
    bad.append("only %d rows" % len(rows))
last = rows[-30:]
for k in ("raw/goal/stair_yaw", "p2/all/dist_p90", "raw/goal/sd_over", "raw/goal/sd_share", "raw/goal/sd_stall", "raw/goal/dbg_sd_n",
          "raw/goal/dbg_sd_edge"):
    if not last or k not in last[-1]:
        bad.append("missing " + k)
dn = [r.get("raw/goal/dbg_sd_n", 0) for r in last]; de = [r.get("raw/goal/dbg_sd_edge", 0) for r in last]
print("dbg_sd_n max %.4g, dbg_sd_edge max %.4g, last sd_over %.4g sd_share %.4g sd_stall %.4g, p2 bad_dsup_share %s" % (
    max(dn or [0]), max(de or [0]), last[-1].get("raw/goal/sd_over", 0) if last else 0, last[-1].get("raw/goal/sd_share", 0) if last else 0,
    last[-1].get("raw/goal/sd_stall", 0) if last else 0, last[-1].get("p2/all/bad_dsup_share") if last else None))
if max(dn or [0]) <= 0:
    bad.append("no descent landings judged")
if max(de or [0]) <= 0:
    bad.append("edge timer never ran")
if last and not any(k.endswith("bad_dsup_share") for k in last[-1]):
    bad.append("no p2 bad_dsup_share")
for r in last:
    for k, v in r.items():
        if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
            bad.append("nan/inf " + k); break
try:
    a = torch.load(R + "/latest.pt", map_location="cpu", weights_only=False); b = torch.load(R + "/ckpt_start.pt", map_location="cpu", weights_only=False)
    if int(a.get("it", 0)) > S:
        same = all(torch.equal(a["planner"][k], b["planner"][k]) for k in a["planner"])
        print("latest.pt it %d, planner identical to start: %s" % (int(a.get("it", 0)), same))
        if same:
            bad.append("planner not training")
except Exception as e:  # noqa: BLE001
    print("checkpoint check skipped:", repr(e)[:200])
print("last row it", last[-1].get("it") if last else None)
print("SMOKE_SD_OK" if not bad else "SMOKE_SD_FAILED: " + "; ".join(sorted(set(bad))[:8]))
sys.exit(1 if bad else 0)
