"""garage_down side starts: seen (scan raster, what the policy reads) vs physics (+ walls) on the start-to-first-nose path and 0.3 m to
each side; and the eval outcome."""
import json, math, sys, os, collections
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stair_align as SA
from build_stair_starts import Raster
cfg = json.load(open(sys.argv[1])); gt = json.load(open(cfg["goal_tiles"]["file"])); tw = gt.get("tile_walls") or {}
src = {t["name"]: t for t in gt["tiles"]}; phys = Raster(cfg["hmap_phys"]); scan = Raster(cfg["hmap"])
ev = {x["name"]: x for x in json.load(open(sys.argv[3]))["per_route"]}
T = [t for t in json.load(open(sys.argv[2]))["tiles"] if t["family"] == sys.argv[4]]
agg = collections.defaultdict(list)
for t in T:
    if t["name"] not in ev: continue
    s0 = src[t["info"]["ss_source"]]; W = tw.get((s0.get("info") or {}).get("tile_id"))
    sp = np.array(t["spawn"][:2]); w0 = np.array(t["route"][0][:2])
    hp = SA._patch(phys, list(s0.get("boxes") or []) + SA._walls_as_boxes(W), sp - 2, sp + 2)
    f = t["info"]["flight"]; u = np.array(f["u"]); n = np.array([-u[1], u[0]])
    P = np.array([sp + a * (w0 - sp) + b * n for a in np.linspace(0, 1, 20) for b in (-0.3, -0.15, 0, 0.15, 0.3)])
    d = scan(P[:, 0], P[:, 1]) - hp(P[:, 0], P[:, 1])
    side = "side" if abs(t["info"]["start_frac"]) >= 0.5 else "centre"
    agg[(side, ev[t["name"]]["wp"] == 0)].append(float(np.abs(d).max()))
for k, v in sorted(agg.items()):
    print("%-6s stuck_at_wp0=%s n=%d  max|seen-phys| p50 %.3f max %.3f" % (k[0], k[1], len(v), sorted(v)[len(v) // 2], max(v)))
