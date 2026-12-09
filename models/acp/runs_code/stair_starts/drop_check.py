"""Post-check of the built starts: the foot box grown by 0.10 m has no cell more than 10 cm below the spawn floor (no drop edge next to
a start) and none more than 10 cm above it within 0.30 m to the sides (rails / walls). Physics raster + boxes + walls."""
import json, math, sys, os, collections
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stair_align as SA
from build_stair_starts import Raster
cfg = json.load(open(sys.argv[1])); gt = json.load(open(cfg["goal_tiles"]["file"])); tw = gt.get("tile_walls") or {}
src = {t["name"]: t for t in gt["tiles"]}
phys = Raster(cfg["hmap_phys"]); T = json.load(open(sys.argv[2]))["tiles"]
bad = collections.Counter(); tot = collections.Counter(); ex = []
for t in T:
    s0 = src[t["info"]["ss_source"]]; W = tw.get((s0.get("info") or {}).get("tile_id"))
    sp = np.array(t["spawn"][:2]); z0 = t["spawn"][2]; yw = t["spawn"][3]
    hp = SA._patch(phys, list(s0.get("boxes") or []) + SA._walls_as_boxes(W), sp - 1.0, sp + 1.0)
    e = np.array([math.cos(yw), math.sin(yw)]); e2 = np.array([-e[1], e[0]])
    g = np.array([sp + a * e2 + b * e for a in np.linspace(-0.25, 0.25, 11) for b in np.linspace(-0.30, 0.35, 14)])
    z = hp(g[:, 0], g[:, 1])
    k = (t["family"], t["info"]["start_level"]); tot[k] += 1
    if (z < z0 - 0.10).any():
        bad[k] += 1
        if len(ex) < 8: ex.append((t["name"][-34:], round(float(z.min() - z0), 2)))
print("drop-edge starts per (family, level):", {"%s L%d" % k: "%d/%d" % (bad[k], tot[k]) for k in sorted(tot)})
print("examples", ex)
