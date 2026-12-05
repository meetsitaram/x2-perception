"""r2 cfg = the running cfg (ft_s3_mix_rs.json) with the v5w rasters, the r2 goal tiles and the v5w wall-slot count; nothing else changes.
    python tools/ft_r2_make_cfg.py <running cfg> <out cfg> <r2 goal tiles> <wall_slots>"""
import json
import os
import sys

src, out, gt, ws = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
tag = sys.argv[5] if len(sys.argv) > 5 else "v5w"
c = json.load(open(src))
c["goal_tiles"] = dict(c["goal_tiles"], file=gt)
c["hmap"], c["hmap_phys"], c["props_goal_tiles"], c["wall_slots"] = f"hmap_ext_{tag}_40mm.npz", f"hmap_ext_{tag}_phys_40mm.npz", gt, ws
c["note"] = c["note"] + (f" | restart package (2026-12-01, ops_g8/fresh/ft_switch_r2.sh): data {tag} (riser fix: no box past its source cells + 3 cm), goal tiles {os.path.basename(gt)}")
json.dump(c, open(out + ".tmp", "w"), indent=1)
os.replace(out + ".tmp", out)
print("cfg", out, {k: c[k] for k in ("hmap", "hmap_phys", "wall_slots", "props_goal_tiles")})
