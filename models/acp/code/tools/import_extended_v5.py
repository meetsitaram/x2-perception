"""Extended map v5 add-on for ACP stage 3 (coordinator, 2026-11-26; user: "We need to start acp training as well").

Adds the four tile types the user asked for on 2026-11-26 (terrain-park extended_v5; its README) to the stage-3 terrain of
v2h, without touching what is there: stepping_stones (pillars over a pit, up / down steps, winding paths), nosed_stairs
(treads overhanging the riser), wedge_field (10 ft of packed wedges with trap gaps, an up-and-down ramp before it),
beam_pile (8 ft of 4x4s, some leaning on others) and real_stairs (thirteen kinds of stairs modelled on real places and on stair-design references). As import_extended.py does: each tile's floor raster plus every box /
mesh not in the raster goes into ONE height raster at 4 cm (by max), appended as new rows above the existing ones; one
goal tile per route (at most CAP routes per tile, up to 3 of them curved), family ext_<type>; the curved routes of
extended_v5 on the tiles the v2 import already placed are added too; waypoint and spawn heights read from the raster.

Limits of one raster (said to the user): an overhang becomes solid under it (the slot under a stair nosing, the space under
a leaning or bridging 4x4); stepping-stone gaps narrower than about 8 cm are one or two 4 cm cells.

    ~/acp_env/bin/python tools/import_extended_v5.py [CAP=6]
In : data/clips/hmap_ext_v2h_40mm.npz, data/goals/goal_tiles_v2c.json (the spawn-fixed tiles the paused s3_v2 trained on),
     cfg/stage3v2i_sets.json (its config), /mnt/filesystem-g4/data/terrains/extended_v5/*.{npz,json}
Out: data/clips/hmap_ext_v5_40mm.npz, data/goals/goal_tiles_v5.json, data/cfg/stage3v5_sets.json (generated: written under data/, not
     into the code folder; code is changed only in the repo and copied to the node, user rule 2026-11-27)
"""
import collections, json, math, os, sys
import numpy as np

T = os.environ.get("ACP_TRACK_DIR", "/mnt/filesystem-g4/tracks/acp")
E5 = os.environ.get("EXT5_DIR", "/mnt/filesystem-g4/data/terrains/extended_v5")
D, C = f"{T}/data", f"{T}/code/cfg"
CAP = int(sys.argv[1]) if len(sys.argv) > 1 else 8
CURVES = 3
X0, TL, RES = 40.0, 8.0, 0.04
rng = np.random.default_rng(20261126)


def quat_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


base = np.load(f"{D}/clips/hmap_ext_v2h_40mm.npz")
G0, gx0, gy0 = base["grid"], float(base["x0"]), float(base["y0"])
assert abs(float(base["res"]) - RES) < 1e-9
gt = json.load(open(f"{D}/goals/goal_tiles_v2c.json"))           # v2c = v2 with spawns moved off walls (s3_v2 trained on it)
# rows: one per (type, variant kind); stepping stones 5, the others one per variant index
ROWS = [("stepping_stones", k) for k in ("single_file", "two_rows", "zigzag", "winding", "winding_climb")]
ROWS += [("nosed_stairs", k) for k in ("over_and_down", "up_to_deck", "open_side")]
ROWS += [("wedge_field", v) for v in (0, 1, 2)] + [("beam_pile", v) for v in (0, 1, 2)]
ROWS += [("real_stairs", k) for k in ("stairwell", "grand_flare", "curved_base", "rough_concrete", "bleachers", "trail_timber", "roof_seams",
                                   "code_good", "steep_bad", "open_riser_deck", "patio_wide", "spiral", "winder", "home_nosed")]
# loose_debris: in this one raster the loose pieces can only be fixed bumps at their starting places (they move in the eval)
ROWS += [("loose_debris", k) for k in ("tile_yard", "paver_yard", "timber_yard", "mixed")]
ROWS += [("gauntlet", v) for v in (0, 1, 2)]                    # the chained obstacle course (2026-11-27)
ROWS += [("slopes", k) for k in ("driveway", "cross_slope", "rolling_hills", "mound", "berms")]   # driveways, hillsides, rounded hills (2026-11-27)
y_base = gy0 + G0.shape[1] * RES + 4.0                          # first new row: 4 m above the existing raster's top edge
ny_new = int(round((y_base - gy0 + len(ROWS) * TL) / RES)) + 1
G = np.zeros((max(G0.shape[0], int(round((X0 + 10 * TL - gx0) / RES)) + 1), ny_new), np.float32)
G[:G0.shape[0], :G0.shape[1]] = G0
xs = -3.99 + 0.02 * np.arange(400)
XX, YY = np.meshgrid(xs, xs, indexing="ij")
tiles, report = [], {}
cache = {}
for row, (typ, pick) in enumerate(ROWS):
    if typ not in cache:
        cache[typ] = (np.load(f"{E5}/{typ}.npz"), json.load(open(f"{E5}/{typ}.json")))
    z, meta = cache[typ]
    rep = report.setdefault(typ, collections.Counter())
    for t in meta["tiles"]:
        if (t.get("variant_kind") or t["variant"]) != pick and t["variant"] != pick:
            continue
        L, i = int(t["level"]), t["index"]
        h = z["height"][i].copy()
        for k in range(z["box_start"][i], z["box_start"][i + 1]):
            if z["box_in_raster"][k] or str(z["labels"][z["box_label"][k]]) == "stair_zone":
                continue                                    # stair_zone: a marker of where a flight is, never geometry (it showed as a solid block in the deploy sim, 2026-11-27)
            c, hh, R = z["box_center"][k], z["box_half"][k], quat_R(z["box_quat"][k])
            corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * hh @ R.T + c
            dx, dy = XX - c[0], YY - c[1]
            u = R[0, 0] * dx + R[1, 0] * dy; v = R[0, 1] * dx + R[1, 1] * dy
            ins = (np.abs(u) <= hh[0] + 0.01) & (np.abs(v) <= hh[1] + 0.01)
            if z["box_upright"][k]:
                h[ins] = np.maximum(h[ins], float(corners[:, 2].max()))
            else:                                               # slanted 4x4: its top along its length, not the highest corner everywhere
                ax = R[:, 0]; slope = ax[2] / max(math.hypot(ax[0], ax[1]), 1e-6)
                top = c[2] + abs(R[2, 2]) * hh[2] + abs(R[2, 1]) * hh[1] + u * slope
                h[ins] = np.maximum(h[ins], top[ins])
            rep["boxes"] += 1
        for k in range(z["mesh_start"][i], z["mesh_start"][i + 1]):
            if z["mesh_in_raster"][k]:
                continue
            c, hh = z["mesh_aabb_center"][k], z["mesh_aabb_half"][k]
            ins = (np.abs(XX - c[0]) <= hh[0]) & (np.abs(YY - c[1]) <= hh[1])
            h[ins] = np.maximum(h[ins], c[2] + hh[2]); rep["meshes"] += 1
        h4 = h.reshape(200, 2, 200, 2).max(axis=(1, 3))
        cx, cy = X0 + TL * L + TL / 2, y_base + TL * row + TL / 2
        ii, jj = int(round((cx - 4 + 0.02 - gx0) / RES)), int(round((cy - 4 + 0.02 - gy0) / RES))
        G[ii:ii + 200, jj:jj + 200] = np.maximum(G[ii:ii + 200, jj:jj + 200], h4)
        rep["tiles"] += 1
        # at most CAP routes per tile, up to CURVES of them curved (kind curve_*: arcs, S, loops, U-turns, weaves, spirals)
        cv = [k for k, q in enumerate(t["routes"]) if str(q.get("kind", "")).startswith("curve_")]
        ot = [k for k in range(len(t["routes"])) if k not in cv]
        cv = cv if len(cv) <= CURVES else rng.choice(cv, CURVES, replace=False).tolist()
        ot = ot if len(ot) <= CAP - len(cv) else rng.choice(ot, CAP - len(cv), replace=False).tolist()
        keep = sorted(cv + ot)
        for r_i in keep:
            r = t["routes"][r_i]
            pts = [r["start"][:2]] + r["waypoints"]
            # turns in place: each spot `at` lies on the leg pts[k+1] -> pts[k+2] (k = after_waypoint): a station there facing face_deg
            turns = collections.defaultdict(list)
            for u in r.get("turns_in_place", []):
                turns[int(u["after_waypoint"]) + 1].append(u)
            route = []
            for q in range(1, len(pts)):
                for u in sorted(turns.get(q - 1, []), key=lambda u: math.dist(u.get("at", pts[q - 1]), pts[q - 1])):
                    at = u.get("at", pts[q - 1])
                    route.append([at[0] + cx, at[1] + cy, 0.0, math.atan2(at[1] - pts[q - 1][1], at[0] - pts[q - 1][0]) if "at" in u else 0.0, 0.0])
                    route.append([at[0] + cx, at[1] + cy, 0.0, math.radians(u["face_deg"]), 1.0])
                route.append([pts[q][0] + cx, pts[q][1] + cy, 0.0, math.atan2(pts[q][1] - pts[q - 1][1], pts[q][0] - pts[q - 1][0]),
                              1.0 if q == len(pts) - 1 else 0.0])
            h0 = math.atan2(pts[1][1] - pts[0][1], pts[1][0] - pts[0][0])
            tiles.append(dict(name=f"ext5_{t['tile_id']}_r{r_i}", family=f"ext_{typ}", level=L, boxes=[], spawn=[pts[0][0] + cx, pts[0][1] + cy, 0.0, h0],
                              route=route, v_max=0.8, info=dict(source="extended_v5", tile_id=t["tile_id"], variant_kind=t.get("variant_kind"))))
            rep["routes"] += 1
# curved routes on the tiles the v2 import already placed (user, 2026-11-26, sketches: "add these kind of curved routes"): the
# curve_* routes of the same tile in extended_v5 (the v4k tiles are unchanged there), at the tile's place in the v2 raster.
# The tile centre: x from the level (X0 + 8 L + 4), y = the 8 m row the tile's spawn lies in.
OLD = ["single_beams", "beam_fields", "blocks", "wedges", "tight_spots", "log_corridors", "homes", "street_front", "stairs"]
v5 = {}
for typ in OLD:
    for t in json.load(open(f"{E5}/{typ}.json"))["tiles"]:
        v5[t["tile_id"]] = (typ, t)
placed = {}
for g in gt["tiles"]:
    tid = (g.get("info") or {}).get("tile_id")
    if g["family"].startswith("ext_") and tid in v5:
        placed[tid] = (X0 + TL * int(g["level"]) + TL / 2, TL * math.floor(g["spawn"][1] / TL) + TL / 2)
for tid, (cx, cy) in placed.items():
    typ, t = v5[tid]
    for r_i, r in enumerate(t["routes"]):
        if not str(r.get("kind", "")).startswith("curve_"):
            continue
        pts = [r["start"][:2]] + r["waypoints"]
        route = [[pts[q][0] + cx, pts[q][1] + cy, 0.0, math.atan2(pts[q][1] - pts[q - 1][1], pts[q][0] - pts[q - 1][0]),
                  1.0 if q == len(pts) - 1 else 0.0] for q in range(1, len(pts))]
        tiles.append(dict(name=f"ext5c_{tid}_r{r_i}", family=f"ext_{typ}", level=int(t["level"]), boxes=[],
                          spawn=[pts[0][0] + cx, pts[0][1] + cy, 0.0, r["start"][2]], route=route, v_max=0.8,
                          info=dict(source="extended_v5", tile_id=tid, variant_kind=t.get("variant_kind"), kind=r["kind"])))
        report.setdefault("curves on v2 tiles", collections.Counter())["routes"] += 1
# turns in place on the existing extended-map routes too (user, 2026-11-26: "Add in place turns"): for TURN_SHARE of the
# ext_* goal tiles of v2, a copy with a station at one inner waypoint facing travel +- 60-180 deg (by level)
TURN_SHARE = float(os.environ.get("TURN_SHARE", "0.3"))
for g in gt["tiles"]:
    if not g["family"].startswith("ext_") or len(g["route"]) < 2 or rng.random() >= TURN_SHARE:
        continue
    # the toughest standable spot on the route (user: "In tough spots too like on stairs in wedges etc"): ground within 0.24 m
    # varying >= 4 cm, within 8 cm <= 8 cm, not below the median around it; else an inner waypoint
    pts = [g["spawn"][:2]] + [w[:2] for w in g["route"]]
    best = None
    for leg, (a_, b_) in enumerate(zip(pts[:-1], pts[1:])):
        m_ = max(1, int(math.dist(a_, b_) / 0.08))
        for j_ in range(m_):
            u_ = j_ / m_; x_, y_ = a_[0] + u_ * (b_[0] - a_[0]), a_[1] + u_ * (b_[1] - a_[1])
            i_, k_ = int(round((x_ - gx0) / RES)), int(round((y_ - gy0) / RES))
            if not (6 <= i_ < G.shape[0] - 6 and 6 <= k_ < G.shape[1] - 6):
                continue
            pa, ft = G[i_ - 6:i_ + 7, k_ - 6:k_ + 7], G[i_ - 2:i_ + 3, k_ - 2:k_ + 3]
            rv = float(pa.max() - pa.min())
            if rv >= 0.04 and float(ft.max() - ft.min()) <= 0.08 and G[i_, k_] >= float(np.median(pa)) - 0.05:
                sc = rv + float(G[i_, k_]) + rng.uniform(0, 0.03)
                if best is None or sc > best[0]:
                    best = (sc, leg, x_, y_, math.atan2(b_[1] - a_[1], b_[0] - a_[0]))
    mag = math.radians(min(180.0, 60.0 + g["level"] * 13.3 * rng.uniform(0.8, 1.2))) * rng.choice((-1, 1))
    rt = [list(v) for v in g["route"]]
    if best is not None:
        _, leg, x_, y_, hd = best
        rt[leg:leg] = [[x_, y_, 0.0, hd, 0.0], [x_, y_, 0.0, math.atan2(math.sin(hd + mag), math.cos(hd + mag)), 1.0]]
    else:
        k = int(rng.integers(0, len(g["route"]) - 1)); w = g["route"][k]
        rt.insert(k + 1, [w[0], w[1], w[2], math.atan2(math.sin(w[3] + mag), math.cos(w[3] + mag)), 1.0])
    tiles.append(dict(g, name=g["name"] + "_tip", route=rt, info=dict(g.get("info", {}), kind="turn_in_place")))
    report.setdefault("ext_v2 turn copies", collections.Counter())["routes"] += 1
for t in tiles:
    for w in t["route"] + [t["spawn"]]:
        w[2] = float(G[int(round((w[0] - gx0) / RES)), int(round((w[1] - gy0) / RES))])
out = dict(gt)
out["tiles"] = gt["tiles"] + tiles
out["families"] = list(gt["families"]) + [f"ext_{t}" for t in ("stepping_stones", "nosed_stairs", "wedge_field", "beam_pile", "real_stairs", "loose_debris", "gauntlet", "slopes")]
out["note"] = gt["note"] + (f" | v5 (2026-11-26, tools/import_extended_v5.py): + terrain-park extended_v5 stepping_stones, nosed_stairs, "
                            f"wedge_field, beam_pile, real_stairs, loose_debris, gauntlet, slopes as rows above the v2h raster; at most {CAP} routes per tile")
json.dump(out, open(f"{D}/goals/goal_tiles_v5.json", "w"))
np.savez_compressed(f"{D}/clips/hmap_ext_v5_40mm.npz", grid=G, x0=np.float64(gx0), y0=np.float64(gy0), res=np.float64(RES))
c = json.load(open(f"{C}/stage3v2i_sets.json"))
c["hmap"] = "hmap_ext_v5_40mm.npz"; c["goal_tiles"] = dict(c["goal_tiles"], file=f"{D}/goals/goal_tiles_v5.json")
c["note"] = "stage 3 v5 (2026-11-27, tools/import_extended_v5.py): stage3v2i (goal tiles v2c) + extended_v5 rows. | " + c["note"]
if c.get("armfix") and not os.path.isabs(c["armfix"]):           # data.py reads it next to the config: the config now lives in data/cfg
    c["armfix"] = f"{C}/{c['armfix']}"
os.makedirs(f"{D}/cfg", exist_ok=True)
json.dump(c, open(f"{D}/cfg/stage3v5_sets.json", "w"), indent=1)
print(f"raster {G0.shape} -> {G.shape}, new rows from y = {y_base:.1f} m; goal tiles {len(gt['tiles'])} + {len(tiles)}")
for k, v in report.items():
    print(k, dict(v))
