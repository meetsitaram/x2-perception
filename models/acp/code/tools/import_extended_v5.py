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
ROWS = [("stepping_stones", k) for k in ("pillar_grid", "scattered", "planks", "footprints", "winding_climb")]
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
# Tall things are solid shapes in the physics, not height-field columns (user, 2026-11-27, after the replays of failed training
# walks: a foot against a wall cell column, or on a rail drawn as a wall from the floor up, sinks in and the episode ends as a
# "contact deeper than 5 cm" simulator fault; "you have permission to make code changes now. go ahead and fix that"; and
# walls / rails must stay in training: "those are important so real world data doesn't end up OOD").
# Per source tile two rasters and a box list:
#   scan raster   everything, as before: what the planner's and the tracker's height scans read
#   physics raster  the floor and what is low: boxes not in the source raster go in only if they are not TALL
#   walls         the TALL boxes with their real shape (centre, half extents, quaternion): the env places them per world
# TALL: not in the source raster, fixed (no mass), not a 4x4 or a stair nosing board, top 0.45 m or more above the floor under it
# (walls, rails, posts, benches, bushes, door leaves, furniture, the homes' tall blocks).
G_PHYS = G.copy()
TILE_WALLS = {}
KEEP_IN_RASTER = ("beam", "stair_step")


def stamp_tile(z, i):
    """(scan raster, physics raster) at 2 cm (400 x 400) and the tile's tall boxes [(centre, half, quat wxyz)] in tile coordinates."""
    floor = z["height"][i]
    h = floor.copy(); hp = floor.copy(); walls = []; n = 0
    for k in range(z["box_start"][i], z["box_start"][i + 1]):
        lab = str(z["labels"][z["box_label"][k]])
        if z["box_in_raster"][k] or lab in ("stair_zone", "door_header"):
            continue                                    # door_header: left out as in import_extended.py (the doorway stays open); stair_zone: a marker of where a flight is, never geometry (it showed as a solid block in the deploy sim, 2026-11-27)
        c, hh, R = z["box_center"][k], z["box_half"][k], quat_R(z["box_quat"][k])
        corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * hh @ R.T + c
        dx, dy = XX - c[0], YY - c[1]
        u = R[0, 0] * dx + R[1, 0] * dy; v = R[0, 1] * dx + R[1, 1] * dy
        ins = (np.abs(u) <= hh[0] + 0.01) & (np.abs(v) <= hh[1] + 0.01)
        if z["box_upright"][k]:
            top = np.full(h.shape, float(corners[:, 2].max()), np.float32)
        else:                                               # slanted box (leaning 4x4, sloping handrail): its top along its length
            # hh[0] is half the length ALONG THE SLOPE; on the ground it covers hh[0] * cos(pitch). Until 2026-11-27 the
            # footprint used |u| <= hh[0] with u = ground distance * cos(pitch), so a 38 deg handrail reached 24 cm past each
            # end, onto the stair landings (user: "why is there an obstacle in the middle of stair resting place").
            ax = R[:, 0]; cosp = max(math.hypot(ax[0], ax[1]), 1e-6); sg = u / cosp      # sg: distance along the ground from the centre
            ins = (np.abs(sg) <= hh[0] * cosp + 0.01) & (np.abs(v) <= hh[1] + 0.01)
            top = (c[2] + abs(R[2, 2]) * hh[2] + abs(R[2, 1]) * hh[1] + sg * (ax[2] / cosp)).astype(np.float32)
        if not ins.any():
            continue
        loose = "box_mass" in z.files and float(z["box_mass"][k]) > 0
        tall = (not loose) and not any(lab == q or lab.endswith(":" + q) for q in KEEP_IN_RASTER) and float(corners[:, 2].max()) - float(floor[ins].min()) >= 0.45
        h[ins] = np.maximum(h[ins], top[ins])
        if tall:
            walls.append((c.astype(float).tolist(), hh.astype(float).tolist(), [float(q) for q in z["box_quat"][k]]))
        else:
            hp[ins] = np.maximum(hp[ins], top[ins])
        n += 1
    for k in range(z["mesh_start"][i], z["mesh_start"][i + 1]):
        if z["mesh_in_raster"][k]:
            continue
        c, hh = z["mesh_aabb_center"][k], z["mesh_aabb_half"][k]
        ins = (np.abs(XX - c[0]) <= hh[0]) & (np.abs(YY - c[1]) <= hh[1])
        h[ins] = np.maximum(h[ins], c[2] + hh[2]); hp[ins] = np.maximum(hp[ins], c[2] + hh[2])
    return h, hp, walls, n


for row, (typ, pick) in enumerate(ROWS):
    if typ not in cache:
        cache[typ] = (np.load(f"{E5}/{typ}.npz"), json.load(open(f"{E5}/{typ}.json")))
    z, meta = cache[typ]
    rep = report.setdefault(typ, collections.Counter())
    for t in meta["tiles"]:
        if (t.get("variant_kind") or t["variant"]) != pick and t["variant"] != pick:
            continue
        L, i = int(t["level"]), t["index"]
        h, hp, walls, nb = stamp_tile(z, i)
        rep["boxes"] += nb; rep["walls"] += len(walls)
        h4 = h.reshape(200, 2, 200, 2).max(axis=(1, 3))
        cx, cy = X0 + TL * L + TL / 2, y_base + TL * row + TL / 2
        ii, jj = int(round((cx - 4 + 0.02 - gx0) / RES)), int(round((cy - 4 + 0.02 - gy0) / RES))
        G[ii:ii + 200, jj:jj + 200] = np.maximum(G[ii:ii + 200, jj:jj + 200], h4)
        G_PHYS[ii:ii + 200, jj:jj + 200] = np.maximum(G_PHYS[ii:ii + 200, jj:jj + 200], hp.reshape(200, 2, 200, 2).max(axis=(1, 3)))
        TILE_WALLS[t["tile_id"]] = [[c[0] + cx, c[1] + cy, c[2]] + hh + q for c, hh, q in walls]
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
# The rows the v2 import placed (homes, tight spots, stairs with side walls, street front ...): their walls are baked into the base
# raster. Rebuild each tile from its source (extended_v1; stairs straight / L / U from the inset set) with the same split; it is
# used only if the rebuilt scan raster equals the base raster's patch (so the source really is the tile that was placed).
TR = os.path.dirname(E5.rstrip("/"))
SRC = [f"{TR}/extended_v1_2_stairs_inset", f"{TR}/extended_v1"]
old_cache = {}
def old_tile(typ, tid):
    for d in (SRC if typ == "stairs" else SRC[1:]):
        key = (d, typ)
        if key not in old_cache:
            old_cache[key] = (np.load(f"{d}/{typ}.npz"), {m["tile_id"]: m for m in json.load(open(f"{d}/{typ}.json"))["tiles"]}) if os.path.exists(f"{d}/{typ}.npz") else None
        if old_cache[key] and tid in old_cache[key][1]:
            yield old_cache[key][0], old_cache[key][1][tid]
orep = report.setdefault("v2 rows: tall things to boxes", collections.Counter())
for tid, (cx, cy) in placed.items():
    typ = v5[tid][0]
    ii, jj = int(round((cx - 4 + 0.02 - gx0) / RES)), int(round((cy - 4 + 0.02 - gy0) / RES))
    patch = G0[ii:ii + 200, jj:jj + 200]
    done = False
    for z_, m_ in old_tile(typ, tid):
        h, hp, walls, _ = stamp_tile(z_, m_["index"])
        h4 = h.reshape(200, 2, 200, 2).max(axis=(1, 3))
        if patch.shape == h4.shape and float((np.abs(h4 - patch) <= 0.05).mean()) >= 0.985:
            if walls:
                G_PHYS[ii:ii + 200, jj:jj + 200] = hp.reshape(200, 2, 200, 2).max(axis=(1, 3))
                TILE_WALLS[tid] = [[c[0] + cx, c[1] + cy, c[2]] + hh + q for c, hh, q in walls]
            orep["tiles rebuilt"] += 1; orep["walls"] += len(walls); done = True
            break
    if not done:
        orep["tiles left as they are (source does not match the placed raster): " + typ] += 1
for t in tiles:
    for w in t["route"] + [t["spawn"]]:
        w[2] = float(G_PHYS[int(round((w[0] - gx0) / RES)), int(round((w[1] - gy0) / RES))])
# No route may have a wall on its line (user, 2026-11-27: "make sure our routes are not something that have no possible path
# forward and be considered as failures"). On the finished raster: a leg is blocked when a point on it stands more than 0.6 m
# above both of its ends behind an abrupt face of 0.45 m or more (a wall, a tall block, a rail; gaps and drops go down, a stair
# ends higher, ramps and humps rise gradually, low debris is stepped over: those pass).
# Found that way: 13 tight-spots and 10 homes routes whose spawn the 2026-11-14 spawn fix (v2c) had moved to the far side of a
# wall. A blocked v2c tile is replaced by its v2 version (the spawn before that fix) if that one is clear; otherwise dropped.
def blocked(t):
    pts = [t["spawn"][:2]] + [w[:2] for w in t["route"]]
    for a, b in zip(pts[:-1], pts[1:]):
        n = max(2, int(math.dist(a, b) / 0.02)); k = np.arange(n + 1) / n
        ii = np.clip(np.round((a[0] + (b[0] - a[0]) * k - gx0) / RES).astype(int), 0, G.shape[0] - 1)
        jj = np.clip(np.round((a[1] + (b[1] - a[1]) * k - gy0) / RES).astype(int), 0, G.shape[1] - 1)
        hs = G[ii, jj]
        if float(hs.max()) > max(float(hs[0]), float(hs[-1])) + 0.6 and float(np.diff(hs).max()) >= 0.45:
            return True                                   # 0.6 m above both ends, reached by an abrupt face: not a ramp, a hump or a low piece to step over
    return False
v2 = {t["name"]: t for t in json.load(open(f"{D}/goals/goal_tiles_v2.json"))["tiles"]} if os.path.exists(f"{D}/goals/goal_tiles_v2.json") else {}
kept, feas = [], collections.Counter()
for t in gt["tiles"] + tiles:
    if not blocked(t):
        kept.append(t); continue
    alt = v2.get(t["name"])
    if alt is not None and not blocked(alt):
        kept.append(alt); feas["restored to the v2 spawn: " + t["family"]] += 1
    else:
        feas["dropped: " + t["family"]] += 1
report["routes with a wall on the line"] = feas
lvl = collections.Counter((t["family"], t["level"]) for t in kept)
missing = [(f, l) for f in sorted({t["family"] for t in kept}) for l in range(10) if lvl[(f, l)] == 0]
assert not missing, "a family has a level with no route left: %s" % missing[:8]
out = dict(gt)
out["tiles"] = kept
out["tile_walls"] = TILE_WALLS                                  # per source tile id: tall boxes [cx, cy, cz, hx, hy, hz, qw, qx, qy, qz], world frame
nw = sorted(len(v) for v in TILE_WALLS.values())
report["walls per tile"] = dict(tiles_with_walls=sum(1 for v in nw if v), median=nw[len(nw) // 2] if nw else 0, max=nw[-1] if nw else 0, total=sum(nw))
out["families"] = list(gt["families"]) + [f"ext_{t}" for t in ("stepping_stones", "nosed_stairs", "wedge_field", "beam_pile", "real_stairs", "loose_debris", "gauntlet", "slopes")]
out["note"] = gt["note"] + (f" | v5 (2026-11-26, tools/import_extended_v5.py): + terrain-park extended_v5 stepping_stones, nosed_stairs, "
                            f"wedge_field, beam_pile, real_stairs, loose_debris, gauntlet, slopes as rows above the v2h raster; at most {CAP} routes per tile")
json.dump(out, open(f"{D}/goals/goal_tiles_v5.json", "w"))
np.savez_compressed(f"{D}/clips/hmap_ext_v5_40mm.npz", grid=G, x0=np.float64(gx0), y0=np.float64(gy0), res=np.float64(RES))
np.savez_compressed(f"{D}/clips/hmap_ext_v5_phys_40mm.npz", grid=G_PHYS, x0=np.float64(gx0), y0=np.float64(gy0), res=np.float64(RES))
c = json.load(open(f"{C}/stage3v2i_sets.json"))
c["hmap_phys"] = "hmap_ext_v5_phys_40mm.npz"                      # physics: floor and low things; "hmap" stays the scan raster (everything)
c["wall_slots"] = int(min(96, max([len(v) for v in TILE_WALLS.values()] + [1])))
c["hmap"] = "hmap_ext_v5_40mm.npz"; c["goal_tiles"] = dict(c["goal_tiles"], file=f"{D}/goals/goal_tiles_v5.json")
c["note"] = "stage 3 v5 (2026-11-27, tools/import_extended_v5.py): stage3v2i (goal tiles v2c) + extended_v5 rows. | " + c["note"]
if c.get("armfix") and not os.path.isabs(c["armfix"]):           # data.py reads it next to the config: the config now lives in data/cfg
    c["armfix"] = f"{C}/{c['armfix']}"
os.makedirs(f"{D}/cfg", exist_ok=True)
json.dump(c, open(f"{D}/cfg/stage3v5_sets.json", "w"), indent=1)
print(f"raster {G0.shape} -> {G.shape}, new rows from y = {y_base:.1f} m; goal tiles {len(gt['tiles'])} + {len(tiles)}, kept {len(kept)}")
for k, v in report.items():
    print(k, dict(v))
