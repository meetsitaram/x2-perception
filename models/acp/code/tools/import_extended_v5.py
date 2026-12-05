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
E5_TRAIN = os.environ.get("EXT5_TRAIN_DIR", os.path.dirname(E5.rstrip("/")) + "/extended_v5_train")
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
# stepping stones levels 10-19 (the training set has twenty rungs: user, 2026-11-28, "For these like 20 levels of difficulty"): five
# more rows at the end (existing rows keep their places), level L at x of level L - 10; family ext_stepping_stones, level L
ROWS += [("stepping_stones", (k, "hi")) for k in ("pillar_grid", "scattered", "planks", "footprints", "winding_climb")]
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
G_STAND = G.copy()                                              # spawn / waypoint heights: floor + low boxes (no walls)
TILE_WALLS = {}
KEEP_IN_RASTER = ("beam", "stair_step")


# Stepping stones as solid boxes (user, 2026-11-28: "Go"): in the 4 cm physics raster a stone's edge and a 5 cm gap are one-cell
# slopes; feet near them were pushed > 5 cm deep and 59 % of stepping-stone episodes ended in a simulator fault (fault_by_family,
# 27,500). Their stones and platforms go to the per-world wall boxes with their real size and yaw; the physics raster of those tiles
# is the pit floor; the scan raster (what the robot sees) keeps everything.
STONES_AS_BOXES = os.environ.get("STONES_AS_BOXES", "1") == "1"
# Every box as a solid box (user, 2026-11-28: "fix these weird sim bugs"): check 3 (fault_by_family 28,500, stones as boxes, walls
# colliding) still ended 62-92 % of beam pile, nosed stairs, gauntlet, loose debris episodes in a "depth" fault (a contact > 5 cm
# deep), all at height-field edges: in the 4 cm physics raster a 4x4, a tread or a block edge is a one-cell slope, and MuJoCo's
# height-field collider pushes a sole sphere into it (and runs out of contacts: "height field collision overflow"). The original
# families (props as real boxes) end 0 % in a fault. So every box of a tile - fixed or loose (fixed at its starting place, as the
# raster had it), in the source raster or not - goes to the per-world boxes with its real shape; the physics raster keeps only the
# ground and what is not a box (meshes, round pipes, raster-only shapes). Left out as before: ground, stair_zone, door_header.
# docs/TROUBLESHOOTING_SIM.md has the rule and the checks.
SOLID_BOXES = os.environ.get("SOLID_BOXES", "1") == "1"
NOT_GEOMETRY = ("stair_zone", "door_header")
# SOLID_EVERYTHING=1 (default; 2026-11-30, user: "include every detail we have in the terrain maps and tiles including walls, side
# rails, shrubs on the hills, everything"): in the solid conversion only stair_zone (an annotation, no geometry) is left out; door
# headers become boxes too. Right wedges become solid boxes in solid_prims (SOLID_WEDGE=1), no longer raster top + risers.
SOLID_EVERYTHING = os.environ.get("SOLID_EVERYTHING", "1") == "1"
NOT_GEOMETRY_SOLID = ("stair_zone",)


def box_top(z, k):
    """(footprint mask, top height per cell) of box k on the 2 cm tile grid; footprint grown 1 cm."""
    c, hh, R = z["box_center"][k], z["box_half"][k], quat_R(z["box_quat"][k])
    corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * hh @ R.T + c
    dx, dy = XX - c[0], YY - c[1]
    u = R[0, 0] * dx + R[1, 0] * dy; v = R[0, 1] * dx + R[1, 1] * dy
    if z["box_upright"][k]:
        return (np.abs(u) <= hh[0] + 0.01) & (np.abs(v) <= hh[1] + 0.01), np.full(XX.shape, float(corners[:, 2].max()), np.float32)
    ax = R[:, 0]; cosp = max(math.hypot(ax[0], ax[1]), 1e-6); sg = u / cosp
    return ((np.abs(sg) <= hh[0] * cosp + 0.01) & (np.abs(v) <= hh[1] + 0.01),
            (c[2] + abs(R[2, 2]) * hh[2] + abs(R[2, 1]) * hh[1] + sg * (ax[2] / cosp)).astype(np.float32))


def stamp_tile(z, i, stones_as_boxes=False, solid=None):
    """(scan raster, physics raster) at 2 cm (400 x 400), the tile's solid boxes [(centre, half, quat wxyz)] in tile coordinates,
    the box count, and the stand raster (floor + every box that is not TALL: the heights of spawns and waypoints)."""
    solid = SOLID_BOXES if solid is None else solid
    floor = z["height"][i]
    h = floor.copy(); hp = (np.zeros_like(floor) if stones_as_boxes else floor.copy()); hs = floor.copy(); walls = []; n = 0
    lab_of = lambda k: str(z["labels"][z["box_label"][k]])
    gk = [k for k in range(z["box_start"][i], z["box_start"][i + 1]) if lab_of(k) == "ground"]
    g_top = float(z["box_center"][gk[0]][2] + z["box_half"][gk[0]][2]) if gk else 0.0
    cyl = lambda k: "box_shape" in z.files and int(z["box_shape"][k]) == 1
    if solid:                                           # in-raster boxes leave the physics raster: their cells go down to the ground
        for k in range(z["box_start"][i], z["box_start"][i + 1]):
            if z["box_in_raster"][k] and lab_of(k) not in ("ground",) + NOT_GEOMETRY and not cyl(k):
                ins, top = box_top(z, k)
                ins = ins & (np.abs(floor - top) <= 0.03)
                hp[ins] = np.minimum(hp[ins], g_top)
    for k in range(z["box_start"][i], z["box_start"][i + 1]):
        lab = lab_of(k)
        if lab == "ground" or lab in NOT_GEOMETRY:
            continue                                    # door_header: left out as in import_extended.py (the doorway stays open); stair_zone: a marker of where a flight is, never geometry (it showed as a solid block in the deploy sim, 2026-11-27)
        if (stones_as_boxes and lab in ("stone", "platform")) or (solid and not cyl(k)):
            walls.append((z["box_center"][k].astype(float).tolist(), z["box_half"][k].astype(float).tolist(), [float(q) for q in z["box_quat"][k]]))
            n += 1
            if z["box_in_raster"][k]:
                continue
            ins, top = box_top(z, k)                   # not in the source raster: into the scan raster, and the stand raster if low
            c = z["box_center"][k]; corners_top = float(top[ins].max()) if ins.any() else 0.0
            if ins.any():
                h[ins] = np.maximum(h[ins], top[ins])
                loose = "box_mass" in z.files and float(z["box_mass"][k]) > 0
                if loose or any(lab == q or lab.endswith(":" + q) for q in KEEP_IN_RASTER) or corners_top - float(floor[ins].min()) < 0.45:
                    hs[ins] = np.maximum(hs[ins], top[ins])
            continue
        if z["box_in_raster"][k]:
            continue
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
            hp[ins] = np.maximum(hp[ins], top[ins]); hs[ins] = np.maximum(hs[ins], top[ins])
        n += 1
    for k in range(z["mesh_start"][i], z["mesh_start"][i + 1]):
        if z["mesh_in_raster"][k]:
            continue
        c, hh = z["mesh_aabb_center"][k], z["mesh_aabb_half"][k]
        ins = (np.abs(XX - c[0]) <= hh[0]) & (np.abs(YY - c[1]) <= hh[1])
        h[ins] = np.maximum(h[ins], c[2] + hh[2]); hp[ins] = np.maximum(hp[ins], c[2] + hh[2]); hs[ins] = np.maximum(hs[ins], c[2] + hh[2])
    return h, hp, walls, n, hs


# Every obstacle solid, the physics raster only smooth ground (data v5t, 2026-11-30; user: "we dont want any sim artifacts", "fix it",
# after a harvest render showed angled stair nosings as a zigzag of 4 cm raster steps). stamp_tile above left two kinds of raster
# obstacles in the physics: (a) the edge cells of in-raster boxes whose raster height was not the box's own top (rotated or adjacent
# treads: the zigzag), (b) every mesh (wedges, paving slabs, ring-sector steps, cylinders, rocks, plants) as raster heights or AABB
# columns. SOLID_ALL=1: every box and mesh becomes solid boxes (tools/solid_prims.py), and the physics raster is the source floor with
# every solid's footprint (grown 3 cm) cut out and refilled from the ground around it. Scan and stand rasters are unchanged.
SOLID_ALL = os.environ.get("SOLID_ALL", "0") == "1"
SOLID_STATS = collections.Counter()
# Tile -> 4 cm raster on the raster's own grid (SOLID_ALL; 2026-11-30): the v5 rows' tile centres fall 2 cm (half a cell) off the
# raster's cell centres in y and the v2 rows' about 1 cm, so the 2x2 max-pool put every raster edge 1-2 cm away from the tile's solid
# boxes (what the robot saw and what it touched disagreed). pool4 resamples at 1 cm with the exact offset instead.
POOL_OFF = [0.0, 0.0]


def pool4(a, off=None):
    if not SOLID_ALL:
        return a.reshape(200, 2, 200, 2).max(axis=(1, 3))
    dx, dy = POOL_OFF if off is None else off
    sx, sy = int(round(dx / 0.01)), int(round(dy / 0.01))
    up = np.pad(np.repeat(np.repeat(a, 2, 0), 2, 1), 4, mode="edge")[4 + sx:804 + sx, 4 + sy:804 + sy]
    return up.reshape(200, 4, 200, 4).max(axis=(1, 3))


def set_off(ii, jj, cx, cy):
    POOL_OFF[0] = (gx0 + RES * ii) - (cx - 3.98); POOL_OFF[1] = (gy0 + RES * jj) - (cy - 3.98)


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import solid_prims as SP


def stamp_tile_solid(z, i):
    h, _hp_old, _w, _n, hs = (_stamp_tile_v5s if SOLID_ALL else stamp_tile)(z, i, solid=True)
    floor = z["height"][i]
    lab_of = lambda k: str(z["labels"][z["box_label"][k]])
    gk = [k for k in range(z["box_start"][i], z["box_start"][i + 1]) if lab_of(k) == "ground"]
    g_top = float(z["box_center"][gk[0]][2] + z["box_half"][gk[0]][2]) if gk else 0.0
    prims, st = [], {}
    for k in range(z["box_start"][i], z["box_start"][i + 1]):
        lab = lab_of(k)
        if lab == "ground" or lab in (NOT_GEOMETRY_SOLID if SOLID_EVERYTHING else NOT_GEOMETRY):
            continue
        c, hh, q = z["box_center"][k], z["box_half"][k], [float(x) for x in z["box_quat"][k]]
        if "box_shape" in z.files and int(z["box_shape"][k]) == 1:      # cylinder along the box's own x (terrain-park README): half length hh[0],
            # radius hh[1]; until 2026-12-05 read as radius hh[0] about local z (a garage handrail became a 1.4 m disc, 4 cm thick)
            prims += SP.disc_boxes(c, SP.quat_R(q)[:, 0], float(hh[1]), float(hh[0]), 4 if hh[1] < 0.1 else 8); st["box_cylinders"] = st.get("box_cylinders", 0) + 1
        else:
            prims.append((c.astype(float).tolist(), hh.astype(float).tolist(), q))
    small = []
    for k in range(z["mesh_start"][i], z["mesh_start"][i + 1]):
        v = z["mesh_vertices"][z["mesh_vert_start"][k]:z["mesh_vert_start"][k + 1]]
        if float(v[:, 2].max() - max(v[:, 2].min(), g_top)) < SP.MIN_SOLID_H:
            small.append(k); continue                                       # gravel-sized: stays a raster bump below the audit's 4 cm
        mb = SP.mesh_boxes(v, str(z["labels"][z["mesh_label"][k]]), st)
        if mb is None:                                                      # right wedge etc.: raster top + riser boxes on its faces
            if z["mesh_in_raster"][k]:
                continue
            st["lean meshes not in the raster: converted anyway"] = st.get("lean meshes not in the raster: converted anyway", 0) + 1
            SP.LEAN_MAX, _lm = 9.0, SP.LEAN_MAX; mb = SP.mesh_boxes(v, "", st); SP.LEAN_MAX = _lm
        prims += mb
    cut, top = SP.footprint(XX, YY, prims, zfloor=g_top, tops=True)
    cut &= floor <= top + 0.03                     # raster higher than every solid over it is raster-only (a landing over tread columns): kept for the risers
    hp = SP.refill(floor.astype(np.float32), cut, SP.ground_mask(floor, cut))   # from the tile's ground (not from a raster-only step next to the solid)
    for _pass in range(2):                                                  # raster-only steps (bowed / wedge / sloping treads, curbs);
        rp, hp = SP.raster_risers(hp, stats=st, covered=SP.footprint(XX, YY, prims, grow=0.0) if _pass else None)   # pass 2: faces the first one's lowering left outside its boxes
        prims += rp
    # last resort, counted: a face of the 4 cm physics raster still outside every solid (isolated cells, e.g. next to a spiral's
    # centre post) gets a box over its upper 4 cm cell, so no height-field step is left at all
    h4 = pool4(hp); x4 = -3.98 + 0.04 * np.arange(200) + POOL_OFF[0]; y4 = -3.98 + 0.04 * np.arange(200) + POOL_OFF[1]
    X4, Y4 = np.meshgrid(x4, y4, indexing="ij")
    cov4 = SP.footprint(X4, Y4, prims, grow=0.02)          # the audit's tolerance (tools/audit_solid.py COVER_GROW)
    fx4, fy4 = SP.step_faces(h4, 0.04)
    fx4 &= ~(cov4[1:] & cov4[:-1]); fy4 &= ~(cov4[:, 1:] & cov4[:, :-1])
    cells = {(i + (h4[i + 1, j] > h4[i, j]), j) for i, j in zip(*np.nonzero(fx4))} | {(i, j + (h4[i, j + 1] > h4[i, j])) for i, j in zip(*np.nonzero(fy4))}
    for i_, j_ in cells:
        zt = float(h4[i_, j_]); zb = float(min(h4[max(i_ - 1, 0):i_ + 2, max(j_ - 1, 0):j_ + 2].min(), zt - 0.04)) - 0.05
        prims.append(([float(x4[i_]), float(y4[j_]), (zt + zb) / 2], [0.03, 0.03, (zt - zb) / 2], [1.0, 0.0, 0.0, 0.0]))   # 6 cm: the ramp to the lower cell inside it
    st["last-resort cell boxes"] = st.get("last-resort cell boxes", 0) + len(cells)
    for k in small:
        if not z["mesh_in_raster"][k]:
            c_, hh_ = z["mesh_aabb_center"][k], z["mesh_aabb_half"][k]
            ins = (np.abs(XX - c_[0]) <= hh_[0]) & (np.abs(YY - c_[1]) <= hh_[1]); hp[ins] = np.maximum(hp[ins], c_[2] + hh_[2])
    for kk, vv in st.items():
        SOLID_STATS[kk] = max(SOLID_STATS[kk], vv) if kk.startswith("max_") else SOLID_STATS[kk] + vv
    SOLID_STATS["tiles"] += 1; SOLID_STATS["solid boxes"] += len(prims); SOLID_STATS["small meshes left in raster"] += len(small)
    return h, hp, prims, len(prims), hs


if SOLID_ALL:
    _stamp_tile_v5s = stamp_tile
    def stamp_tile(z, i, stones_as_boxes=False, solid=None):
        return stamp_tile_solid(z, i)


for row, (typ, pick) in enumerate(ROWS):
    if typ not in cache:
        # training-only variants (terrain-park extended_v5_train; 2026-11-28 the gentler stepping-stone ladder the user chose) replace
        # a type here; the route eval keeps reading extended_v5
        src_dir = E5_TRAIN if os.path.exists(f"{E5_TRAIN}/{typ}.npz") else E5
        _z = dict(np.load(f"{src_dir}/{typ}.npz"))
        if "box_half" in _z:            # zero-thickness source panels (extended_v5 homes: 12 with half z = 0) -> 5 mm (2026-11-30 late; MuJoCo
            _z["box_half"] = np.maximum(_z["box_half"], 0.005)          # refuses size 0, props_from_tiles.py used the same floor)
        _z = type("Npz", (dict,), {"files": property(lambda self: list(self.keys()))})(_z)
        cache[typ] = (_z, json.load(open(f"{src_dir}/{typ}.json")))
        report.setdefault("source folders", collections.Counter())[typ + " <- " + os.path.basename(src_dir.rstrip("/"))] += 1
    z, meta = cache[typ]
    rep = report.setdefault(typ, collections.Counter())
    hi = isinstance(pick, tuple); pk = pick[0] if hi else pick
    for t in meta["tiles"]:
        if (t.get("variant_kind") or t["variant"]) != pk and t["variant"] != pk:
            continue
        L, i = int(t["level"]), t["index"]
        if (L >= 10) != hi:
            continue
        _cx, _cy = X0 + TL * (L % 10) + TL / 2, y_base + TL * row + TL / 2
        set_off(int(round((_cx - 4 + 0.02 - gx0) / RES)), int(round((_cy - 4 + 0.02 - gy0) / RES)), _cx, _cy)
        h, hp, walls, nb, hs = stamp_tile(z, i, stones_as_boxes=(STONES_AS_BOXES and typ == "stepping_stones"))
        rep["boxes"] += nb; rep["walls"] += len(walls)
        rep["phys cells above ground (raster-only shapes left)"] += int((hp > float(np.median(hp[:20, :20])) + 0.03).sum())
        h4 = pool4(h)
        cx, cy = X0 + TL * (L % 10) + TL / 2, y_base + TL * row + TL / 2
        ii, jj = int(round((cx - 4 + 0.02 - gx0) / RES)), int(round((cy - 4 + 0.02 - gy0) / RES))
        G[ii:ii + 200, jj:jj + 200] = np.maximum(G[ii:ii + 200, jj:jj + 200], h4)
        G_PHYS[ii:ii + 200, jj:jj + 200] = np.maximum(G_PHYS[ii:ii + 200, jj:jj + 200], pool4(hp))
        G_STAND[ii:ii + 200, jj:jj + 200] = np.maximum(G_STAND[ii:ii + 200, jj:jj + 200], pool4(hs))
        TILE_WALLS[t["tile_id"]] = [[c[0] + cx, c[1] + cy, c[2]] + hh + q for c, hh, q in walls]
        rep["tiles"] += 1
        # at most CAP routes per tile, up to CURVES of them curved (kind curve_*: arcs, S, loops, U-turns, weaves, spirals)
        cv = [k for k, q in enumerate(t["routes"]) if str(q.get("kind", "")).startswith("curve_")]
        ot = [k for k in range(len(t["routes"])) if k not in cv]
        cv = cv if len(cv) <= CURVES else rng.choice(cv, CURVES, replace=False).tolist()
        ot = ot if len(ot) <= CAP - len(cv) else rng.choice(ot, CAP - len(cv), replace=False).tolist()
        keep = sorted(cv + ot)
        # no turn in place on stepping stones below SS_TURN_MIN_LEVEL (user, 2026-11-28, on renders of level-0 failures: "Everything I
        # have seen is inplace on stepping stones - the most difficult motions.. they cannot be on level 0 at all"): turning on a stone
        # is the hardest thing on this course, so those routes exist only on the upper rungs (default 12 of 0-19)
        # then: "Remove all in place turns on stepping stones. We are no where near that level and don't have compute to train those."
        # -> default 99: none at any level (the eval set has none either since 2026-11-28)
        if typ == "stepping_stones" and L < int(os.environ.get("SS_TURN_MIN_LEVEL", "99")):
            n0 = len(keep); keep = [k_ for k_ in keep if not t["routes"][k_].get("turns_in_place")]
            rep["turn routes left out (low level)"] += n0 - len(keep)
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
# Turns in place next to 4x4s (user, 2026-11-28, after an apparatus fall turning at a station near the ramps and 4x4s: "Basically the
# robot is spinning around with one foot at fixed place .. Add more training routes or in place turns near 4x4s"): for
# BEAM_TURN_SHARE of the routes of the 4x4 families, a copy with a station on flat footing 0.2-0.5 m from a raised edge (a 4x4, a
# log, a step: >= 7 cm above the footing in the scan raster), turning 90-180 deg there.
BEAM_TURN_FAMS = ("logs", "ext_single_beams", "ext_beam_fields", "ext_beam_pile", "ext_log_corridors", "ext_gauntlet", "ext_wedges")
BEAM_TURN_SHARE = float(os.environ.get("BEAM_TURN_SHARE", "1.0"))
brep = report.setdefault("turns next to 4x4s", collections.Counter())
off12 = np.stack(np.meshgrid(np.arange(-12, 13), np.arange(-12, 13), indexing="ij"), -1) * RES
dgrid = np.linalg.norm(off12, axis=-1)
for g in [t for t in gt["tiles"] + tiles if t["family"] in BEAM_TURN_FAMS and not t["name"].endswith(("_tip", "_bt"))]:
    if len(g["route"]) < 1 or rng.random() >= BEAM_TURN_SHARE:
        continue
    pts = [g["spawn"][:2]] + [w[:2] for w in g["route"]]
    best = None
    for leg, (a_, b_) in enumerate(zip(pts[:-1], pts[1:])):
        m_ = max(1, int(math.dist(a_, b_) / 0.08))
        for j_ in range(m_):
            u_ = j_ / m_; x_, y_ = a_[0] + u_ * (b_[0] - a_[0]), a_[1] + u_ * (b_[1] - a_[1])
            i_, k_ = int(round((x_ - gx0) / RES)), int(round((y_ - gy0) / RES))
            if not (12 <= i_ < G.shape[0] - 12 and 12 <= k_ < G.shape[1] - 12):
                continue
            ft = G[i_ - 2:i_ + 3, k_ - 2:k_ + 3]
            if float(ft.max() - ft.min()) > 0.02:
                continue                                  # flat footing for both feet
            win = G[i_ - 12:i_ + 13, k_ - 12:k_ + 13]
            raised = (win - float(G[i_, k_])) >= 0.07
            if not raised.any():
                continue
            dmin = float(dgrid[raised].min())
            if 0.2 <= dmin <= 0.5:
                sc = -abs(dmin - 0.3) + rng.uniform(0, 0.05)
                if best is None or sc > best[0]:
                    best = (sc, leg, x_, y_, math.atan2(b_[1] - a_[1], b_[0] - a_[0]))
    if best is None:
        brep["no spot: " + g["family"]] += 1
        continue
    _, leg, x_, y_, hd = best
    mag = math.radians(rng.uniform(90, 180)) * rng.choice((-1, 1))
    rt = [list(v) for v in g["route"]]
    rt[leg:leg] = [[x_, y_, 0.0, hd, 0.0], [x_, y_, 0.0, math.atan2(math.sin(hd + mag), math.cos(hd + mag)), 1.0]]
    tiles.append(dict(g, name=g["name"] + "_bt", route=rt, info=dict(g.get("info", {}), kind="turn_next_to_4x4")))
    brep[g["family"]] += 1
# Turns in place in the middle of a flight and next to a log on the original families (user, 2026-11-28: "do we have in-place turn
# routes on stairs - right in the middle?" -> none on stairs_up / stairs_down: "add them.."). Their steps / logs are prop boxes
# (not in the raster), so the station comes from the tile's boxes: stairs - on the top of the middle step, turning 90-180 deg;
# logs - 0.3 m before the log on the approach side. One copy per tile; waypoint heights kept (the stand raster has no props).
srep = report.setdefault("turns on original stairs / logs", collections.Counter())
for g in [t for t in gt["tiles"] if t["family"] in ("stairs_up", "stairs_down", "logs")]:
    bx = g.get("boxes") or []
    if not bx or not g["route"]:
        continue
    sp_, w0 = g["spawn"], g["route"][0]
    hd = math.atan2(w0[1] - sp_[1], w0[0] - sp_[0])
    if g["family"] == "logs":
        b = bx[0]; c_ = np.array(b["center"][:2]); u = np.array([math.cos(hd), math.sin(hd)])
        x_, y_ = (c_ - u * (0.3 + b["half"][1] + 0.1)).tolist(); z_ = float(sp_[2])
    else:
        z_lo, z_hi = min(sp_[2], g["route"][-1][2]), max(sp_[2], g["route"][-1][2])
        steps_ = [q for q in bx if z_lo + 0.03 < q["center"][2] + q["half"][2] < z_hi - 0.03]   # treads only (stairs_down tiles also carry 2.8 m boxes)
        if not steps_:
            continue
        st = sorted(steps_, key=lambda q: (q["center"][0] - sp_[0]) * math.cos(hd) + (q["center"][1] - sp_[1]) * math.sin(hd))
        b = st[len(st) // 2]; x_, y_ = b["center"][0], b["center"][1]; z_ = float(b["center"][2] + b["half"][2])
    mag = math.radians(rng.uniform(90, 180)) * rng.choice((-1, 1))
    rt = [[x_, y_, z_, hd, 0.0], [x_, y_, z_, math.atan2(math.sin(hd + mag), math.cos(hd + mag)), 1.0]] + [list(v) for v in g["route"]]
    tiles.append(dict(g, name=g["name"] + "_mt", route=rt, info=dict(g.get("info", {}), kind="turn_mid_flight" if g["family"] != "logs" else "turn_next_to_log", keep_z=True)))
    srep[g["family"]] += 1
# The rows the v2 import placed (homes, tight spots, stairs with side walls, street front ...): their walls are baked into the base
# raster. Rebuild each tile from its source (extended_v1; stairs straight / L / U from the inset set) with the same split; it is
# used only if the rebuilt scan raster equals the base raster's patch (so the source really is the tile that was placed).
TR = os.path.dirname(E5.rstrip("/"))
SRC = [f"{TR}/extended_v1_2_stairs_inset", f"{TR}/extended_v1"]
# 2026-11-30 (8-GPU node, eval-gap finding): 7 single_beams and 3 beam_fields source tiles never matched extended_v1, so their 4x4s
# stayed height-field columns in the physics (one-cell ramps) instead of solid boxes; extended_v5 (the curve routes above come from
# it: "the v4k tiles are unchanged there") and its train set are tried after the v1 sources. EXTRA_SRC=0 restores the old list.
SRC_EXTRA = [E5, E5_TRAIN] if os.environ.get("EXTRA_SRC", "1") == "1" else []
RESTAMP = os.environ.get("RESTAMP_V2", "1") == "1"                 # re-stamp refused v2 tiles from the source (below)
RESTAMPED = []
old_cache = {}
def old_tile(typ, tid):
    for d in (SRC if typ == "stairs" else SRC[1:]) + SRC_EXTRA:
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
    done = False; tried = []
    set_off(ii, jj, cx, cy)
    for z_, m_ in old_tile(typ, tid):
        h, hp, walls, _, hs = stamp_tile(z_, m_["index"])
        h4 = h.reshape(200, 2, 200, 2).max(axis=(1, 3))         # the match test keeps the placement-time pooling (G0 was made so)
        frac = float((np.abs(h4 - patch) <= 0.05).mean()) if patch.shape == h4.shape else -1.0
        tried.append(round(frac, 4))
        if patch.shape == h4.shape and frac >= 0.985:
            if walls:
                G_PHYS[ii:ii + 200, jj:jj + 200] = pool4(hp)
                G_STAND[ii:ii + 200, jj:jj + 200] = pool4(hs)
                TILE_WALLS[tid] = [[c[0] + cx, c[1] + cy, c[2]] + hh + q for c, hh, q in walls]
            orep["tiles rebuilt"] += 1; orep["walls"] += len(walls); done = True
            break
    if not done and RESTAMP and tried:
        # 2026-11-30 (user: "we don't want any sim artifacts like these"): the placed patch differs from today's source in 2-8 % of
        # its cells (the source tile changed after the v2 import placed it), so the tile was refused and its obstacles stayed
        # height-field columns in the physics (one-cell ramps). Re-stamp the tile from the source everywhere - scan raster, physics
        # raster, stand raster and solid boxes - so what the robot sees and what it touches agree; spawn and waypoint heights are
        # re-read from the stand raster below; the validation at the end checks them against the solid boxes.
        for z_, m_ in old_tile(typ, tid):
            h, hp, walls, _, hs = stamp_tile(z_, m_["index"])
            G[ii:ii + 200, jj:jj + 200] = pool4(h)
            G_PHYS[ii:ii + 200, jj:jj + 200] = pool4(hp)
            G_STAND[ii:ii + 200, jj:jj + 200] = pool4(hs)
            TILE_WALLS[tid] = [[c[0] + cx, c[1] + cy, c[2]] + hh + q for c, hh, q in walls]
            RESTAMPED.append(tid)
            orep["tiles re-stamped from the source (placed patch differed): " + typ] += 1; orep["walls"] += len(walls); done = True
            print("re-stamped", typ, tid, "from the source; match was", tried, "walls", len(walls), flush=True)
            break
    if not done:
        orep["tiles left as they are (source does not match the placed raster): " + typ] += 1
        print("no matching source for", typ, tid, "match fractions per source tried:", tried, flush=True)
        if os.environ.get("DIAG_DIR"):                # 2026-11-30: dump the placed patch and the rebuilt scan raster for inspection
            np.savez_compressed(os.path.join(os.environ["DIAG_DIR"], f"{tid}.npz"), patch=patch, h4=h4, cx=cx, cy=cy)
    elif typ in ("single_beams", "beam_fields"):
        print("rebuilt", typ, tid, "match fractions:", tried, flush=True)
for t in tiles:
    if (t.get("info") or {}).get("keep_z"):
        continue                                      # original families: heights from their prop boxes, set above
    src = G_STAND                                     # floor + low boxes: with solid boxes the physics raster has no box tops left
    for w in t["route"] + [t["spawn"]]:
        w[2] = float(src[int(round((w[0] - gx0) / RES)), int(round((w[1] - gy0) / RES))])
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
# Long routes split into consecutive pieces (user, 2026-11-27: "the slopes routes ... run out the 15 s episode limit - then we have
# to cut down"): measured on 28,000 the robot walks slopes at 0.40 m/s while moving (flat 0.49) and needs a median 21 s for a slopes
# route, so a 15 s episode times out. A route of SPLIT_FAMILIES (slopes, gauntlet) longer than ROUTE_MAX_M (default 5 m: 12.5 s at 0.40 m/s plus
# a stop) becomes pieces cut at its waypoints, each starting where the previous one ended, facing along its first leg.
ROUTE_MAX_M = float(os.environ.get("ROUTE_MAX_M", "5.0"))
# only the families whose routes outlast the episode (measured: slopes median 21 s, gauntlet 7.6 m routes); the others progress
SPLIT_FAMILIES = set(os.environ.get("ROUTE_SPLIT_FAMILIES", "ext_slopes,ext_gauntlet,ext_loose_debris,ext_street_front,corridor").split(","))   # timeouts on 27,500: slopes 75 %, corridor 38 % (user: "sure"), loose debris 27 %, street front 18 %. Not stepping stones: a piece starts on a stone, and spawning on one tipped 377 of 382 episodes over within 0.4 s (fault_by_family 28,500, 2026-11-28)
def route_len(t):
    pts = [t["spawn"][:2]] + [w[:2] for w in t["route"]]
    return sum(math.dist(a, b) for a, b in zip(pts[:-1], pts[1:]))
def split_route(t):
    pieces, start, cur, acc, prev = [], list(t["spawn"]), [], 0.0, t["spawn"][:2]
    for w in t["route"]:
        d_ = math.dist(prev, w[:2])
        if cur and acc + d_ > ROUTE_MAX_M:
            pieces.append((start, cur))
            last = cur[-1]
            hd = math.atan2(w[1] - last[1], w[0] - last[0]) if math.dist(last[:2], w[:2]) > 0.05 else last[3]
            start, cur, acc = [last[0], last[1], last[2], hd], [], 0.0
        cur.append(list(w)); acc += d_; prev = w[:2]
    pieces.append((start, cur))
    return [dict(t, name="%s_p%d" % (t["name"], k), spawn=sp, route=rt) for k, (sp, rt) in enumerate(pieces)] if len(pieces) > 1 else [t]
split_rep, kept2 = collections.Counter(), []
for t in kept:
    if t["family"] in SPLIT_FAMILIES and route_len(t) > ROUTE_MAX_M:
        ps = split_route(t); kept2 += ps; split_rep[t["family"]] += 1; split_rep["pieces"] += len(ps)
    else:
        kept2.append(t)
kept = kept2
report["routes split into pieces of at most %.1f m" % ROUTE_MAX_M] = split_rep
# Routes too long to train on are left out (user, 2026-11-28: "any route that longer is not ideal to be in the training runs"): a route
# whose episode time (length / 0.3 m/s + 2 s + 1 s per station, as acp/data.py goal_T) is over ROUTE_MAX_TIME_S (40 s = what the
# planner's recorder keeps, ACP_REC_MAXT 2000) - 22 routes of 12-19 m on 2026-11-28
ROUTE_MAX_TIME_S = float(os.environ.get("ROUTE_MAX_TIME_S", "0"))     # 0 = off (default since the same day: "Or just increase timeout
# accordingly" - the episode time and the recorder now follow the longest route instead; set e.g. 40 to leave longer routes out)
def route_time(t):
    return route_len(t) / 0.3 + 2.0 + sum(1 for w in t["route"] if w[4] > 0.5)
long_rep = collections.Counter(t["family"] for t in kept if ROUTE_MAX_TIME_S > 0 and route_time(t) > ROUTE_MAX_TIME_S)
kept = [t for t in kept if ROUTE_MAX_TIME_S <= 0 or route_time(t) <= ROUTE_MAX_TIME_S]
report["routes left out (episode time over %.0f s)" % ROUTE_MAX_TIME_S] = long_rep
# Families a run skips (data v5t, 2026-11-30, user: "Skip stepping stones, scattered and loose debris sections for this run"; scattered
# = beam pile and gauntlet): SKIP_FAMILIES drops their routes from the goal tiles and from the family list (equal weights for the rest).
SKIP_FAMILIES = [f for f in os.environ.get("SKIP_FAMILIES", "").split(",") if f]
if SKIP_FAMILIES:
    report["routes of skipped families left out"] = collections.Counter(t["family"] for t in kept if t["family"] in SKIP_FAMILIES)
    kept = [t for t in kept if t["family"] not in SKIP_FAMILIES]
lvl = collections.Counter((t["family"], t["level"]) for t in kept)
nlev = {f: max(10, 1 + max(t["level"] for t in kept if t["family"] == f)) for f in {t["family"] for t in kept}}   # stepping stones: 20
missing = [(f, l) for f in sorted(nlev) for l in range(nlev[f]) if lvl[(f, l)] == 0]
assert not missing, "a family has a level with no route left: %s" % missing[:8]
out = dict(gt)
out["tiles"] = kept
out["tile_walls"] = TILE_WALLS                                  # per source tile id: tall boxes [cx, cy, cz, hx, hy, hz, qw, qx, qy, qz], world frame
nw = sorted(len(v) for v in TILE_WALLS.values())
report["walls per tile"] = dict(tiles_with_walls=sum(1 for v in nw if v), median=nw[len(nw) // 2] if nw else 0, max=nw[-1] if nw else 0, total=sum(nw))
out["families"] = list(gt["families"]) + [f"ext_{t}" for t in ("stepping_stones", "nosed_stairs", "wedge_field", "beam_pile", "real_stairs", "loose_debris", "gauntlet", "slopes")]
out["families"] = [f for f in out["families"] if f not in SKIP_FAMILIES]
if SOLID_ALL:
    report["solid conversion (SOLID_ALL)"] = SOLID_STATS
out["note"] = gt["note"] + (f" | v5 (2026-11-26, tools/import_extended_v5.py): + terrain-park extended_v5 stepping_stones, nosed_stairs, "
                            f"wedge_field, beam_pile, real_stairs, loose_debris, gauntlet, slopes as rows above the v2h raster; at most {CAP} routes per tile")
OUT_TAG = os.environ.get("OUT_TAG", "v5")   # 2026-11-30: a corrected import goes to new files (OUT_TAG=v5s), the running jobs keep v5
json.dump(out, open(f"{D}/goals/goal_tiles_{OUT_TAG}.json", "w"))
np.savez_compressed(f"{D}/clips/hmap_ext_{OUT_TAG}_40mm.npz", grid=G, x0=np.float64(gx0), y0=np.float64(gy0), res=np.float64(RES))
np.savez_compressed(f"{D}/clips/hmap_ext_{OUT_TAG}_phys_40mm.npz", grid=G_PHYS, x0=np.float64(gx0), y0=np.float64(gy0), res=np.float64(RES))
c = json.load(open(f"{C}/stage3v2i_sets.json"))
# Pico reference sets of 2026-11-28 (user: "using the reference motions for acp planner training - we need to master those apparatus
# in place turns, as well as walking on stepping stones"): terrain-park tools/pico/build_fitted_sets.py (sets in terrain-park data/train_sets/pico1128_fitted), props solid (prop slots), with mirrors
PICO1128 = [("pico1128_stones", 0.04), ("pico1128_stones_wide", 0.04), ("pico1128_turns_4x4", 0.03), ("pico1128_turns_2x2", 0.03), ("pico1128_turns_flat", 0.02)]
# the same takes retargeted with the feet as close as the person's (X2_FOOT_SPACING=human; user: "more data the better"), half weight
# easier rungs for the stone crossings (2026-11-28: the stone sets finished 1-2 % whether the tracker took the planner's footholds or
# the reference's - the first step off the deck into the 0.6 m pit fails): the same crossings over a 0.2 m pit and on flat ground
PICO1128 += [("pico1128s_stones", 0.02), ("pico1128cs_stones", 0.01), ("pico1128_cross_flat", 0.02), ("pico1128c_cross_flat", 0.01)]
PICO1128 += [("pico1128c_stones", 0.02), ("pico1128c_stones_wide", 0.02), ("pico1128c_turns_4x4", 0.015), ("pico1128c_turns_2x2", 0.015), ("pico1128c_turns_flat", 0.01)]
if os.environ.get("PICO1128", "1") == "1":
    c["sets"] = c["sets"] + [dict(pkl=n + ".pkl", props=n + "_props.json", weight=w) for n, w in PICO1128 if os.path.exists(f"{c['dir']}/{n}.pkl")]
c["hmap_phys"] = f"hmap_ext_{OUT_TAG}_phys_40mm.npz"                      # physics: floor and low things; "hmap" stays the scan raster (everything)
c["wall_slots"] = int(min(int(os.environ.get("WALL_SLOTS_MAX", "96")), max([len(v) for v in TILE_WALLS.values()] + [1])))
c["hmap"] = f"hmap_ext_{OUT_TAG}_40mm.npz"; c["goal_tiles"] = dict(c["goal_tiles"], file=f"{D}/goals/goal_tiles_{OUT_TAG}.json")
c["note"] = "stage 3 v5 (2026-11-27, tools/import_extended_v5.py): stage3v2i (goal tiles v2c) + extended_v5 rows. | " + c["note"]
if c.get("armfix") and not os.path.isabs(c["armfix"]):           # data.py reads it next to the config: the config now lives in data/cfg
    c["armfix"] = f"{C}/{c['armfix']}"
os.makedirs(f"{D}/cfg", exist_ok=True)
json.dump(c, open(f"{D}/cfg/stage3{OUT_TAG}_sets.json", "w"), indent=1)
# the trainer's contact-label cache is keyed to the clip and goal sets: a new goal-tile count makes it stale (2026-11-28: the
# restart after the route split crash-looped on "label cache does not match the clip sets"); move it aside to be rebuilt
_lab = f"{D}/cfg/labels_stage3{OUT_TAG}_sets.json.pt"
if os.path.exists(_lab):
    os.replace(_lab, _lab + ".stale")
print(f"raster {G0.shape} -> {G.shape}, new rows from y = {y_base:.1f} m; goal tiles {len(gt['tiles'])} + {len(tiles)}, kept {len(kept)}")
for k, v in report.items():
    print(k, dict(v))
# ---- solid-shape validation (2026-11-30; user: "make sure ... we don't want any sim artifacts like these"): no silent "left as they
# are". tools/audit_solid.py counts, per family and level, the tiles whose obstacles are only height-field columns in the physics.
# Families in STRICT_SOLID (default: every 4x4 family) must have none, or the import fails and its outputs are renamed *.REJECTED;
# the full table is written next to the data either way (data/solid_audit_<tag>.md / .json). Families still allowed to keep
# height-field shapes are listed in docs/CLEANUP_CANDIDATES.md with what it takes to make them solid.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import audit_solid as _AS
_aud = _AS.audit(OUT_TAG)
json.dump(_aud, open(f"{D}/solid_audit_{OUT_TAG}.json", "w"), indent=1)
STRICT = [f for f in os.environ.get("STRICT_SOLID", "ext_single_beams,ext_beam_fields,ext_beam_pile,ext_log_corridors,logs").split(",") if f]
_bad = {k: v["raster_only_tiles"] for k, v in _aud.items() if k.split("|")[0] in STRICT and v["raster_only_tiles"] > 0}
print("solid-shape audit:", {k: v for k, v in _aud.items() if v["raster_only_tiles"] > 0})
if _bad:
    for f_ in (f"{D}/goals/goal_tiles_{OUT_TAG}.json", f"{D}/clips/hmap_ext_{OUT_TAG}_40mm.npz", f"{D}/clips/hmap_ext_{OUT_TAG}_phys_40mm.npz", f"{D}/cfg/stage3{OUT_TAG}_sets.json"):
        if os.path.exists(f_):
            os.replace(f_, f_ + ".REJECTED")
    sys.exit("IMPORT FAILED: obstacles left as height-field columns in strict families (family|level: tiles): %s" % _bad)
