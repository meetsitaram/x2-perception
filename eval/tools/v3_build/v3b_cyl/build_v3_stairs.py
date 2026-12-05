"""v3 training data, stairs part (v3b 2026-12-05: captured-tile cylinders exact, see stamp_at_cyl; eval monitor, 2026-12-05; coordinator brief of 2026-12-04 ~9:30 pm PT, user rules 2026-12-04 8-9:05 pm PT).

Starts from the station-fixed v3 goal file (stage_v3, sha 3689faa6) and its rasters (= the v2 rasters) and adds:
 1. ext_captured_stairs: terrain-park extended_v5_train garage_stairs / home_stairs, REAL SIZE tiles only (real_size_wall,
    real_size_rails_only), stamped with the main run's own importer code (runs/M_main_1gpu/code tools/import_extended_v5.py,
    SOLID_ALL=1) as one new raster row above the current top; the 6 centre-line routes per tile; turn-in-place copies only on the
    landing and the top platform; near-rail / near-wall copies of every route, both sides, shifted as far as the hands (0.34 m
    half width + 2 cm) clear every side solid; levels 0-9 spread by route difficulty (the trainer needs every level).
    Cylinders (handrails, bars): terrain-park's cylinders run along the box's own x (README), the importer reads radius hh[0] along
    local z (a 1.4 m disc for a garage handrail): here they go in as square bars of the same size (box_shape 0).
 2. nosed_stairs supports: a training variant set (extended_v5_train/nosed_stairs.{npz,json}: the 30 tiles of the node's
    extended_v5 with its routes) with side guards + handrail (R), solid side walls (W) or nothing (O) per tile; the goal routes of
    supported tiles are kept in the stair corridor (points within the stair's x band +- 0.3 m clamped to |y| <= half width - 0.38
    (guard) / - 0.35 (wall), the crossing of the band edge inserted), z from the boards. Same tile ids and places; the tile's
    solids and scan / physics patches re-stamped from the variant with the importer.
 3. eval copies (nosed_stairs_sup: every tile as rail and wall version, tile ids nosed_stairs_{rail,wall}_L*_v*), local
    extended_v5 routes with the same clamp.

    python build_v3_stairs.py OUT_DIR
"""
import collections
import copy
import hashlib
import json
import math
import os
import pathlib
import sys

import numpy as np

O = pathlib.Path(sys.argv[1]).resolve()
CODE = O / "mmain_code"
TP = pathlib.Path("/home/stickbot/Projects/terrain-park/terrains")
E5_LOCAL, E5_TRAIN_LOCAL = TP / "extended_v5", TP / "extended_v5_train"
FS_NOSED_JSON = pathlib.Path(os.environ["FS_NOSED_JSON"])          # the node's extended_v5/nosed_stairs.json (training routes)
STAGE = O.parent / "station_audit_20261204" / "stage_v3"
MIRROR = pathlib.Path(os.path.expanduser("~/acp_gate_mirror"))
OUT = O / "build"; OUT.mkdir(exist_ok=True)
VAR = O / "terrain_train"; VAR.mkdir(exist_ok=True)                 # nosed_stairs variant (copied to extended_v5_train later)
EV = O / "terrain_eval"; EV.mkdir(exist_ok=True)
rng = np.random.default_rng(20261205)
REP = collections.OrderedDict()

# ---------------------------------------------------------------- importer functions (prefix of the run's importer, exec'd)
trk = O / "track"; (trk / "data/clips").mkdir(parents=True, exist_ok=True); (trk / "data/goals").mkdir(parents=True, exist_ok=True)
(trk / "code/cfg").mkdir(parents=True, exist_ok=True)
v2h = trk / "data/clips/hmap_ext_v2h_40mm.npz"
if not v2h.exists():
    v2h.symlink_to(MIRROR / "data/clips/hmap_ext_v2h_40mm.npz")
json.dump(dict(tiles=[], families=[], note=""), open(trk / "data/goals/goal_tiles_v2c.json", "w"))
os.environ.update(ACP_TRACK_DIR=str(trk), SOLID_ALL="1", EXT5_DIR=str(E5_LOCAL), EXT5_TRAIN_DIR=str(VAR))
src = open(CODE / "tools/import_extended_v5.py").read()
pre = src[:src.index("\nfor row, (typ, pick) in enumerate(ROWS):")]
IMP = {"__file__": str(CODE / "tools/import_extended_v5.py"), "__name__": "imp_prefix"}
_argv = sys.argv; sys.argv = ["import_extended_v5.py"]
exec(compile(pre, "import_extended_v5.py(prefix)", "exec"), IMP)
sys.argv = _argv
SP = IMP["SP"]; RES = IMP["RES"]; gx0, gy0 = IMP["gx0"], IMP["gy0"]
REP["importer"] = dict(sha256=hashlib.sha256(src.encode()).hexdigest(), SOLID_ALL=IMP["SOLID_ALL"], y_base_v5=IMP["y_base"])


def Npz(d):
    return type("Npz", (dict,), {"files": property(lambda self: list(self.keys()))})(d)


def load(path, square_cyl=False):
    z = dict(np.load(path))
    if "box_half" in z:
        z["box_half"] = np.maximum(z["box_half"], 0.005)
    if square_cyl and "box_shape" in z:
        z["box_shape"] = np.zeros_like(z["box_shape"])
    return Npz(z)


def quat_R(q):
    return IMP["quat_R"](q)


# ---------------------------------------------------------------- base data
G0 = json.load(open(STAGE / "goal_tiles_v5zb_app_rs_v3.json"))
Zs, Zp = np.load(STAGE / "hmap_ext_v5zb_app_40mm.npz"), np.load(STAGE / "hmap_ext_v5zb_app_phys_40mm.npz")
assert abs(float(Zs["x0"]) - gx0) < 1e-9 and abs(float(Zs["y0"]) - gy0) < 1e-9
GS, GP = Zs["grid"].copy(), Zp["grid"].copy()
REP["base"] = dict(goal_sha=hashlib.sha256(open(STAGE / "goal_tiles_v5zb_app_rs_v3.json", "rb").read()).hexdigest()[:16],
                   tiles=len(G0["tiles"]), raster=list(GS.shape))


def stamp_at(z, i, cx, cy):
    ii, jj = int(round((cx - 4 + 0.02 - gx0) / RES)), int(round((cy - 4 + 0.02 - gy0) / RES))
    IMP["set_off"](ii, jj, cx, cy)
    h, hp, walls, nb, hs = IMP["stamp_tile"](z, i, stones_as_boxes=False)
    pool4 = IMP["pool4"]
    return ii, jj, pool4(h), pool4(hp), pool4(hs), [[c[0] + cx, c[1] + cy, c[2]] + list(hh) + list(q) for c, hh, q in walls]



# ---------------------------------------------------------------- v3b (2026-12-05): exact cylinders on the captured tiles
# terrain-park box_shape 1 = a cylinder along the box's own x: half length hh[0], radius hh[1] (= hh[2]). v3 stamped them as square
# bars (hh, quat) in both the solids and the scan raster. v3b: solids = the inscribed regular 2K-gon prism about the true axis
# (solid_prims.disc_boxes, K 4 for r < 0.1 m: an octagon, never larger than the bar); scan / stand raster = the cylinder's true top,
# the max over 4 x 4 sub-samples of each 2 cm cell. Everything else of the tile goes through the run's stamp_tile unchanged.
CYL_LAB = "__cyl_v3b__"


def cyl_top(c, R, hl, r, X, Y):
    """top z of a finite cylinder (centre c, axis R[:,0], half length hl, radius r) over points X, Y; nan where the vertical misses"""
    a = R[:, 0]; dx, dy = X - c[0], Y - c[1]
    s0 = dx * a[0] + dy * a[1]; A = 1.0 - a[2] ** 2; B = -2.0 * s0 * a[2]; C = dx * dx + dy * dy - s0 * s0 - r * r
    big = 1e9
    if A < 1e-9:
        lo1 = np.where(C <= 0, -big, np.nan); hi1 = np.where(C <= 0, big, np.nan)
    else:
        D = B * B - 4 * A * C; sq = np.sqrt(np.where(D >= 0, D, np.nan))
        lo1 = (-B - sq) / (2 * A); hi1 = (-B + sq) / (2 * A)
    if abs(a[2]) < 1e-9:
        lo2 = np.where(np.abs(s0) <= hl, -big, np.nan); hi2 = np.where(np.abs(s0) <= hl, big, np.nan)
    else:
        w1, w2 = (-hl - s0) / a[2], (hl - s0) / a[2]; lo2, hi2 = np.minimum(w1, w2), np.maximum(w1, w2)
    lo, hi = np.maximum(lo1, lo2), np.minimum(hi1, hi2)            # nan (a miss) propagates
    with np.errstate(invalid="ignore"):
        return np.where(lo <= hi, c[2] + hi, np.nan)


def cyl_raster(c, R, hl, r):
    """(mask, top) on the run importer's 2 cm tile grid (XX, YY): the cylinder's max height inside each cell (4 x 4 sub-samples)"""
    XX, YY = IMP["XX"], IMP["YY"]
    top = np.full(XX.shape, np.nan, np.float64)
    for ox in (-0.0075, -0.0025, 0.0025, 0.0075):
        for oy in (-0.0075, -0.0025, 0.0025, 0.0075):
            top = np.fmax(top, cyl_top(c, R, hl, r, XX + ox, YY + oy))
    m = np.isfinite(top)
    return m, np.where(m, top, 0.0).astype(np.float32)


def stamp_at_cyl(z, i, cx, cy, stats):
    """stamp_at with exact cylinders: z keeps box_shape; cylinders are stamped here, every other box by the run's stamp_tile"""
    zz = dict(z); labs = list(zz["labels"]) + [CYL_LAB]; zz["labels"] = np.array(labs, dtype=object)
    zz["box_label"] = zz["box_label"].copy()
    ks = [k for k in range(int(z["box_start"][i]), int(z["box_start"][i + 1])) if int(z["box_shape"][k]) == 1]
    for k in ks:
        zz["box_label"][k] = len(labs) - 1
    zz["box_shape"] = np.zeros_like(zz["box_shape"]); zz = Npz(zz)
    nge = IMP["NOT_GEOMETRY"]; IMP["NOT_GEOMETRY"] = tuple(nge) + (CYL_LAB,)
    try:
        ii, jj = int(round((cx - 4 + 0.02 - gx0) / RES)), int(round((cy - 4 + 0.02 - gy0) / RES))
        IMP["set_off"](ii, jj, cx, cy)
        h, hp, walls, nb, hs = IMP["stamp_tile"](zz, i, stones_as_boxes=False)
    finally:
        IMP["NOT_GEOMETRY"] = nge
    floor = z["height"][i]; keep = IMP["KEEP_IN_RASTER"]
    for k in ks:
        c, hh, q = z["box_center"][k].astype(float), z["box_half"][k].astype(float), [float(v) for v in z["box_quat"][k]]
        R = quat_R(q); r = float(hh[1]); hl = float(hh[0])
        prims = SP.disc_boxes(c, R[:, 0], r, hl, 4 if r < 0.1 else 8)
        walls += [(list(map(float, c_)), list(map(float, h_)), list(map(float, q_))) for c_, h_, q_ in prims]
        m, top = cyl_raster(c, R, hl, r)
        if not m.any():
            stats["cylinders with no cell"] = stats.get("cylinders with no cell", 0) + 1; continue
        h[m] = np.maximum(h[m], top[m])
        lab = str(z["labels"][z["box_label"][k]])
        loose = "box_mass" in z.files and float(z["box_mass"][k]) > 0
        if loose or any(lab == q_ or lab.endswith(":" + q_) for q_ in keep) or float(top[m].max()) - float(floor[m].min()) < 0.45:
            hs[m] = np.maximum(hs[m], top[m]); stats["cylinders in the stand raster"] = stats.get("cylinders in the stand raster", 0) + 1
        stats["cylinders"] = stats.get("cylinders", 0) + 1; stats["cylinder boxes"] = stats.get("cylinder boxes", 0) + len(prims)
    pool4 = IMP["pool4"]
    return ii, jj, pool4(h), pool4(hp), pool4(hs), [[c[0] + cx, c[1] + cy, c[2]] + list(hh) + list(q) for c, hh, q in walls]


# ================================================================ 2. nosed_stairs supports
sys.path.insert(0, str(O / "tools"))
import nosed_geo as NG  # noqa: E402

KINDS = ("over_and_down", "up_to_deck", "open_side")
# per kind over levels 0-9: R 4, W 4, O 2; levels 0, 2, 3, 4, 7, 9 have all three kinds of support, 1, 5, 6, 8 have R and W
PLAN = {"over_and_down": "RWRWORWRWO", "up_to_deck": "WRORWWRORW", "open_side": "ORWORWRWWR"}
for k_, s_ in PLAN.items():
    assert len(s_) == 10 and s_.count("R") == 4 and s_.count("W") == 4 and s_.count("O") == 2, (k_, s_)
GUARD_CLEAR, WALL_CLEAR, BAND = 0.38, 0.35, 0.30


def qpitch(a):
    """quaternion (wxyz) turning the box's +x up by angle a (rad) about y"""
    return [math.cos(-a / 2), 0.0, math.sin(-a / 2), 0.0]


def supports(z, i, kind):
    """support boxes (label, centre, half, quat, upright) in tile coordinates for kind R / W"""
    g = NG.stair(z, i)
    W = max(abs(g["y0"]), abs(g["y1"]))
    out = []
    if kind == "W":
        top = g["top"] + 1.0
        xa, xb = g["guide"][0][0], g["guide"][-1][0]
        for s in (-1, 1):
            out.append(("stair_side:support_wall", [(xa + xb) / 2, s * (W + 0.06), top / 2], [(xb - xa) / 2, 0.05, top / 2], [1, 0, 0, 0], 1))
        return out, g, W
    gp = g["guide"]
    for s in (-1, 1):
        for (xa, za), (xb, zb) in zip(gp[:-1], gp[1:]):
            L = math.hypot(xb - xa, zb - za); a = math.atan2(zb - za, xb - xa); q = qpitch(a)
            xm, zm = (xa + xb) / 2, (za + zb) / 2
            up = 1 if abs(a) < 1e-3 else 0
            # panel 2 cm thick just outside the board edge, 0.10-0.86 m above the nosing line
            out.append(("stair_side:support_panel", [xm, s * (W + 0.02), zm + 0.48], [L / 2, 0.01, 0.38], q, up))
            # top rail 1.07 m, handrail 0.88 m (4 cm square, over the board edge: inner face at W - 0.02)
            out.append(("stair_side:support_rail", [xm, s * (W + 0.02), zm + 1.05], [L / 2, 0.02, 0.02], q, up))
            out.append(("stair_side:support_handrail", [xm, s * W, zm + 0.88], [L / 2, 0.02, 0.02], q, up))
        for (x, zz) in gp:
            out.append(("stair_side:support_post", [x, s * (W + 0.035), (zz + 1.07) / 2], [0.025, 0.025, (zz + 1.07) / 2], [1, 0, 0, 0], 1))
    return out, g, W


def box_top_grid(c, hh, q, up, XX, YY):
    R = quat_R(q)
    corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * hh @ R.T + c
    dx, dy = XX - c[0], YY - c[1]
    u = R[0, 0] * dx + R[1, 0] * dy; v = R[0, 1] * dx + R[1, 1] * dy
    if up:
        return (np.abs(u) <= hh[0] + 0.01) & (np.abs(v) <= hh[1] + 0.01), np.full(XX.shape, float(corners[:, 2].max()))
    ax = R[:, 0]; cosp = max(math.hypot(ax[0], ax[1]), 1e-6); sg = u / cosp
    return ((np.abs(sg) <= hh[0] * cosp + 0.01) & (np.abs(v) <= hh[1] + 0.01),
            c[2] + abs(R[2, 2]) * hh[2] + abs(R[2, 1]) * hh[1] + sg * (ax[2] / cosp))


def write_set(zsrc, picks, path_npz, path_json, meta_src):
    """picks: [(src tile meta, support kind, new tile id, routes)] -> terrain-park npz + json"""
    z = {k: zsrc[k] for k in zsrc.files}
    nt = len(meta_src["tiles"])
    tile_keys = [k for k in z if z[k].ndim >= 1 and z[k].shape[0] == nt and not k.startswith(("box_", "mesh_"))]
    labels = [str(s) for s in z["labels"]]
    new = {k: [] for k in tile_keys}
    bx = collections.defaultdict(list); bstart = [0]
    xs = -3.99 + 0.02 * np.arange(400); XX, YY = np.meshgrid(xs, xs, indexing="ij")
    tiles_out = []
    box_keys = [k for k in z if k.startswith("box_") and k != "box_start"]
    for j, (tm, kind, tid, routes) in enumerate(picks):
        i = tm["index"]
        for k in tile_keys:
            new[k].append(z[k][i])
        for k in range(int(z["box_start"][i]), int(z["box_start"][i + 1])):
            for bk in box_keys:
                bx[bk].append(z[bk][k])
        sup = supports(zsrc, i, kind)[0] if kind in "RW" else []
        ht = new["height_top"][-1].copy() if "height_top" in new else None
        for lab, c, hh, q, up in sup:
            if lab not in labels:
                labels.append(lab)
            vals = dict(box_center=np.array(c, np.float32), box_half=np.array(hh, np.float32), box_quat=np.array(q, np.float32),
                        box_yaw=np.float32(0), box_upright=bool(up), box_role=np.int8(2) if z["box_role"].dtype == np.int8 else 2,
                        box_in_raster=False, box_label=labels.index(lab), box_gen_group=0)
            for bk in box_keys:
                bx[bk].append(np.asarray(vals[bk], dtype=z[bk].dtype) if bk in vals else np.zeros_like(z[bk][0]))
            if ht is not None:
                ins, top = box_top_grid(np.array(c, float), np.array(hh, float), q, up, XX, YY)
                ht[ins] = np.maximum(ht[ins], top[ins])
        if ht is not None:
            new["height_top"][-1] = ht
        bstart.append(len(bx["box_center"]))
        t2 = copy.deepcopy(tm); t2["index"] = j; t2["tile_id"] = tid; t2["routes"] = routes
        t2["support"] = {"R": "side guards + handrail both sides", "W": "solid side walls both sides", "O": "none (open)"}[kind]
        t2["support_kind"] = kind
        tiles_out.append(t2)
    out = {k: np.stack(v) for k, v in new.items()}
    if "tile_id" in out:
        out["tile_id"] = np.array([p[2] for p in picks])
    for bk in box_keys:
        out[bk] = np.stack(bx[bk]).astype(z[bk].dtype)
    out["box_start"] = np.array(bstart, dtype=z["box_start"].dtype)
    out["labels"] = np.array(labels)
    for k in z:
        if k.startswith("mesh_") and k not in out:
            out[k] = np.zeros(len(picks) + 1, z[k].dtype) if k in ("mesh_start", "mesh_vert_start", "mesh_face_start") and z[k].shape[0] == nt + 1 else z[k]
        elif k not in out:
            out[k] = z[k]
    np.savez_compressed(path_npz, **out)
    m2 = {k: v for k, v in meta_src.items() if k != "tiles"}
    m2["tiles"] = tiles_out; m2["n_tiles"] = len(tiles_out); m2["labels"] = labels
    m2["note"] = ("supports added by eval monitor 2026-12-05 (eval/out/v3_stairs_20261205/tools/build_v3_stairs.py): user 2026-12-04 9:05 pm PT "
                  "'fix all these failed ones by adding side rails in some of them, and walls on some others and few ones without anything'")
    json.dump(m2, open(path_json, "w"))
    return out


def clamp_pts(P, xa, xb, lim):
    """P: list of [x, y] (tile frame). Returns (new points, index map old -> new, inserted flags)."""
    out, ins, idx = [], [], []
    clip = lambda y: max(-lim, min(lim, y))
    for k, p in enumerate(P):
        if k:
            a, b = P[k - 1], p
            cr = []
            for xb_ in (xa, xb):
                if (a[0] - xb_) * (b[0] - xb_) < 0:
                    u = (xb_ - a[0]) / (b[0] - a[0]); cr.append((u, xb_, a[1] + u * (b[1] - a[1])))
            for u, x_, y_ in sorted(cr):
                if abs(y_) > lim:
                    out.append([x_, clip(y_)]); ins.append(True)
        q = [p[0], clip(p[1])] if xa <= p[0] <= xb else [p[0], p[1]]
        idx.append(len(out)); out.append(q); ins.append(False)
    return out, idx, ins


def stand_z(z, i, x, y):
    """walking height on a nosed tile (tile frame): highest board / body top covering (x, y), else 0"""
    best = 0.0
    for k in range(int(z["box_start"][i]), int(z["box_start"][i + 1])):
        L = str(z["labels"][z["box_label"][k]])
        if L not in ("stair_step", "stair_body"):
            continue
        c, h = z["box_center"][k], z["box_half"][k]
        if abs(x - c[0]) <= h[0] and abs(y - c[1]) <= h[1]:
            best = max(best, float(c[2] + h[2]))
    return best


# --- training variant (node routes) and the goal routes
zn = load(E5_LOCAL / "nosed_stairs.npz")
mfs = json.load(open(FS_NOSED_JSON))
mloc = json.load(open(E5_LOCAL / "nosed_stairs.json"))
assignment = {}
picks = []
for t in mfs["tiles"]:
    kind = PLAN[t["variant_kind"]][int(t["level"])]
    assignment[t["tile_id"]] = kind
    routes = copy.deepcopy(t["routes"])
    if kind in "RW":
        g = NG.stair(zn, t["index"]); W = max(abs(g["y0"]), abs(g["y1"]))
        lim = max(0.0, W - (GUARD_CLEAR if kind == "R" else WALL_CLEAR)); xa, xb = g["x0"] - BAND, g["x1"] + BAND
        for r in routes:
            P = [r["start"][:2]] + [list(w[:2]) for w in r["waypoints"]]
            NP, idx, insf = clamp_pts(P, xa, xb, lim)
            r["start"] = NP[0] + list(r["start"][2:]); r["waypoints"] = NP[1:]
            r["z"] = [stand_z(zn, t["index"], *p) for p in NP]
            for u in r.get("turns_in_place", []):
                u["after_waypoint"] = idx[int(u["after_waypoint"]) + 1] - 1
                if "at" in u and xa <= u["at"][0] <= xb:
                    u["at"] = [u["at"][0], max(-lim, min(lim, u["at"][1]))]
            r.pop("target", None)
            r["support_clamp"] = dict(lim=round(lim, 3), band=[round(xa, 3), round(xb, 3)], inserted=int(sum(insf)))
    picks.append((t, kind, t["tile_id"], routes))
mfs2 = dict(mfs); mfs2["labels"] = [str(s) for s in zn["labels"]]
write_set(zn, picks, VAR / "nosed_stairs.npz", VAR / "nosed_stairs.json", mfs2)
REP["nosed assignment"] = {k: "".join(PLAN[k]) for k in KINDS}
REP["nosed per level"] = {L: "".join(PLAN[k][L] for k in KINDS) for L in range(10)}
# eval set: every tile as R and as W, local (eval) routes, ids nosed_stairs_{rail,wall}_L*_v*
ep = []
for kind, nm in (("R", "rail"), ("W", "wall")):
    for t in mloc["tiles"]:
        routes = copy.deepcopy(t["routes"])
        g = NG.stair(zn, t["index"]); W = max(abs(g["y0"]), abs(g["y1"]))
        lim = max(0.0, W - (GUARD_CLEAR if kind == "R" else WALL_CLEAR)); xa, xb = g["x0"] - BAND, g["x1"] + BAND
        for r in routes:
            P = [r["start"][:2]] + [list(w[:2]) for w in r["waypoints"]]
            NP, idx, insf = clamp_pts(P, xa, xb, lim)
            r["start"] = NP[0] + list(r["start"][2:]); r["waypoints"] = NP[1:]
            r["z"] = [stand_z(zn, t["index"], *p) for p in NP]
            for u in r.get("turns_in_place", []):
                u["after_waypoint"] = idx[int(u["after_waypoint"]) + 1] - 1
                if "at" in u and xa <= u["at"][0] <= xb:
                    u["at"] = [u["at"][0], max(-lim, min(lim, u["at"][1]))]
            r.pop("target", None)
        ep.append((t, kind, t["tile_id"].replace("nosed_stairs_", "nosed_stairs_%s_" % nm), routes))
mloc2 = dict(mloc); mloc2["type"] = "nosed_stairs_sup"; mloc2["npz"] = "nosed_stairs_sup.npz"
write_set(zn, ep, EV / "nosed_stairs_sup.npz", EV / "nosed_stairs_sup.json", mloc2)

# --- re-stamp the 30 nosed tiles at their places from the variant; check the original re-stamps to what v3 holds
zv = load(VAR / "nosed_stairs.npz"); mv = json.load(open(VAR / "nosed_stairs.json"))
TW = copy.deepcopy(G0["tile_walls"])
chk = collections.Counter(); nrep = collections.Counter()
for t in mv["tiles"]:
    tid = t["tile_id"]; L = int(t["level"]); row = IMP["ROWS"].index(("nosed_stairs", t["variant_kind"]))
    cx, cy = IMP["X0"] + IMP["TL"] * (L % 10) + IMP["TL"] / 2, IMP["y_base"] + IMP["TL"] * row + IMP["TL"] / 2
    ii, jj, h4o, hp4o, hs4o, wo = stamp_at(zn, t["index"], cx, cy)
    old = np.array(G0["tile_walls"].get(tid, []), float); wo = np.array(wo, float)
    same_w = old.shape == wo.shape and (old.size == 0 or float(np.abs(old - wo).max()) < 1e-4)
    ds = float(np.abs(GS[ii:ii + 200, jj:jj + 200] - np.maximum(GS[ii:ii + 200, jj:jj + 200] * 0, h4o)).max())
    dp = float(np.abs(GP[ii:ii + 200, jj:jj + 200] - hp4o).max())
    chk["walls same"] += same_w; chk["scan max diff <= 1 mm"] += ds <= 1e-3; chk["phys max diff <= 1 mm"] += dp <= 1e-3; chk["tiles"] += 1
    if not same_w or ds > 1e-3 or dp > 1e-3:
        chk["mismatch: " + tid + " w%d s%.3f p%.3f" % (same_w, ds, dp)] += 1
    if t["support_kind"] == "O":
        continue
    ii, jj, h4, hp4, hs4, wv = stamp_at(zv, t["index"], cx, cy)
    GS[ii:ii + 200, jj:jj + 200] = np.maximum(GS[ii:ii + 200, jj:jj + 200], h4)
    GP[ii:ii + 200, jj:jj + 200] = hp4
    TW[tid] = wv
    nrep["solids added " + t["support_kind"]] += len(wv) - len(wo)
    nrep["tiles " + t["support_kind"]] += 1
REP["nosed re-stamp check (original source vs v3 data)"] = chk
REP["nosed supports"] = nrep

# goal routes of supported nosed tiles: clamp into the corridor
tiles = []
nz = collections.Counter()
meta_by = {t["tile_id"]: t for t in mv["tiles"]}
for t in G0["tiles"]:
    if t["family"] != "ext_nosed_stairs" or assignment.get((t.get("info") or {}).get("tile_id"), "O") == "O":
        tiles.append(t); continue
    tid = t["info"]["tile_id"]; tm = meta_by[tid]; kind = tm["support_kind"]
    L = int(tm["level"]); row = IMP["ROWS"].index(("nosed_stairs", tm["variant_kind"]))
    cx, cy = IMP["X0"] + IMP["TL"] * (L % 10) + IMP["TL"] / 2, IMP["y_base"] + IMP["TL"] * row + IMP["TL"] / 2
    g = NG.stair(zn, tm["index"]); W = max(abs(g["y0"]), abs(g["y1"]))
    lim = max(0.0, W - (GUARD_CLEAR if kind == "R" else WALL_CLEAR)); xa, xb = g["x0"] - BAND, g["x1"] + BAND
    pts = [[t["spawn"][0] - cx, t["spawn"][1] - cy]] + [[w[0] - cx, w[1] - cy] for w in t["route"]]
    NP, idx, insf = clamp_pts(pts, xa, xb, lim)
    moved = any(abs(NP[idx[k]][1] - pts[k][1]) > 1e-6 for k in range(len(pts))) or any(insf)
    if not moved:
        tiles.append(t); nz["unchanged " + kind] += 1; continue
    nz["clamped " + kind] += 1; nz["points inserted"] += int(sum(insf))
    old_w = {idx[k + 1]: t["route"][k] for k in range(len(t["route"]))}
    newr = []
    for j in range(1, len(NP)):
        x, y = NP[j]
        zz = stand_z(zn, tm["index"], x, y) + 0.0
        w0 = old_w.get(j)
        if w0 is not None and abs(NP[j][1] - (w0[1] - cy)) < 1e-6:
            nz["z check |old - boards| > 2 cm"] += abs(w0[2] - zz) > 0.02
        flag = float(w0[4]) if w0 is not None else 0.0
        hd = float(w0[3]) if (w0 is not None and flag > 0.5) else None
        newr.append([x + cx, y + cy, zz, hd, flag])
    prev = NP[0]
    for j, w in enumerate(newr):
        if w[3] is None:
            dx, dy = w[0] - cx - prev[0], w[1] - cy - prev[1]
            w[3] = math.atan2(dy, dx) if math.hypot(dx, dy) > 1e-3 else (newr[j - 1][3] if j else t["spawn"][3])
        prev = [w[0] - cx, w[1] - cy]
    sp = [NP[0][0] + cx, NP[0][1] + cy, stand_z(zn, tm["index"], *NP[0]), 0.0]
    sp[3] = math.atan2(newr[0][1] - sp[1], newr[0][0] - sp[0]) if math.hypot(newr[0][0] - sp[0], newr[0][1] - sp[1]) > 1e-3 else t["spawn"][3]
    t2 = dict(t, spawn=sp, route=newr, info=dict(t.get("info") or {}, support=kind, support_clamp=dict(lim=round(lim, 3), inserted=int(sum(insf)))))
    tiles.append(t2)
REP["nosed goal routes"] = nz

# ================================================================ 1. captured stairs (real size)
ny0 = GS.shape[1]
y_new = gy0 + ny0 * RES + 4.0
ny = int(round((y_new - gy0 + IMP["TL"]) / RES)) + 1
GS2 = np.zeros((GS.shape[0], ny), np.float32); GS2[:, :ny0] = GS
GP2 = np.zeros((GP.shape[0], ny), np.float32); GP2[:, :ny0] = GP
GT = np.zeros((GS.shape[0], ny), np.float32)                   # stand raster of the new row
CAP = []
slot = 0
SIDE_LAB = ("stair_side:",)
for typ in ("garage_stairs", "home_stairs"):
    zc = load(E5_TRAIN_LOCAL / (typ + ".npz"), square_cyl=True); mc = json.load(open(E5_TRAIN_LOCAL / (typ + ".json")))
    for t in mc["tiles"]:
        if t.get("scale") != "real_size":
            continue
        cx, cy = IMP["X0"] + IMP["TL"] * slot + IMP["TL"] / 2, y_new + IMP["TL"] / 2
        slot += 1
        zx = load(E5_TRAIN_LOCAL / (typ + ".npz"))                      # v3b: exact cylinders (zc stays the square-bar copy for the side-clearance routes)
        ii, jj, h4, hp4, hs4, walls = stamp_at_cyl(zx, t["index"], cx, cy, REP.setdefault("v3b cylinders", {}))
        GS2[ii:ii + 200, jj:jj + 200] = np.maximum(GS2[ii:ii + 200, jj:jj + 200], h4)
        GP2[ii:ii + 200, jj:jj + 200] = np.maximum(GP2[ii:ii + 200, jj:jj + 200], hp4)
        GT[ii:ii + 200, jj:jj + 200] = np.maximum(GT[ii:ii + 200, jj:jj + 200], hs4)
        TW[t["tile_id"]] = walls
        CAP.append((typ, t, zc, cx, cy))
        REP.setdefault("captured tiles", {})[t["tile_id"]] = dict(slot=slot - 1, centre=[round(cx, 2), round(cy, 3)], solids=len(walls))


def zstand(x, y):
    return float(GT[int(round((x - gx0) / RES)), int(round((y - gy0) / RES))])


def side_boxes(zc, i):
    """(centre, half, R, zmin, zmax, xy AABB of the corners) of every solid that is not floor / ground / zone (tile frame)"""
    out = []
    for k in range(int(zc["box_start"][i]), int(zc["box_start"][i + 1])):
        L = str(zc["labels"][zc["box_label"][k]])
        if L in ("ground", "stair_zone") or L.startswith("floor:"):
            continue
        c, hh = zc["box_center"][k].astype(float), zc["box_half"][k].astype(float); R = quat_R(zc["box_quat"][k])
        C = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * hh @ R.T + c
        out.append((L, C[:, 0].min(), C[:, 0].max(), C[:, 1].min(), C[:, 1].max(), C[:, 2].min(), C[:, 2].max()))
    return np.array([o[1:] for o in out]), [o[0] for o in out]


HAND, BODY = 0.36, 0.27


def clearance_ok(S, Hs, BX, side=None):
    """S: (n,2) tile-frame samples, Hs: stand heights. A solid reaching above the stand height + 0.5 m (and below + 1.4 m) must be
    HAND m away in xy; one between + 0.05 and + 0.5 m BODY m (steps ahead rise < 0.5 m within these distances)."""
    dx = np.maximum(np.maximum(BX[None, :, 0] - S[:, None, 0], S[:, None, 0] - BX[None, :, 1]), 0)
    dy = np.maximum(np.maximum(BX[None, :, 2] - S[:, None, 1], S[:, None, 1] - BX[None, :, 3]), 0)
    d = np.hypot(dx, dy)
    hi = (BX[None, :, 5] > Hs[:, None] + 0.5) & (BX[None, :, 4] < Hs[:, None] + 1.4)
    lo = (BX[None, :, 5] > Hs[:, None] + 0.05) & ~hi & (BX[None, :, 4] < Hs[:, None] + 1.4)
    if side is not None:                      # the low rule applies to side solids only (the next tread is 0.18 m up and adjacent)
        lo &= side[None, :]
    return not ((hi & (d < HAND)).any() or (lo & (d < BODY)).any())


def offset_poly(P, d):
    """polyline offset to the left by d (miter joins)"""
    P = np.asarray(P, float); n = len(P)
    T = [(P[k + 1] - P[k]) / np.linalg.norm(P[k + 1] - P[k]) for k in range(n - 1)]
    Nn = [np.array([-t[1], t[0]]) for t in T]
    Q = [P[0] + d * Nn[0]]
    for k in range(1, n - 1):
        m = Nn[k - 1] + Nn[k]; m = m / np.linalg.norm(m)
        Q.append(P[k] + m * d / max(float(m @ Nn[k]), 0.3))
    Q.append(P[-1] + d * Nn[-1])
    return np.array(Q)


def dense(P, step=0.02):
    P = np.asarray(P, float)
    return np.concatenate([P[:1]] + [P[k] + (P[k + 1] - P[k]) * (np.arange(1, m + 1) / m)[:, None]
                                     for k in range(len(P) - 1) for m in [max(1, int(math.ceil(np.linalg.norm(P[k + 1] - P[k]) / step)))]])


cap_tiles = []
crep = collections.Counter()
for typ, t, zc, cx, cy in CAP:
    BX, BL = side_boxes(zc, t["index"])
    for r_i, r in enumerate(t["routes"]):
        P0 = np.array([r["start"][:2]] + [w[:2] for w in r["waypoints"]], float)

        def mk(P, name, kind, turns=None):
            W_ = (P + [cx, cy]).tolist()
            route = []
            for q in range(1, len(W_)):
                hd = math.atan2(W_[q][1] - W_[q - 1][1], W_[q][0] - W_[q - 1][0])
                route.append([W_[q][0], W_[q][1], zstand(*W_[q]), hd, 1.0 if q == len(W_) - 1 else 0.0])
            sp = [W_[0][0], W_[0][1], zstand(*W_[0]), math.atan2(W_[1][1] - W_[0][1], W_[1][0] - W_[0][0])]
            if turns:
                route, sp = turns(route, sp)
            return dict(name=name, family="ext_captured_stairs", level=-1, boxes=[], spawn=sp, route=route, v_max=0.8,
                        info=dict(source="extended_v5_train", tile_id=t["tile_id"], variant_kind=t["variant_kind"], kind=kind, src_route=r_i))
        cap_tiles.append(mk(P0, "ext5_%s_r%d" % (t["tile_id"], r_i), "centre")); crep["centre"] += 1
        # near-rail / near-wall copies, both sides: largest offset (1 cm steps) that keeps the hands clear of every side solid
        for side, sg in (("l", 1), ("r", -1)):
            best = None
            for d in np.arange(0.01, 0.41, 0.01):
                Q = offset_poly(P0, sg * d)
                S = dense(Q)
                Hs = np.array([zstand(x + cx, y + cy) for x, y in S])
                if clearance_ok(S, Hs, BX, np.array([b.startswith("stair_side:") for b in BL])):
                    best = (round(float(d), 2), Q)
                else:
                    break
            if best is None or best[0] < 0.05:
                crep["near %s: no room" % side] += 1; continue
            cap_tiles.append(mk(best[1], "ext5_%s_r%d_n%s" % (t["tile_id"], r_i, side), "near_side_%s_%.2f" % ({"l": "left", "r": "right"}[side], best[0])))
            crep["near copies"] += 1; crep["near offset %s %s r%d" % (t["tile_id"].split("_real")[0], side, r_i)] = best[0]
        # turns in place only on the landing and the top platform: at the landing corner (routes 0, 1), at an end on the landing /
        # platform (routes 0, 2, 4), at a start on the landing / platform (routes 1, 3, 5)
        mag = lambda: math.radians(rng.uniform(90, 180)) * rng.choice((-1, 1))
        wrap = lambda a: math.atan2(math.sin(a), math.cos(a))
        if len(P0) == 4:
            def t_land(route, sp):
                w = route[0]; m_ = mag()
                return [list(w[:4]) + [0.0], [w[0], w[1], w[2], wrap(w[3] + m_), 1.0]] + route[1:], sp
            cap_tiles.append(mk(P0, "ext5_%s_r%d_tl" % (t["tile_id"], r_i), "turn_in_place_landing", t_land)); crep["turn landing"] += 1
        if r["z"][-1] > 0.5:
            def t_end(route, sp):
                w = route[-1]
                return route + [[w[0], w[1], w[2], wrap(w[3] + mag()), 1.0]], sp
            cap_tiles.append(mk(P0, "ext5_%s_r%d_te" % (t["tile_id"], r_i), "turn_in_place_" + ("platform" if r["z"][-1] > 2 else "landing"), t_end)); crep["turn at end"] += 1
        if r["z"][0] > 0.5:
            def t_start(route, sp):
                return [[sp[0], sp[1], sp[2], sp[3], 0.0], [sp[0], sp[1], sp[2], wrap(sp[3] + mag()), 1.0]] + route, sp
            cap_tiles.append(mk(P0, "ext5_%s_r%d_ts" % (t["tile_id"], r_i), "turn_in_place_" + ("platform" if r["z"][0] > 2 else "landing"), t_start)); crep["turn at start"] += 1


# levels 0-9 by difficulty: single flight centre < full U centre < near-side single < near-side U < turns; garage and home mixed
def diff_key(t):
    k = t["info"]["kind"]; n = len(t["route"])
    base = 0 if k == "centre" else (2 if k.startswith("near") else 4)
    return (base + (1 if n >= 3 and not k.startswith("turn") else 0), t["name"])


cap_tiles.sort(key=diff_key)
for j, t in enumerate(cap_tiles):
    t["level"] = int(j * 10 // len(cap_tiles))
REP["captured routes"] = crep
REP["captured levels"] = dict(collections.Counter(t["level"] for t in cap_tiles))


# blocked check of the importer (scan raster: a point 0.6 m above both ends behind a >= 0.45 m face) on every new / changed route
def blocked(t, G):
    pts = [t["spawn"][:2]] + [w[:2] for w in t["route"]]
    for a, b in zip(pts[:-1], pts[1:]):
        n = max(2, int(math.dist(a, b) / 0.02)); k = np.arange(n + 1) / n
        ii = np.clip(np.round((a[0] + (b[0] - a[0]) * k - gx0) / RES).astype(int), 0, G.shape[0] - 1)
        jj = np.clip(np.round((a[1] + (b[1] - a[1]) * k - gy0) / RES).astype(int), 0, G.shape[1] - 1)
        hs = G[ii, jj]
        if float(hs.max()) > max(float(hs[0]), float(hs[-1])) + 0.6 and float(np.diff(hs).max()) >= 0.45:
            return True
    return False


bl = collections.Counter()
for t in cap_tiles + [t for t in tiles if t["family"] == "ext_nosed_stairs"]:
    if blocked(t, GS2):
        bl[t["family"]] += 1; bl["e.g. " + t["name"]] = 1
REP["blocked (wall on the line)"] = bl
assert not any(k for k in bl if not k.startswith("e.g.")), bl
REP["solids per new / changed tile max"] = max(len(TW[t["info"]["tile_id"]]) for t in cap_tiles)

out = dict(G0)
out["tiles"] = tiles + cap_tiles
out["tile_walls"] = TW
out["families"] = list(G0["families"]) + ["ext_captured_stairs"]
out["note"] = G0["note"] + (" | v3 stairs (2026-12-05, eval/out/v3_stairs_20261205/tools/build_v3_stairs.py): + ext_captured_stairs (extended_v5_train garage /"
                            " home stairs, real size, centre + near-side + landing / platform turns), nosed_stairs supports (extended_v5_train variant: guards R /"
                            " walls W / open O per tile, routes kept in the corridor)")
json.dump(out, open(OUT / "goal_tiles_v5zb_app_rs_v3s_pre.json", "w"))
np.savez_compressed(OUT / "hmap_ext_v5zb_app_v3_40mm.npz", grid=GS2, x0=np.float64(gx0), y0=np.float64(gy0), res=np.float64(RES))
np.savez_compressed(OUT / "hmap_ext_v5zb_app_v3_phys_40mm.npz", grid=GP2, x0=np.float64(gx0), y0=np.float64(gy0), res=np.float64(RES))
REP["out"] = dict(tiles=len(out["tiles"]), raster=list(GS2.shape), new_row_y=round(y_new, 3))
json.dump(REP, open(OUT / "build_report_v3s.json", "w"), indent=1, default=lambda o: dict(o) if isinstance(o, collections.Counter) else str(o))
for k, v in REP.items():
    print(k, json.dumps(v, default=lambda o: dict(o) if isinstance(o, collections.Counter) else str(o))[:900])
print("BUILD OK")
