"""Audit: are the obstacles of the training goal tiles solid shapes in the physics, or height-field faces?
(2026-11-30; user: "how did we miss having solid objects everywhere? ... we don't want any sim artifacts like these", then, after
angled stair nosings showed as 4 cm raster teeth: "fix it".)

A height-field-only obstacle is a FACE of the physics raster: two adjacent 4 cm cells whose heights differ by more than FACE_M
(4 cm; a smooth slope of up to 45 deg passes) that is not inside a solid shape the env loads for that tile (the tile's per-world
boxes, the nearest `wall_slots` of them to the route as acp/data.py picks them, grown 4 cm; plus the tile's prop boxes). Region:
within 0.6 m of the tile's spawn-and-route polyline. Also counted: solids within 0.6 m of the route (footprint) that the slot cap drops (they would vanish).
Per family and level: tiles, tiles with raster-only faces or dropped solids, median faces, solid shapes per tile.

    python3 tools/audit_solid.py <tag> [<tag> ...]      (tag v5 = data/goals/goal_tiles_v5.json + data/clips/hmap_ext_v5_phys_40mm.npz)
    python3 tools/audit_solid.py --cfg <sets.json>      (exactly what a run loads: its goal tiles, physics raster and wall_slots)
Library: audit_files(goal_json, phys_npz, wall_slots) -> {family|level: row}; failing(result, families) -> {family: tiles}.
"""
import collections, json, math, os, re, sys
import numpy as np

T = os.environ.get("ACP_TRACK_DIR", "/mnt/filesystem-g4/tracks/acp"); D = T + "/data"
SRC_RE = re.compile(r"(single_beams|beam_fields|beam_pile|log_corridors|blocks|wedges|wedge_field|tight_spots|homes|street_front|stairs|nosed_stairs|real_stairs|stepping_stones|loose_debris|gauntlet|slopes)_L\d+_v\d+")
FACE_M = 0.04
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from solid_prims import step_faces          # a step: > FACE_M and >= 2x the differences beside it (steep smooth banks pass)
COVER_GROW = 0.02           # a face counts as inside a solid when both 4 cm cell centres are within 2 cm of it (the ramp toe at most 2 cm out)
DROP_M = 0.6                 # a solid whose footprint is this close to the route must get a slot (the audit corridor)


def _quat_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def wall_order(W, P):
    """acp/data.py wall_order in numpy: boxes by their footprint's distance to the route points, nearest first; also the distances"""
    if len(W) == 0:
        return np.zeros(0, int), np.zeros(0)
    seg = [P[:1, :2]]
    for a_, b_ in zip(P[:-1, :2], P[1:, :2]):
        m_ = max(1, int(math.ceil(float(np.linalg.norm(b_ - a_)) / 0.2)))
        seg.append(a_ + (b_ - a_) * (np.arange(1, m_ + 1) / m_)[:, None])
    P = np.concatenate(seg)
    R = np.stack([_quat_R(q) for q in W[:, 6:10]])
    d = np.concatenate([P[None, :, :2] - W[:, None, :2], np.zeros((len(W), len(P), 1))], -1)
    loc = np.einsum("nji,nkj->nki", R, d)
    dist = np.linalg.norm(np.clip(np.abs(loc) - W[:, None, 3:6], 0, None)[..., :2], axis=-1).min(1)
    o = np.argsort(dist, kind="stable")
    return o, dist


def _dense(P, step=0.2):
    seg = [P[:1, :2]]
    for a_, b_ in zip(P[:-1, :2], P[1:, :2]):
        m_ = max(1, int(math.ceil(float(np.linalg.norm(b_ - a_)) / step)))
        seg.append(a_ + (b_ - a_) * (np.arange(1, m_ + 1) / m_)[:, None])
    return np.concatenate(seg)


def _near(xs, ys, P, r):
    D = _dense(np.asarray(P, float), 0.05)
    m = np.zeros((len(xs), len(ys)), bool)
    for k in range(0, len(D), 64):
        d = D[k:k + 64]
        m |= ((xs[:, None, None] - d[None, None, :, 0]) ** 2 + (ys[None, :, None] - d[None, None, :, 1]) ** 2).min(-1) <= r * r
    return m


def _cover(xs, ys, boxes, grow=None):
    """mask over the grid (xs[:, None], ys[None]) of cells inside the xy projection of any box (c, half, R), grown (default COVER_GROW)"""
    grow = COVER_GROW if grow is None else grow
    m = np.zeros((len(xs), len(ys)), bool)
    for c, hh, R in boxes:
        ext = np.abs(R[:2, :]) @ hh
        sel = np.abs(xs - c[0]) <= ext[0] + grow; sj = np.abs(ys - c[1]) <= ext[1] + grow
        if not sel.any() or not sj.any():
            continue
        dx = xs[sel][:, None] - c[0]; dy = ys[sj][None, :] - c[1]
        ins = np.ones(dx.shape[:1] + dy.shape[1:], bool)
        for k in range(3):
            ax = R[:2, k]; la = float(np.linalg.norm(ax))
            if la < 1e-6:
                continue
            a = ax / la; e = float(np.abs(R[:2, :].T @ a) @ hh)
            ins &= np.abs(dx * a[0] + dy * a[1]) <= e + grow
        m[np.ix_(sel, sj)] |= ins
    return m


def audit_files(goal_json, phys_npz, wall_slots=96, families=None):
    g = json.load(open(goal_json)) if isinstance(goal_json, str) else goal_json
    if isinstance(phys_npz, str):
        P = np.load(phys_npz); G, x0, y0, res = np.nan_to_num(np.maximum(P["grid"], 0.0)), float(P["x0"]), float(P["y0"]), float(P["res"])
    else:
        G, x0, y0, res = phys_npz["grid"], phys_npz["x0"], phys_npz["y0"], phys_npz["res"]
    tw = g.get("tile_walls") or {}
    rows = collections.defaultdict(list)
    for t in g["tiles"]:
        if families is not None and t["family"] not in families:
            continue
        pts = np.array([t["spawn"][:2]] + [w[:2] for w in t["route"]], float)
        i0, i1 = int((pts[:, 0].min() - 0.8 - x0) / res), int((pts[:, 0].max() + 0.8 - x0) / res) + 1     # 0.2 m beyond the corridor:
        j0, j1 = int((pts[:, 1].min() - 0.8 - y0) / res), int((pts[:, 1].max() + 0.8 - y0) / res) + 1     # the step test needs neighbours
        i0, j0, i1, j1 = max(i0, 0), max(j0, 0), max(i1, 0), max(j1, 0)          # outside the raster (original families): flat floor
        reg = G[i0:i1, j0:j1]
        m = SRC_RE.search(t["name"]); key = (t.get("info") or {}).get("tile_id") or (m.group(0) if m else None)
        W = np.array(tw.get(key, []), float).reshape(-1, 10)
        dropped = 0
        if len(W) > wall_slots:                                   # acp/data.py: the wall_slots boxes nearest the route (footprint)
            order, dist = wall_order(W, pts); dropped = int((dist[order[wall_slots:]] < DROP_M).sum()); W = W[order[:wall_slots]]
        boxes = [(w[:3], w[3:6], _quat_R(w[6:10])) for w in W]
        for b in t.get("boxes") or []:
            yaw = float(b.get("yaw", 0.0)); cy, sy = math.cos(yaw), math.sin(yaw)
            boxes.append((np.array(b["center"], float), np.array(b["half"], float), np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1.0]])))
        faces = 0
        if reg.size > 1:
            xs = x0 + res * np.arange(i0, i0 + reg.shape[0]); ys = y0 + res * np.arange(j0, j0 + reg.shape[1])
            cov = _cover(xs, ys, boxes) if boxes else np.zeros(reg.shape, bool)
            fx, fy = step_faces(reg, FACE_M)
            near = _near(xs, ys, pts, 0.6)                          # the corridor: within 0.6 m of the route polyline
            fx &= near[1:] | near[:-1]; fy &= near[:, 1:] | near[:, :-1]
            fx &= ~(cov[1:, :] & cov[:-1, :]); fy &= ~(cov[:, 1:] & cov[:, :-1])
            faces = int(fx.sum() + fy.sum())
        rows[(t["family"], str(t["level"]))].append((faces, len(boxes), dropped))
    out = {}
    for (f, l), v in sorted(rows.items(), key=lambda kv: (kv[0][0], int(kv[0][1]) if kv[0][1].isdigit() else 99)):
        r = sorted(x[0] for x in v)
        out[f"{f}|{l}"] = dict(tiles=len(v), raster_only_tiles=sum(1 for x in v if x[0] > 0 or x[2] > 0), median_raster_faces=r[len(r) // 2],
                               max_raster_faces=r[-1], tiles_with_dropped_solids=sum(1 for x in v if x[2] > 0),
                               solid_shapes_per_tile=round(sum(x[1] for x in v) / len(v), 1))
    return out


def audit(tag, wall_slots=None):
    cfgp = f"{D}/cfg/stage3{tag}_sets.json"
    ws = wall_slots if wall_slots is not None else (int(json.load(open(cfgp)).get("wall_slots", 96)) if os.path.exists(cfgp) else 96)
    return audit_files(f"{D}/goals/goal_tiles_{tag}.json", f"{D}/clips/hmap_ext_{tag}_phys_40mm.npz", ws)


def audit_cfg(cfg_path, families=None):
    """exactly what a run with this data cfg loads"""
    c = json.load(open(cfg_path))
    gt = c["goal_tiles"]["file"] if isinstance(c.get("goal_tiles"), dict) else c.get("goal_tiles")
    if not gt or not c.get("hmap_phys"):
        return {}
    return audit_files(gt, os.path.join(c["dir"], c["hmap_phys"]), int(c.get("wall_slots", 0)) if c.get("hmap_phys") else 0, families)


def failing(result, families=None, allow=()):
    """{family: tiles with height-field-only obstacles} over the families (all if None), minus the allow-list"""
    bad = collections.Counter()
    for k, v in result.items():
        f = k.split("|")[0]
        if (families is None or f in families) and f not in allow and v["raster_only_tiles"] > 0:
            bad[f] += v["raster_only_tiles"]
    return dict(bad)


def per_family(result):
    fam = collections.OrderedDict()
    for k, v in result.items():
        f = k.split("|")[0]; c = fam.setdefault(f, collections.Counter())
        c["tiles"] += v["tiles"]; c["raster_only_tiles"] += v["raster_only_tiles"]; c["levels"] += 1 if v["raster_only_tiles"] else 0
        c["dropped"] += v["tiles_with_dropped_solids"]; c["solid"] += v["solid_shapes_per_tile"] * v["tiles"]
    return fam


if __name__ == "__main__":
    if sys.argv[1] == "--cfg":
        res = {os.path.basename(sys.argv[2]): audit_cfg(sys.argv[2])}; name = os.path.basename(sys.argv[2]).replace(".json", "")
    else:
        res = {tag: audit(tag) for tag in sys.argv[1:]}; name = "_".join(sys.argv[1:])
    json.dump(res, open(f"{D}/solid_audit_{name}.json", "w"), indent=1)
    hdr = "| family | " + " | ".join(f"{t}: tiles with height-field-only obstacles / tiles (levels affected; tiles losing solids to the slot cap), solid shapes per tile" for t in res) + " |"
    lines = [hdr, "|---" * (len(res) + 1) + "|"]
    fams = {t: per_family(a) for t, a in res.items()}
    for f in sorted({f for a in fams.values() for f in a}):
        cells = []
        for t in res:
            c = fams[t].get(f, collections.Counter())
            cells.append("%d / %d (%d; %d), %.1f" % (c["raster_only_tiles"], c["tiles"], c["levels"], c["dropped"], c["solid"] / max(c["tiles"], 1)))
        lines.append("| %s | %s |" % (f, " | ".join(cells)))
    txt = "\n".join(lines)
    open(f"{D}/solid_audit_{name}.md", "w").write(txt + "\n")
    print(txt)
