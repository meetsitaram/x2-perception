"""Object audit (2026-11-30; user: "Fix them once and for all - include every detail we have in the terrain maps and tiles including
walls, side rails, shrubs on the hills, everything"). Per goal tile from terrain-park extended_v5: every OBJECT of its source tile
(box, cylinder, mesh: wall, rail, post, bush, rock, car, plant, wedge, tread ...) within KEEP_M (2 m) of the route (spawn + waypoints,
by the object's footprint) must be solid geometry that the sim loads:
  stage 3: the tile's prop boxes + its per-world boxes (tile_walls) that get a slot (the nearest `wall_slots` to the route, as
           acp/data.py picks them);
  stage 1: the prop boxes stored for each reference clip cut from that tile (--props / --manifest).
An object counts as loaded when >= COVER_FRAC of points sampled inside it lie inside a loaded box (any rotation) grown COVER_GROW.
Not required (said to the user): label "ground"; "stair_zone" (an annotation, no geometry); flat covers whose top is < FLAT_M (4 cm)
above the tile ground (lawn, paving slabs, gravel-sized meshes: ground, the physics raster carries them). Everything else, door
headers included, is required. Families not from extended_v5 (stairs_up/down, blocks, logs, corridor, flat_turns) have no source
objects here (their props are boxes already) and are listed as "n/a".

    python3 tools/audit_objects.py --goals <goal_tiles.json> [--wall-slots 256] [--props <props.json> --manifest <manifest.json>] [--out <json>]
Library: audit(goal_json, wall_slots, props=None, manifest=None) -> {"stage3": {family: row}, "stage1": {family: row}, "drops": [...]}.

Apparatus tiles (2026-12-03, user: "You can go ahead"): the families in APP_FAMS have no extended_v5 source tile; their solids are the
eval's apparatus build (tile_walls of the goal file). They are accepted only on the result of the solid audit eval/tools/audit_app_tiles.py,
a stamp "<goal file>.app_solid_audit.json" in APP_AUDIT_DIR (or beside the goal file): the stamp must match the apparatus tiles of this
goal (content sha256), the goal file and the physics raster must still have the sha256 the stamp names, the wall_slots must match, and the
audit must report 0 height-field-only faces, 0 dropped solids and 0 waypoints inside a box. Otherwise every apparatus tile counts as
dropped and the gate refuses. This file holds no apparatus geometry, only the family names.
"""
import argparse, collections, glob, hashlib, json, math, os, sys
import numpy as np

E5 = os.environ.get("EXT5_DIR", "/mnt/filesystem-g4/data/terrains/extended_v5")
E5_TRAIN = os.environ.get("EXT5_TRAIN_DIR", os.path.dirname(E5.rstrip("/")) + "/extended_v5_train")
KEEP_M, COVER_GROW, COVER_FRAC, FLAT_M = 2.0, 0.02, 0.95, 0.04
COVER_FRAC_ROUND = 0.90     # icospheres (rocks, plants, bushes as meshes: 42 / 162 vertices) are stacked discs in solid_prims: 93.8-94.7 % of
                            # a plant's volume (v5t); the rest is the rounded shoulders. Every other shape needs COVER_FRAC.
NOT_OBJECT = ("ground", "stair_zone")
APP_FAMS = ("ext_app_ours", "ext_app_nist")
APP_SLOPE_SHARE_PHYS, APP_SLOPE_SHARE_DESIGN = 0.001, 0.01      # share of sloped walkable cells over 3 cm (eval/tools/slope_check.py)
APP_AUDIT_DIR = os.environ.get("ACP_APP_AUDIT_DIR", "/mnt/filesystem-g4/tracks/acp/data/goals")


def app_content_sha(G):
    """sha256 of the apparatus tiles of a goal dict and their tile_walls (canonical JSON): ties a stamp to this goal content"""
    tiles = sorted((t for t in G["tiles"] if t["family"] in APP_FAMS), key=lambda t: t["name"])
    tw = G.get("tile_walls") or {}
    ids = sorted({(t.get("info") or {}).get("tile_id") for t in tiles} - {None})
    blob = json.dumps([tiles, {i: tw.get(i) for i in ids}], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def app_audit_check(G, wall_slots, stamp_dir=None):
    """(ok, reason, stamp) for the apparatus tiles of G from the audit_app_tiles.py stamp (see the module note)"""
    want = app_content_sha(G)
    d = stamp_dir or APP_AUDIT_DIR
    stamps = sorted(glob.glob(os.path.join(d, "*.app_solid_audit.json")))
    S = None
    for sp in stamps:
        try:
            st = json.load(open(sp))
        except Exception:
            continue
        if st.get("app_content_sha256") == want:
            S, sdir = st, os.path.dirname(sp); break
    if S is None:
        return False, "no apparatus solid-audit stamp for this goal content in %s (%d stamps)" % (d, len(stamps)), None

    def find(name, subs):
        for sub in subs:
            q = os.path.normpath(os.path.join(sdir, sub, name))
            if os.path.exists(q):
                return q
        return None
    gp, hp = find(S["goal_file"], (".",)), find(S["hmap_phys_file"], (".", "../clips"))
    if gp is None or file_sha(gp) != S["goal_sha256"]:
        return False, "goal file %s missing or changed since the solid audit" % S["goal_file"], S
    if hp is None or file_sha(hp) != S["hmap_phys_sha256"]:
        return False, "physics raster %s missing or changed since the solid audit" % S["hmap_phys_file"], S
    if int(S.get("wall_slots", -1)) != int(wall_slots):
        return False, "solid audit ran with wall_slots %s, gate uses %d" % (S.get("wall_slots"), wall_slots), S
    n = {k: int(S.get(k, -1)) for k in ("hf_only_faces", "hf_only_tiles", "dropped_solids", "waypoints_in_box")}
    if any(v != 0 for v in n.values()):
        return False, "solid audit not clean: %s" % n, S
    # 2026-12-04 slope check (wedge slabs in the planner's map of the apparatus tiles): the stamp must carry it, within the limits, and
    # the scan raster must still be the one audited
    if "slope_map_phys_share" not in S or "hmap_scan_sha256" not in S or int(S.get("slope_cells", 0)) <= 0:
        return False, "solid audit stamp has no slope check (map vs physics vs design on sloped cells): re-run audit_app_tiles.py", S
    sp_ = find(S["hmap_scan_file"], (".", "../clips"))
    if sp_ is None or file_sha(sp_) != S["hmap_scan_sha256"]:
        return False, "scan raster %s missing or changed since the slope check" % S["hmap_scan_file"], S
    if float(S["slope_map_phys_share"]) > APP_SLOPE_SHARE_PHYS or float(S["slope_map_design_share"]) > APP_SLOPE_SHARE_DESIGN:
        return False, "slope check failed: sloped cells over 3 cm, map vs physics %.4f (limit %.4f), map vs design %.4f (limit %.4f), max %.3f m" % (
            float(S["slope_map_phys_share"]), APP_SLOPE_SHARE_PHYS, float(S["slope_map_design_share"]), APP_SLOPE_SHARE_DESIGN, float(S.get("slope_max_m", -1))), S
    return True, "ok", S


def quat_R(q):
    w, x, y, z = [float(v) for v in q]
    n = math.sqrt(w * w + x * x + y * y + z * z); w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def box_q(b):
    if isinstance(b, dict):
        if b.get("quat") is not None:
            return b["quat"]
        y = float(b.get("yaw", 0.0)); return [math.cos(y / 2), 0.0, 0.0, math.sin(y / 2)]
    return b[6:10]


def as_boxes(lst):
    """dict boxes (props) or [c, h, q] rows (tile_walls) -> (n, 3) centres, (n, 3) halves, (n, 3, 3) rotations"""
    if not lst:
        return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3, 3))
    c = np.array([b["center"] if isinstance(b, dict) else b[:3] for b in lst], float)
    h = np.array([b["half"] if isinstance(b, dict) else b[3:6] for b in lst], float)
    R = np.stack([quat_R(box_q(b)) for b in lst])
    return c, h, R


def covered(P, boxes, grow=COVER_GROW):
    """(m,) mask: points P (m, 3) inside any box (c, h, R) grown `grow`"""
    c, h, R = boxes
    out = np.zeros(len(P), bool)
    for k in range(0, len(c), 256):
        loc = np.einsum("nji,mnj->mni", R[k:k + 256], P[:, None, :] - c[None, k:k + 256])      # (m, n, 3) box frame
        out |= (np.abs(loc) <= h[None, k:k + 256] + grow).all(-1).any(-1)
    return out


def route_dist(boxes, P):
    """footprint (xy, in each box's frame like acp/data.py wall_order) distance of each box to the dense route points P (k, 2)"""
    c, h, R = boxes
    if not len(c):
        return np.zeros(0)
    d = np.concatenate((P[None, :, :2] - c[:, None, :2], np.zeros((len(c), len(P), 1))), -1)
    loc = np.einsum("nji,nkj->nki", R, d)
    return np.linalg.norm(np.clip(np.abs(loc) - h[:, None], 0, None)[..., :2], axis=-1).min(1)


def dense(P, step=0.1):
    P = np.asarray(P, float)[:, :2]
    seg = [P[:1]]
    for a, b in zip(P[:-1], P[1:]):
        m = max(1, int(math.ceil(float(np.linalg.norm(b - a)) / step)))
        seg.append(a + (b - a) * (np.arange(1, m + 1) / m)[:, None])
    return np.concatenate(seg)


class Source:
    """objects of the extended_v5 source tiles: label, sample points inside (local tile frame), top above the tile ground"""

    def __init__(self):
        self.cache, self.meta = {}, {}

    def tile(self, tile_id):
        typ = tile_id.rsplit("_L", 1)[0]
        if typ not in self.cache:
            d = E5_TRAIN if os.path.exists(f"{E5_TRAIN}/{typ}.npz") else E5
            if not os.path.exists(f"{d}/{typ}.npz"):
                return None
            z = np.load(f"{d}/{typ}.npz"); meta = json.load(open(f"{d}/{typ}.json"))
            self.cache[typ] = (z, {t["tile_id"]: t["index"] for t in meta["tiles"]})
            self.meta.update({t["tile_id"]: t for t in meta["tiles"]})
        z, idx = self.cache[typ]
        if tile_id not in idx:
            return None
        return z, idx[tile_id]

    def objects(self, tile_id):
        r = self.tile(tile_id)
        if r is None:
            return None
        z, i = r
        lab = lambda a, k: str(z["labels"][z[a][k]])
        gk = [k for k in range(z["box_start"][i], z["box_start"][i + 1]) if lab("box_label", k) == "ground"]
        g_top = float(z["box_center"][gk[0]][2] + z["box_half"][gk[0]][2]) if gk else 0.0
        g = np.linspace(-0.9, 0.9, 5)
        G = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
        out = []
        for k in range(z["box_start"][i], z["box_start"][i + 1]):
            L = lab("box_label", k)
            if L in NOT_OBJECT:
                continue
            c, h, R = z["box_center"][k].astype(float), z["box_half"][k].astype(float), quat_R(z["box_quat"][k])
            if "box_shape" in z.files and int(z["box_shape"][k]) == 1:          # cylinder along local x: half length h[0], radius h[1]
                rr = np.sqrt(G[:, 1] ** 2 + G[:, 2] ** 2) <= 0.9                  # (until 2026-12-05 read as radius h[0] about local z)
                loc = G[rr] * np.array([h[0], h[1], h[1]])
            else:
                loc = G * h
            P = c + loc @ R.T
            top = float(c[2] + np.abs(R[2]) @ h)
            out.append(dict(kind="box", k=int(k), label=L, P=P, top=top - g_top, center=c, half=h))
        for k in range(z["mesh_start"][i], z["mesh_start"][i + 1]):
            L = lab("mesh_label", k)
            if L in NOT_OBJECT:
                continue
            v = z["mesh_vertices"][z["mesh_vert_start"][k]:z["mesh_vert_start"][k + 1]].astype(float)
            f = z["mesh_faces"][z["mesh_face_start"][k]:z["mesh_face_start"][k + 1]].astype(int)
            if len(f) and f.max() >= len(v):                                     # faces indexed into the whole vertex array
                f = f - int(z["mesh_vert_start"][k])
            P = inside_points(v, f)
            out.append(dict(kind="mesh", k=int(k), label=L, P=P, nv=len(v), v=v, in_raster=bool(z["mesh_in_raster"][k]), top=float(v[:, 2].max()) - max(float(v[:, 2].min()), g_top)))
        return out


def inside_points(v, f, n=9):
    """points of an n^3 grid over the mesh's box (inset 3 %) that lie inside the closed mesh (vertical ray parity over its
    triangles; works for the non-convex ring sectors too); the vertices pulled toward the centroid if none"""
    lo, hi = v.min(0), v.max(0); pad = (hi - lo) * 0.03
    g = [np.linspace(lo[i] + pad[i], hi[i] - pad[i], n) for i in range(3)]
    Q = np.stack(np.meshgrid(*g, indexing="ij"), -1).reshape(-1, 3)
    if len(f):
        a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
        d = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
        ok = np.abs(d) > 1e-12; a, b, c, d = a[ok], b[ok], c[ok], d[ok]
        l1 = ((b[None, :, 1] - c[None, :, 1]) * (Q[:, None, 0] - c[None, :, 0]) + (c[None, :, 0] - b[None, :, 0]) * (Q[:, None, 1] - c[None, :, 1])) / d
        l2 = ((c[None, :, 1] - a[None, :, 1]) * (Q[:, None, 0] - c[None, :, 0]) + (a[None, :, 0] - c[None, :, 0]) * (Q[:, None, 1] - c[None, :, 1])) / d
        l3 = 1 - l1 - l2
        inn = (l1 > 1e-9) & (l2 > 1e-9) & (l3 > 1e-9)
        zh = l1 * a[None, :, 2] + l2 * b[None, :, 2] + l3 * c[None, :, 2]
        par = ((zh > Q[:, None, 2]) & inn).sum(1) % 2 == 1
        if par.sum() >= 8:
            return Q[par]
    cen = v.mean(0)
    return np.concatenate((cen[None], cen + 0.85 * (v - cen), cen + 0.5 * (v - cen)))


def tile_offset_boxes(objs, walls):
    """world offset from the plain boxes, which import_extended_v5 copies unchanged (centre + offset, same half extents)"""
    c, h, _ = walls
    if not len(c):
        return None
    votes = collections.Counter()
    for o in objs:
        if o["kind"] != "box" or "half" not in o:
            continue
        m = np.all(np.abs(h - o["half"]) < 2e-3, axis=1)
        for wc in c[m]:
            dd = np.round(wc - o["center"], 2)
            if abs(dd[2]) < 0.02:
                votes[(dd[0], dd[1])] += 1
    if not votes:
        return None
    (dx, dy), n = votes.most_common(1)[0]
    return np.array([dx, dy, 0.0]) if n >= 2 or len([o for o in objs if o["kind"] == "box"]) == 1 else None


def tile_offset_meshes(objs, walls, n_obj=6):
    """world offset of a mesh-only tile (wedge_field): convert a few source meshes with the import's own converter
    (solid_prims.mesh_boxes, deterministic) and vote on world-minus-local centre of tile solids with the same half extents"""
    c, h, _ = walls
    if not len(c):
        return None
    import solid_prims as SP
    votes = collections.Counter()
    for o in [o for o in objs if o["kind"] == "mesh"][:n_obj]:
        try:
            mb = SP.mesh_boxes(o["v"], o["label"], {}) or []
        except Exception:
            mb = []
        for cc, hh, q in mb:
            m = np.all(np.abs(h - np.asarray(hh)) < 2e-3, axis=1)
            for wc in c[m]:
                dd = np.round(wc - np.asarray(cc), 2)
                if abs(dd[2]) < 0.02:
                    votes[(dd[0], dd[1])] += 1
    if not votes:
        return None
    (dx, dy), n = votes.most_common(1)[0]
    return np.array([dx, dy, 0.0]) if n >= 2 else None


def tile_offset(src_tile, t):
    """world offset of the tile: the most common shift between the goal tile's spawn / waypoints and the source tile's route points
    (import_extended_v5 places tile centres at X0 + 8 L + 4 and row centres 8 m apart; routes are copied shifted)"""
    if src_tile is None:
        return None
    S = []
    for r in src_tile.get("routes", []):
        S.append(r["start"][:2]); S += [w[:2] for w in r["waypoints"]]
    for sp in src_tile.get("spawns", []):
        S.append([sp["x"], sp["y"]])
    if not S:
        return None
    S = np.array(S, float); Q = np.array([t["spawn"][:2]] + [w[:2] for w in t["route"]], float)
    d = np.round((Q[:, None] - S[None]).reshape(-1, 2), 2)
    vals, cnt = np.unique(d, axis=0, return_counts=True)
    ok = [i for i in np.argsort(-cnt) if abs(((vals[i][0] - 4.0) % 8.0)) < 0.03 or abs(((vals[i][0] - 4.0) % 8.0) - 8.0) < 0.03]
    if not ok:
        return None
    return np.array([vals[ok[0]][0], vals[ok[0]][1], 0.0])


def audit(goal_json, wall_slots=256, props=None, manifest=None, keep=KEEP_M, do_stage3=True):
    G = json.load(open(goal_json)) if isinstance(goal_json, str) else goal_json
    TW = G.get("tile_walls") or {}
    src = Source()
    s3 = collections.defaultdict(collections.Counter); s1 = collections.defaultdict(collections.Counter)
    drops, labels3 = [], collections.defaultdict(collections.Counter)
    off_cache, obj_cache = {}, {}
    cover_of = collections.defaultdict(list)
    by_name = {t["name"]: t for t in G["tiles"]}

    def prepare(t):
        tid = (t.get("info") or {}).get("tile_id")
        if tid not in obj_cache:
            objs = src.objects(tid) if tid else None
            walls = as_boxes(TW.get(tid, []))
            off = (tile_offset_boxes(objs, walls) if objs else None)
            if off is None and objs:
                off = tile_offset_meshes(objs, walls)
            if off is None and objs:
                off = tile_offset(src.meta.get(tid), t)
            obj_cache[tid] = (objs, walls, off)
        return tid, obj_cache[tid]

    def check(t, loaded, row, stage, clip=None):
        tid, (objs, walls, off) = prepare(t)
        if objs is None:
            row["n/a (not extended_v5)"] += 1; return
        if not objs:
            row["tiles without objects (raster only)"] += 1; return
        if off is None:
            row["tile offset not found"] += 1; drops.append(dict(stage=stage, tile=t["name"], why="offset")); return
        P = dense([t["spawn"][:2]] + [w[:2] for w in t["route"]])
        row["tiles"] += 1
        for o in objs:
            Pw = o["P"] + off
            if np.sqrt(((Pw[:, None, :2] - P[None]) ** 2).sum(-1)).min() > keep + 0.0:
                continue                                       # samples are inside the object: footprint within keep of the route
            if o["top"] < FLAT_M:
                row["flat covers (<4 cm, ground)"] += 1; continue
            row["objects"] += 1
            if covered(Pw, loaded).mean() >= (COVER_FRAC_ROUND if o.get("nv") in (42, 162) else COVER_FRAC):
                row["loaded"] += 1
            else:
                row["dropped"] += 1
                if stage == "stage3":
                    labels3[t["family"]][o["label"]] += 1
                cover_of[(stage, t["family"], o["label"], o["kind"], o.get("nv", 0))].append(round(float(covered(Pw, loaded).mean()), 3))
                if len(drops) < 400:
                    drops.append(dict(stage=stage, tile=t["name"], clip=clip, label=o["label"], kind=o["kind"], k=o["k"],
                                      cover=round(float(covered(Pw, loaded).mean()), 3)))

    seen_tid = set()
    app = [t for t in (G["tiles"] if do_stage3 else []) if t["family"] in APP_FAMS]
    if app:
        ok, why, S = app_audit_check(G, wall_slots)
        for t in app:
            r = s3[t["family"]]; r["tiles"] += 1; r["apparatus (solid audit stamp)"] += 1
            if not ok:
                r["dropped"] += 1
        if not ok:
            drops.append(dict(stage="stage3", tile="apparatus families", why=why))
    for t in (G["tiles"] if do_stage3 else []):
        if t["family"] in APP_FAMS:
            continue
        if not t["family"].startswith("ext_"):
            s3[t["family"]]["n/a (not extended_v5)"] += 1; continue
        tid, (objs, walls, off) = prepare(t)
        c, h, R = walls
        if len(c) > wall_slots:
            from_route = route_dist(walls, dense([t["spawn"][:2]] + [w[:2] for w in t["route"]]))
            keep_i = np.argsort(from_route, kind="stable")[:wall_slots]
            walls = (c[keep_i], h[keep_i], R[keep_i])
        pb = as_boxes(t.get("boxes", []))
        loaded = tuple(np.concatenate((a, b)) for a, b in zip(walls, pb))
        check(t, loaded, s3[t["family"]], "stage3")
    if props is not None:
        Pp = json.load(open(props)) if isinstance(props, str) else props
        M = json.load(open(manifest)) if isinstance(manifest, str) else manifest
        for c_ in M["clips"]:
            t = by_name.get(c_["route"])
            fam = c_["family"]
            if t is None or not fam.startswith("ext_") or fam in APP_FAMS:
                s1[fam]["n/a (not extended_v5)"] += 1; continue
            check(t, as_boxes(Pp.get(c_["clip"], [])), s1[fam], "stage1", c_["clip"])
    return dict(keep_m=keep, wall_slots=wall_slots, stage3={f: dict(v) for f, v in sorted(s3.items())},
                stage1={f: dict(v) for f, v in sorted(s1.items())}, stage3_dropped_labels={f: dict(v) for f, v in labels3.items()},
                dropped_cover={"|".join(map(str, k)): dict(n=len(v), min=min(v), median=sorted(v)[len(v) // 2], max=max(v)) for k, v in sorted(cover_of.items())},
                drops=drops)


def sources_present(G):
    """every extended_v5 source file the goal tiles need is readable here (else the audit cannot see their objects)"""
    src = Source()
    tids = {(t.get("info") or {}).get("tile_id") for t in G["tiles"] if t["family"].startswith("ext_") and t["family"] not in APP_FAMS}
    return all(src.tile(tid) is not None for tid in tids if tid)


def total_dropped(res):
    return sum(r.get("dropped", 0) + r.get("tile offset not found", 0) for st in ("stage3", "stage1") for r in res[st].values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--goals", required=True); ap.add_argument("--wall-slots", type=int, default=256)
    ap.add_argument("--props"); ap.add_argument("--manifest"); ap.add_argument("--out"); ap.add_argument("--families", default=""); ap.add_argument("--stage1-only", action="store_true")
    a = ap.parse_args()
    G = json.load(open(a.goals))
    if a.families:
        fs = a.families.split(","); G = dict(G, tiles=[t for t in G["tiles"] if t["family"] in fs])
    res = audit(G, a.wall_slots, a.props, a.manifest, do_stage3=not a.stage1_only)
    for st in ("stage3", "stage1"):
        for f, r in res[st].items():
            print(st, f, r)
    print("stage3 dropped labels", res["stage3_dropped_labels"])
    print("TOTAL DROPPED", total_dropped(res))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    sys.exit(0 if total_dropped(res) == 0 else 4)


if __name__ == "__main__":
    main()
