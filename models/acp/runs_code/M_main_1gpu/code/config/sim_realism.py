"""Loader and gates for config/sim_realism.yaml: the realism settings every simulation must use (user, 2026-11-30: "Can we have a
config file that needs to be loaded for every sim with these settings and make it a hard requirement?").

Library (every sim entry point):
    import sim_realism as SR
    rec = SR.require("acp_training", {"training_p": 0.4, ...}, record="<run>/launch_flags.txt")   # raises RealismError on mismatch
    SR.heightfield_gate("<data cfg>.json", families=[...], record=...)                             # raises on height-field obstacles
    SR.check_mjcf_scene(model)                                                                       # deploy sim scenes (mujoco model)
CLI (shell launchers):
    python3 config/sim_realism.py check <entry> KEY=VALUE ... [--record FILE]
    python3 config/sim_realism.py gate --cfg <data cfg> [--families a,b] [--record FILE]
    python3 config/sim_realism.py scene <scene.xml> [--record FILE]
Exit code 3 and a message on refusal.

Deviation only by SIM_REALISM_OVERRIDE="key=value,..." (each override printed in red and written into the record) and, for
height-field obstacles, ACP_ALLOW_HEIGHTFIELD="family,..." (same). The file is found at $SIM_REALISM_CONFIG, else as
config/sim_realism.yaml in this file's folder or any folder above the caller / the working directory.
"""
import hashlib
import json
import os
import sys
import time

RED, OFF = "\033[1;31m", "\033[0m"


class RealismError(RuntimeError):
    pass


def _red(msg):
    print(RED + msg + OFF, file=sys.stderr, flush=True)


def find_config(start=None):
    p = os.environ.get("SIM_REALISM_CONFIG")
    if p:
        if not os.path.isfile(p):
            raise RealismError(f"SIM_REALISM_CONFIG={p}: no such file")
        return p
    here = os.path.dirname(os.path.abspath(__file__))
    if os.path.isfile(os.path.join(here, "sim_realism.yaml")):
        return os.path.join(here, "sim_realism.yaml")
    for s in [start, os.getcwd()]:
        if not s:
            continue
        d = os.path.abspath(s if os.path.isdir(s) else os.path.dirname(s))
        while True:
            c = os.path.join(d, "config", "sim_realism.yaml")
            if os.path.isfile(c):
                return c
            if os.path.dirname(d) == d:
                break
            d = os.path.dirname(d)
    raise RealismError("config/sim_realism.yaml not found (set SIM_REALISM_CONFIG or run from the repo / track folder): "
                       "every simulation must load it (user rule 2026-11-30)")


def _scalar(v):
    v = v.strip()
    if v.startswith("[") and v.endswith("]"):
        return [_scalar(x) for x in v[1:-1].split(",") if x.strip()]
    if v in ("true", "True"):
        return True
    if v in ("false", "False"):
        return False
    if v in ("null", "~", ""):
        return None
    try:
        return int(v)
    except ValueError:
        pass
    try:
        return float(v)
    except ValueError:
        return v.strip("'\"")


def _parse(text):
    """the YAML subset of sim_realism.yaml: nested mappings by indentation, scalars, inline lists, # comments"""
    root, stack = {}, [(-1, None)]
    stack[0] = (-1, root)
    for raw in text.splitlines():
        line = raw.split(" #")[0].rstrip() if not raw.lstrip().startswith("#") else ""
        if not line.strip():
            continue
        ind = len(line) - len(line.lstrip())
        k, _, v = line.strip().partition(":")
        while stack[-1][0] >= ind:
            stack.pop()
        cur = stack[-1][1]
        if v.strip() == "":
            cur[k] = {}; stack.append((ind, cur[k]))
        else:
            cur[k] = _scalar(v)
    return root


def load(path=None, start=None):
    """(settings dict, sha256 of the file, path)"""
    p = path or find_config(start)
    if not os.path.isfile(p):
        raise RealismError(f"{p}: no such file (every simulation must load config/sim_realism.yaml)")
    raw = open(p, "rb").read()
    try:
        import yaml
        cfg = yaml.safe_load(raw.decode())
    except ImportError:
        cfg = _parse(raw.decode())
    if not isinstance(cfg, dict) or cfg.get("version") != 1:
        raise RealismError(f"{p}: not a version-1 sim realism file")
    return cfg, hashlib.sha256(raw).hexdigest(), p


def expected(cfg, entry):
    """flat {key: value} of the sections an entry must match (strike_perturbation.training -> training_* keys)"""
    secs = (cfg.get("entries") or {}).get(entry)
    if secs is None:
        raise RealismError(f"sim realism: no entry {entry!r} in the config")
    out = {}
    for s in secs:
        sec, _, pre = s.partition(".")
        d = cfg.get(sec) or {}
        for k, v in d.items():
            if not pre or k.startswith(pre + "_"):
                out[k] = v
    return out


def overrides():
    out = {}
    for kv in [x for x in os.environ.get("SIM_REALISM_OVERRIDE", "").split(",") if x.strip()]:
        k, _, v = kv.partition("=")
        out[k.strip()] = _scalar(v)
    return out


def _same(a, b):
    if isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
        return isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, bool) or isinstance(b, bool):
        return bool(a) == bool(b)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) <= 1e-9 * max(1.0, abs(float(a)))
    return a == b


def write_record(record, rec):
    if record:
        os.makedirs(os.path.dirname(os.path.abspath(record)) or ".", exist_ok=True)
        with open(record, "a") as f:
            f.write("sim_realism " + json.dumps(rec, sort_keys=True) + "\n")


def require(entry, actual, record=None, path=None, start=None):
    """the entry's own settings `actual` against the config; RealismError on any mismatch not covered by SIM_REALISM_OVERRIDE"""
    cfg, sha, p = load(path, start)
    exp = expected(cfg, entry)
    ov = overrides()
    bad, used = [], {}
    for k, a in actual.items():
        if k not in exp:
            continue
        if not _same(exp[k], a):
            if k in ov and _same(ov[k], a):
                used[k] = a
                _red(f"SIM REALISM OVERRIDE ({entry}): {k} = {a!r} (config: {exp[k]!r})")
            else:
                bad.append(f"{k}: run has {a!r}, config/sim_realism.yaml requires {exp[k]!r}")
    if bad:
        raise RealismError(f"sim realism ({entry}) refused, settings disagree with {p}:\n  " + "\n  ".join(bad) +
                           "\n  (deviate only with SIM_REALISM_OVERRIDE=\"key=value,...\", recorded in the launch record)")
    rec = dict(entry=entry, config=p, sha256=sha, time=time.strftime("%Y-%m-%dT%H:%M:%S"), checked={k: actual[k] for k in actual if k in exp},
               overrides=used)
    write_record(record, rec)
    return rec


def _audit_module():
    here = os.path.dirname(os.path.abspath(__file__))
    for d in [os.environ.get("ACP_TOOLS_DIR", ""), os.path.join(here, "..", "models", "acp", "code", "tools"), os.path.join(here, "..", "code", "tools")]:
        if d and os.path.isfile(os.path.join(d, "audit_solid.py")):
            sys.path.insert(0, os.path.abspath(d))
            import audit_solid
            return audit_solid
    raise RealismError("solid audit (models/acp/code/tools/audit_solid.py) not found: set ACP_TOOLS_DIR")


def heightfield_gate(data_cfg=None, families=None, record=None, result=None, path=None, label=None):
    """refuse when any family of a run has a height-field-only obstacle (config solid_obstacles; audit_solid). data_cfg: a data cfg
    json (goal tiles + physics raster + wall_slots), or result: an audit result {family|level: row} already computed.
    Returns {family: tiles with height-field-only obstacles} (all zero when it passes)."""
    cfg, sha, p = load(path)
    so = cfg.get("solid_obstacles") or {}
    if not so.get("required", True):
        raise RealismError(f"{p}: solid_obstacles.required must stay true (user rule 2026-11-30)")
    A = _audit_module()
    A.FACE_M, A.COVER_GROW, A.DROP_M = float(so.get("face_m", 0.04)), float(so.get("cover_grow_m", 0.02)), float(so.get("drop_m", 0.6))
    res = result if result is not None else _cached_audit(A, data_cfg, families)
    fam_rows = A.per_family(res)
    fams = families if families is not None else list(fam_rows)
    counts = {f: int(fam_rows.get(f, {}).get("raster_only_tiles", 0)) for f in fams}
    allow = set(so.get("allow_heightfield_families") or []) | {x for x in os.environ.get("ACP_ALLOW_HEIGHTFIELD", "").split(",") if x}
    for f in sorted(allow & {f for f, n in counts.items() if n}):
        _red(f"SIM REALISM OVERRIDE: height-field obstacles ALLOWED in {f} ({counts[f]} tiles) by ACP_ALLOW_HEIGHTFIELD")
    bad = {f: n for f, n in counts.items() if n and f not in allow}
    rec = dict(entry="heightfield_gate", data=label or data_cfg, config=p, sha256=sha, families_tiles_with_heightfield_obstacles=counts,
               allowed=sorted(allow & set(counts)), passed=not bad)
    write_record(record, rec)
    if bad:
        raise RealismError(f"sim realism refused: height-field-only obstacles (tiles per family) {bad} in {label or data_cfg}. "
                           "Every obstacle must be solid (config/sim_realism.yaml solid_obstacles; models/acp/code/tools/audit_solid.py). "
                           "Fix the data (tools/import_extended_v5.py SOLID_ALL=1) or, with the user's word, ACP_ALLOW_HEIGHTFIELD=<families>.")
    return counts


def _cached_audit(A, data_cfg, families):
    """audit of a data cfg, cached next to it, keyed by the sizes and times of the files it reads and the audit's own code"""
    c = json.load(open(data_cfg))
    gt = c["goal_tiles"]["file"] if isinstance(c.get("goal_tiles"), dict) else c.get("goal_tiles")
    if not gt or not c.get("hmap_phys"):
        # 2026-11-30 (deploy/eval agent's gate review): this used to return {} = pass. A cfg without goal tiles is reference-only
        # (acp.realism_gate.solid_objects audits its props); one without a physics raster cannot be audited: both refused here
        raise RealismError("sim realism refused: %s has %s; the height-field audit needs goal tiles and hmap_phys (reference-only cfgs: "
                           "python -m acp.realism_gate, which audits their props)" % (data_cfg, "no goal_tiles" if not gt else "no hmap_phys"))
    files = [gt, os.path.join(c["dir"], c["hmap_phys"]), A.__file__, os.path.join(os.path.dirname(A.__file__), "solid_prims.py")]
    key = hashlib.sha256(json.dumps([[f, os.path.getsize(f), int(os.path.getmtime(f))] for f in files] + [int(c.get("wall_slots", 0)), A.FACE_M,
                                     A.COVER_GROW, A.DROP_M]).encode()).hexdigest()[:16]
    cp = os.path.join(os.path.dirname(os.path.abspath(data_cfg)), f".{os.path.basename(data_cfg)}.solid_audit.{key}.json")
    if os.path.exists(cp):
        return json.load(open(cp))
    res = A.audit_cfg(data_cfg)
    tmp = cp + f".tmp{os.getpid()}"
    json.dump(res, open(tmp, "w")); os.replace(tmp, cp)
    return res


def solid_override():
    """the one way past the solid gate of a scene / course: SIM_REALISM_OVERRIDE="solid_obstacles=off" (with the user's word)"""
    v = overrides().get("solid_obstacles")
    return v is not None and str(v).lower() in ("off", "false", "0", "no")


SOLID_OVERRIDE_HINT = 'SIM_REALISM_OVERRIDE="solid_obstacles=off" (only with the user\'s word; printed in red, recorded)'


# ---- solid boxes past their source cells (2026-12-01; docs/FINDINGS.md "Phantom obstacle at button 3"): a riser box (tools/
# solid_prims.raster_risers: half width RISER_W / 2 = 0.08 m across the edge, no roll) tilted to a sloped edge sweeps 2 hz |sin(tilt)|
# along the edge; reach past its source edge = 0.03 cos(tilt) + 2 hz |sin(tilt)| (the measure of
# eval/out/ft1_026500_button3_renders/tools/train_risers_audit.py), counted when that reach holds free space (riser_reach). The solid audit only checks that raster steps are covered and
# seen_phys passes because the phantom is in map and physics alike, so this is its own check. Override only with the user's word:
# SIM_REALISM_OVERRIDE="riser_reach=off" (printed, recorded).
RISER_HALF_W, RISER_REACH_MAX = 0.08, 0.03


def _qR(q):
    import numpy as np
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def riser_reach(rows, floor=None, n_grid=7):
    """rows: iterable of (group key, [cx, cy, cz, hx, hy, hz, qw, qx, qy, qz]) (group = one tile / course: boxes that coexist);
    floor: optional f(P (n, 2)) -> ground height. Returns (riser boxes, list of (key, reach m, tilt deg, free-space points)) of the
    riser boxes that reach more than RISER_REACH_MAX past their source edge INTO FREE SPACE: points of the box more than 3 cm beyond
    its top edge (the edge it was fitted to, projected; the original design extends it 3 cm past the source) that are above the floor
    + 2 cm, below floor + 1.4 m and inside no other box of the group. A tilted box whose sweep lies inside other boxes (the end caps of tools/solid_prims.raster_risers)
    adds no volume and passes; the formula reach alone (0.03 cos + 2 hz |sin|) flags it but does not fail it."""
    import math
    import numpy as np
    groups = {}
    for key, w in rows:
        groups.setdefault(key, []).append(np.asarray(w, float))
    a = np.linspace(-1, 1, n_grid)
    G = np.stack(np.meshgrid(a, a, a, indexing="ij"), -1).reshape(-1, 3)
    n, bad = 0, []
    for key, W in groups.items():
        W = np.stack(W)
        Rs = [_qR(w[6:10]) for w in W]
        rad = np.linalg.norm(W[:, 3:6], axis=1)
        for k, w in enumerate(W):
            hx, hy, hz = w[3:6]; R = Rs[k]
            if abs(hy - RISER_HALF_W) > 1e-4 or abs(R[2, 1]) > 1e-3:
                continue
            n += 1
            sa = min(abs(R[2, 0]), 1.0); ca = math.sqrt(max(1.0 - sa * sa, 0.0))
            past = RISER_REACH_MAX * ca + 2 * hz * sa
            if past <= RISER_REACH_MAX + 1e-3:
                continue
            u = R[:2, 0] / max(np.linalg.norm(R[:2, 0]), 1e-9); smid = (w[:2] + R[:2, 2] * hz) @ u
            P = w[:3] + (G * w[3:6]) @ R.T
            P = P[np.abs(P[:, :2] @ u - smid) > hx * ca + RISER_REACH_MAX + 1e-3]   # beyond the top edge (on the source edge) + 3 cm
            if floor is not None and len(P):
                f = floor(P[:, :2]); P = P[(P[:, 2] > f + 0.02) & (P[:, 2] < f + 1.4)]
            if len(P):
                near = np.nonzero(np.linalg.norm(W[:, :3] - w[:3], axis=1) <= rad + rad[k] + 1e-6)[0]
                ins = np.zeros(len(P), bool)
                for kk in near:
                    if kk == k:
                        continue
                    loc = (P - W[kk, :3]) @ Rs[kk]; ins |= np.all(np.abs(loc) <= W[kk, 3:6] + 2e-3, axis=1)
                P = P[~ins]
            if len(P):
                bad.append((key, round(past, 3), round(math.degrees(math.asin(sa)), 1), int(len(P))))
    return n, bad


def require_riser_reach(rows, label, record=None, floor=None):
    """refuse (RealismError) when any riser box reaches past its source cells into free space; returns the summary dict"""
    n, bad = riser_reach(rows, floor)
    off = str(overrides().get("riser_reach", "")).lower() in ("off", "false", "0", "no")
    res = dict(entry="riser_reach", label=label, risers=n, past_3cm=len(bad), worst=sorted(bad, key=lambda b: -b[1])[:5], overridden=bool(bad) and off)
    write_record(record, res)
    if bad and not off:
        raise RealismError("sim realism refused: %s: %d of %d riser boxes reach more than %.0f cm past their source cells (worst %s). "
                           "Fix the data (tools/solid_prims.raster_risers) or, with the user's word, SIM_REALISM_OVERRIDE=\"riser_reach=off\""
                           % (label, len(bad), n, 100 * RISER_REACH_MAX, res["worst"][:3]))
    if bad:
        _red("SIM REALISM OVERRIDE riser_reach=off: %d riser boxes past their source cells in %s" % (len(bad), label))
    return res


def _box_cover(xs, ys, C, H, R, grow):
    """cells (xs[:, None], ys[None]) inside the xy projection of any box (centres C, half sizes H, rotations R), grown"""
    import numpy as np
    m = np.zeros((len(xs), len(ys)), bool)
    if len(C) == 0:
        return m
    E = np.einsum("nij,nj->ni", np.abs(R[:, :2, :]), H)
    sel = np.nonzero((C[:, 0] + E[:, 0] + grow >= xs[0]) & (C[:, 0] - E[:, 0] - grow <= xs[-1]) &
                     (C[:, 1] + E[:, 1] + grow >= ys[0]) & (C[:, 1] - E[:, 1] - grow <= ys[-1]))[0]
    for k in sel:
        si = np.abs(xs - C[k, 0]) <= E[k, 0] + grow; sj = np.abs(ys - C[k, 1]) <= E[k, 1] + grow
        if not si.any() or not sj.any():
            continue
        dx = xs[si][:, None] - C[k, 0]; dy = ys[sj][None, :] - C[k, 1]
        ins = np.ones((int(si.sum()), int(sj.sum())), bool)
        for a in range(3):
            ax = R[k, :2, a]; la = float(np.linalg.norm(ax))
            if la < 1e-6:
                continue
            u = ax / la; e = float(np.abs(R[k, :2, :].T @ u) @ H[k])
            ins &= np.abs(dx * u[0] + dy * u[1]) <= e + grow
        m[np.ix_(si, sj)] |= ins
    return m


def check_mjcf_scene(m, record=None, label=None, path=None, objects=None, collect=None):
    """deploy-sim scenes and eval courses (the compiled mujoco model `m`): every step of every COLLIDING height field must lie inside
    a colliding box geom (config solid_obstacles: a step = > face_m and >= 2x its same-signed neighbours; inside = both cells within
    cover_grow_m of a box's xy projection, the box with its full rotation). objects (optional, make_scene.py objects.json): {source
    object: {"family", "label", "geoms": {geom name: quat}}}: every object of the source tiles must have its colliding geoms in the
    model (none dropped) with the rotation it has in the source (a tilt lost = failure). Returns the uncovered faces; RealismError
    on any failure unless SIM_REALISM_OVERRIDE="solid_obstacles=off" (printed in red, recorded)."""
    import mujoco
    import numpy as np
    cfg, sha, p = load(path)
    so = cfg.get("solid_obstacles") or {}
    A = _audit_module()
    face, grow = float(so.get("face_m", 0.04)), float(so.get("cover_grow_m", 0.02))
    d = mujoco.MjData(m); mujoco.mj_kinematics(m, d)
    coll = lambda g: bool(m.geom_contype[g] or m.geom_conaffinity[g])
    bx = [g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX and coll(g)]
    C = np.array([d.geom_xpos[g] for g in bx]).reshape(-1, 3); H = np.array([m.geom_size[g] for g in bx]).reshape(-1, 3)
    R = np.array([d.geom_xmat[g].reshape(3, 3) for g in bx]).reshape(-1, 3, 3)
    total, nh, cells = 0, 0, []
    for g in range(m.ngeom):
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_HFIELD or not coll(g):
            continue
        nh += 1
        h = m.geom_dataid[g]; nr, nc = m.hfield_nrow[h], m.hfield_ncol[h]; sx, sy, sz, _ = m.hfield_size[h]
        Z = m.hfield_data[m.hfield_adr[h]:m.hfield_adr[h] + nr * nc].reshape(nr, nc).T * sz      # [x, y]
        fx, fy = A.step_faces(Z, face)
        if not fx.any() and not fy.any():
            continue
        xs = d.geom_xpos[g][0] + np.linspace(-sx, sx, nc); ys = d.geom_xpos[g][1] + np.linspace(-sy, sy, nr)
        cov = _box_cover(xs, ys, C, H, R, grow)
        fx &= ~(cov[1:] & cov[:-1]); fy &= ~(cov[:, 1:] & cov[:, :-1])
        total += int(fx.sum() + fy.sum())
        if collect is not None:                  # the upper cell of each face: (x, y, top, bottom) in the world
            z0 = d.geom_xpos[g][2]
            for i, j in {(i + int(Z[i + 1, j] > Z[i, j]), j) for i, j in zip(*np.nonzero(fx))} | \
                        {(i, j + int(Z[i, j + 1] > Z[i, j])) for i, j in zip(*np.nonzero(fy))}:
                zt = float(Z[i, j]); zb = float(min(Z[max(i - 1, 0):i + 2, max(j - 1, 0):j + 2].min(), zt - 0.04)) - 0.05
                collect.append((float(xs[i]), float(ys[j]), z0 + zt, z0 + zb))
    dropped, untilted, n_obj = {}, {}, 0
    for key, o in (objects or {}).items():
        n_obj += 1
        fam = o.get("family", "?")
        have = 0
        for gname, q in (o.get("geoms") or {}).items():
            gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, gname)
            if gid < 0 or not coll(gid):
                continue
            have += 1
            if q is not None:
                Rq = np.zeros(9); mujoco.mju_quat2Mat(Rq, np.asarray(q, float))
                if float(np.abs(Rq.reshape(3, 3) - d.geom_xmat[gid].reshape(3, 3)).max()) > 1e-3:
                    untilted[fam] = untilted.get(fam, 0) + 1
        if have == 0:
            dropped[fam] = dropped.get(fam, 0) + 1
    if collect is None:
        check_contact_model(m, record=record, label=label, path=path)
    ov = solid_override()
    bad = bool(total or dropped or untilted)
    rec = dict(entry="scene_solid", scene=label, config=p, sha256=sha, heightfields=nh, uncovered_faces=total, objects=n_obj,
               objects_dropped=dropped, objects_rotation_lost=untilted, overridden=bool(ov and bad))
    write_record(record, rec)
    if bad and ov:
        _red(f"SIM REALISM OVERRIDE: {label}: {total} height-field steps outside solid boxes, objects dropped {dropped}, rotation lost "
             f"{untilted} (SIM_REALISM_OVERRIDE solid_obstacles=off)")
    elif bad:
        raise RealismError(f"sim realism refused: {label}: {total} height-field steps outside solid boxes, source objects without "
                           f"collision geometry {dropped or 0}, rotation lost {untilted or 0} (config/sim_realism.yaml solid_obstacles; "
                           f"build every obstacle as solid boxes: eval/solid_course.py). Override: {SOLID_OVERRIDE_HINT}")
    return total


def check_scene_file(xml, record=None):
    """a scene.xml on disk, with objects.json beside it when make_scene.py wrote one (no objects.json beside a terrain-tile scene
    built after 2026-11-30 = refused: its object count cannot be checked)"""
    import mujoco
    import pathlib
    xml = pathlib.Path(xml)
    oj = xml.parent / "objects.json"
    meta = xml.parent / "scene.json"
    objs = json.load(open(oj)) if oj.exists() else None
    if objs is None and meta.exists() and any(str(t.get("course", "")).startswith("tp:") for t in (json.load(open(meta)).get("tiles") or [])):
        if not solid_override():
            raise RealismError(f"sim realism refused: {xml} is built from terrain tiles but has no objects.json (source objects vs "
                               f"collision geoms cannot be checked): rebuild it with make_scene.py. Override: {SOLID_OVERRIDE_HINT}")
        _red(f"SIM REALISM OVERRIDE: {xml} has no objects.json")
    return check_mjcf_scene(mujoco.MjModel.from_xml_path(str(xml)), record=record, label=str(xml), objects=objs)


# ---- contact: obstacle contact = floor contact, terrain foot box (config "contact"; user 2026-11-30 late) ----
# The terrain foot box of ACP training (models/acp/code/gear_sonic/supermimic/assets.py TERRAIN_FOOT_POS / _HALF, TERRAIN_BIT):
# the foot shell footprint (ankle_roll_link frame x -0.072..0.148, y +-0.065), underside 1.5 cm above the sole spheres' lowest
# point (z -0.073), top at the shell top (z 0.032). config/test_sim_realism.py checks these equal the training values.
TERRAIN_BIT = 2
TERRAIN_FOOT_POS = (0.038, 0.0, (-0.058 + 0.032) / 2)
TERRAIN_FOOT_HALF = (0.110, 0.065, (0.032 + 0.058) / 2)
FOOT_TERRAIN_GEOMS = ("left_foot_terrain", "right_foot_terrain")
# Foot ring (user 2026-11-30 late, "Add them"; replaces the terrain foot box where config contact.foot_ring is true): 10 spheres of
# radius FOOT_RING_R per foot along the foot outline (x -0.072..0.148, y +-0.065: the spheres' outer extent is the outline), their
# bottoms 1.5 cm above the sole spheres' lowest point (z -0.073) like the foot box, contype TERRAIN_BIT / conaffinity 0 (obstacles
# and props only, never the floor or the robot). Labelled toe (3), heel (3), side (4) in the geom name: {side}_ring_{label}_{i}.
# Evidence (scratch ring_test.py, MuJoCo C): a toe corner driven at 0.5 m/s into a post face passes 3.4 cm with sole spheres only,
# 0.1 cm with the box, 0.1 cm with the ring; on a nosing edge the box keeps 7.7 cm of forward travel in 0.4 s, the ring 9.7 cm (= no
# collider: no snag); standing on flat ground only sole spheres touch with the ring.
FOOT_RING_R = 0.015
_RZ = -0.073 + 0.015 + FOOT_RING_R
FOOT_RING = ([("toe", 0.148 - FOOT_RING_R, y, _RZ) for y in (-0.05, 0.0, 0.05)] +
             [("heel", -0.072 + FOOT_RING_R, y, _RZ) for y in (-0.05, 0.0, 0.05)] +
             [("side", x, sy * (0.065 - FOOT_RING_R), _RZ) for x in (0.0063, 0.0697) for sy in (1.0, -1.0)])


def training_ring(path=None):
    """fix31r: (radius, ring) the ACP training model must have: FOOT_RING_R / FOOT_RING, or with ACP_RING_PAD=1 the config's
    foot_ring_pad (training only; eval / harvest / deploy sims keep the true ring)."""
    if os.environ.get("ACP_RING_PAD", "0") != "1":
        return FOOT_RING_R, FOOT_RING
    cfg, _, p = load(path)
    c = cfg.get("foot_ring_pad") or {}
    r, b, zs = float(c["training_ring_r_m"]), float(c["training_beyond_outline_m"]), float(c["training_ring_z_above_sole_m"])
    o, z = b - r, -0.073 + zs
    return r, ([("toe", 0.148 + o, y, z) for y in (-0.05, 0.0, 0.05)] +
               [("heel", -0.072 - o, y, z) for y in (-0.05, 0.0, 0.05)] +
               [("side", x, sy * (0.065 + o), z) for x in (0.0063, 0.0697) for sy in (1.0, -1.0)])


def ring_geom_names(side):
    return [f"{side}_ring_{lab}_{i}" for i, (lab, _, _, _) in enumerate(FOOT_RING)]


def contact_settings(path=None):
    """(solref list, priority int, solimp list or None, foot_terrain bool) from the config's contact section"""
    cfg, _, p = load(path)
    c = cfg.get("contact")
    if not isinstance(c, dict) or c.get("solref") is None:
        raise RealismError(f"{p}: no contact section (solref / priority / solimp / foot_terrain)")
    return [float(x) for x in c["solref"]], int(c.get("priority", 0)), (None if c.get("solimp") is None else [float(x) for x in c["solimp"]]), \
        bool(c.get("foot_terrain", False))


def foot_ring_on(path=None):
    cfg, _, _ = load(path)
    return bool((cfg.get("contact") or {}).get("foot_ring", False))


def set_geom_contact(g, path=None):
    """one MjsGeom (spec) to the config's floor contact"""
    solref, prio, solimp, _ = contact_settings(path)
    g.solref = list(solref)
    g.priority = prio
    if solimp is not None:
        g.solimp = list(solimp)
    return g


def _robot_roots_spec(spec):
    import mujoco
    return [b for b in spec.worldbody.bodies if not b.name.startswith("loose_") and
            any(int(j.type) == int(mujoco.mjtJoint.mjJNT_FREE) for j in b.joints)]


def _subtree(b):
    yield b
    for c in b.bodies:
        yield from _subtree(c)


def apply_contact_spec(spec, path=None, terrain_bit=True):
    """every colliding non-robot geom of a spec (floor, boxes, meshes, loose objects ...) gets the config's floor contact; solid
    non-floor geoms (anything but planes and height fields) also get conaffinity bit TERRAIN_BIT so the terrain foot box meets
    them (the floor does not: training's ACP_HF_FIX height field has conaffinity 1). Call after every geom is added, before
    compile. Returns the number of geoms set."""
    import mujoco
    robot = {b.name for r in _robot_roots_spec(spec) for b in _subtree(r)}      # names: spec wrappers are new objects per access
    n = 0
    for b in _subtree(spec.worldbody):
        if b.name and b.name in robot:
            continue
        for g in b.geoms:
            if not (g.contype or g.conaffinity):
                continue
            set_geom_contact(g, path)
            if terrain_bit and int(g.type) not in (int(mujoco.mjtGeom.mjGEOM_PLANE), int(mujoco.mjtGeom.mjGEOM_HFIELD)):
                g.conaffinity = int(g.conaffinity) | TERRAIN_BIT
            n += 1
    return n


def add_terrain_feet(spec):
    """the training terrain foot box on both ankle_roll_links (contype TERRAIN_BIT, conaffinity 0, massless, group 3)"""
    import mujoco
    bodies = {b.name: b for b in _subtree(spec.worldbody)}
    for side in ("left", "right"):
        if f"{side}_foot_terrain" in {g.name for g in bodies[f"{side}_ankle_roll_link"].geoms}:
            continue
        g = bodies[f"{side}_ankle_roll_link"].add_geom(name=f"{side}_foot_terrain", type=mujoco.mjtGeom.mjGEOM_BOX)
        g.size, g.pos = list(TERRAIN_FOOT_HALF), list(TERRAIN_FOOT_POS)
        g.contype, g.conaffinity, g.group = TERRAIN_BIT, 0, 3
        g.mass, g.density = 0.0, 0.0
    return spec


def add_foot_ring(spec):
    """the foot ring (FOOT_RING) on both ankle_roll_links: massless spheres, contype TERRAIN_BIT, conaffinity 0, group 3"""
    import mujoco
    bodies = {b.name: b for b in _subtree(spec.worldbody)}
    for side in ("left", "right"):
        body = bodies[f"{side}_ankle_roll_link"]
        have = {g.name for g in body.geoms}
        for nm, (lab, x, y, z) in zip(ring_geom_names(side), FOOT_RING):
            if nm in have:
                continue
            g = body.add_geom(name=nm, type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[FOOT_RING_R, 0, 0], pos=[x, y, z])
            g.contype, g.conaffinity, g.group = TERRAIN_BIT, 0, 3
            g.mass, g.density = 0.0, 0.0
    return spec


def add_foot_colliders(spec, path=None):
    """what the config's contact section asks for: the foot ring and / or the terrain foot box"""
    _, _, _, box = contact_settings(path)
    if foot_ring_on(path):
        add_foot_ring(spec)
    if box:
        add_terrain_feet(spec)
    return spec


def _robot_bodies_model(m):
    import mujoco
    out = set()
    for b in range(1, m.nbody):
        r = int(m.body_rootid[b])
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, r) or ""
        ja = m.body_jntadr[r]
        if not name.startswith("loose_") and ja >= 0 and int(m.jnt_type[ja]) == int(mujoco.mjtJoint.mjJNT_FREE):
            out.add(b)
    return out


def check_contact_model(m, record=None, label=None, path=None):
    """a compiled model: every colliding non-robot geom has the config's solref / priority (/ solimp), every solid non-floor one
    has conaffinity bit TERRAIN_BIT, and (foot_terrain) both terrain foot boxes exist with the training size, place and bits.
    RealismError on any failure unless SIM_REALISM_OVERRIDE="contact=off". Returns the number of geoms checked."""
    import mujoco
    import numpy as np
    solref, prio, solimp, foot = contact_settings(path)
    ring = foot_ring_on(path)
    robot = _robot_bodies_model(m)
    bad, n = [], 0
    for g in range(m.ngeom):
        if int(m.geom_bodyid[g]) in robot or not (m.geom_contype[g] or m.geom_conaffinity[g]):
            continue
        n += 1
        nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom{g}"
        why = []
        if float(np.abs(m.geom_solref[g] - np.asarray(solref)).max()) > 1e-9:
            why.append(f"solref {list(np.round(m.geom_solref[g], 4))}")
        if int(m.geom_priority[g]) != prio:
            why.append(f"priority {int(m.geom_priority[g])}")
        if solimp is not None and float(np.abs(m.geom_solimp[g][:len(solimp)] - np.asarray(solimp)).max()) > 1e-9:
            why.append(f"solimp {list(np.round(m.geom_solimp[g], 4))}")
        if (foot or ring) and int(m.geom_type[g]) not in (int(mujoco.mjtGeom.mjGEOM_PLANE), int(mujoco.mjtGeom.mjGEOM_HFIELD)) and not (m.geom_conaffinity[g] & TERRAIN_BIT):
            why.append("no conaffinity bit 2 (the terrain foot box passes through it)")
        if why:
            bad.append(f"{nm}: " + ", ".join(why))
    if not robot:                       # a terrain-only model (tests, scene pieces): no feet to check
        foot = ring = False
    _rr, _ring = training_ring(path)                   # fix31r: padded ring in training with ACP_RING_PAD=1
    for side in (("left", "right") if robot else ()):
        for nm, (lab, x, y, z) in zip(ring_geom_names(side), _ring):
            gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, nm)
            if ring and gid < 0:
                bad.append(f"{nm}: missing (config contact.foot_ring: true; add it with sim_realism.add_foot_ring / ACP_FOOT_RING=1)")
            elif ring and (abs(float(m.geom_size[gid][0]) - _rr) > 1e-6 or float(np.abs(m.geom_pos[gid] - np.array([x, y, z])).max()) > 1e-6
                           or int(m.geom_contype[gid]) != TERRAIN_BIT or int(m.geom_conaffinity[gid]) != 0):
                bad.append(f"{nm}: size / place / bits differ from the config's foot ring")
            elif not ring and gid >= 0:
                bad.append(f"{nm}: present but config contact.foot_ring is false")
    if not foot and robot:
        for fname in FOOT_TERRAIN_GEOMS:
            if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, fname) >= 0:
                bad.append(f"{fname}: present but config contact.foot_terrain is false")
    if foot:
        for fname in FOOT_TERRAIN_GEOMS:
            gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, fname)
            if gid < 0:
                bad.append(f"{fname}: missing (training has a terrain foot box per foot; add it with sim_realism.add_terrain_feet)")
                continue
            if (float(np.abs(m.geom_size[gid] - np.asarray(TERRAIN_FOOT_HALF)).max()) > 1e-6 or
                    float(np.abs(m.geom_pos[gid] - np.asarray(TERRAIN_FOOT_POS)).max()) > 1e-6 or
                    int(m.geom_contype[gid]) != TERRAIN_BIT or int(m.geom_conaffinity[gid]) != 0):
                bad.append(f"{fname}: size / place / bits differ from training")
    cfg, sha, p = load(path)
    ov = "contact" in os.environ.get("SIM_REALISM_OVERRIDE", "") and "contact=off" in os.environ.get("SIM_REALISM_OVERRIDE", "")
    write_record(record, dict(entry="contact", model=label, config=p, sha256=sha, geoms=n, failures=len(bad), overridden=bool(ov and bad)))
    if bad and ov:
        _red(f"SIM REALISM OVERRIDE (contact=off): {label}: {len(bad)} geoms differ, e.g. {bad[:3]}")
    elif bad:
        raise RealismError(f"sim realism refused: {label}: {len(bad)} contact mismatches with config/sim_realism.yaml contact "
                           f"(obstacle contact = floor contact, terrain foot box), e.g.:\n  " + "\n  ".join(bad[:8]) +
                           "\n  Override: SIM_REALISM_OVERRIDE=\"contact=off\"")
    return n


def _main(argv):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "gate", "scene", "sha"])
    ap.add_argument("rest", nargs="*")
    ap.add_argument("--cfg"); ap.add_argument("--families"); ap.add_argument("--record")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "sha":
            print(load()[1]); return 0
        if a.cmd == "check":
            entry, kv = a.rest[0], a.rest[1:]
            act = {}
            for x in kv:
                k, _, v = x.partition("="); act[k] = _scalar(v)
            r = require(entry, act, record=a.record); print("sim realism ok", entry, r["sha256"][:12]); return 0
        if a.cmd == "gate":
            fams = a.families.split(",") if a.families else None
            r = heightfield_gate(a.cfg, fams, record=a.record); print("solid gate ok", json.dumps(r)); return 0
        if a.cmd == "scene":
            n = check_scene_file(a.rest[0], record=a.record); print("scene gate ok", n); return 0
    except RealismError as e:
        _red(str(e)); return 3
    return 2


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
