"""No-touch objects (2026-12-07, docs/EVAL.md last section; user: "We cannot let [the robot] hit that board in any way"). The organisers
lose the run if the robot breaks the kitchen end panel at B1 of the NIST apparatus (eval course ours_v4, box `group_38`), so any
contact with it by any body part is a failure. The box is named here, its geometry stays in the course data (never in tracked files).

  NOTOUCH[course]           names of the wall boxes of that course that must never be touched
  geoms(x, app)             their MuJoCo geom ids in a built model (eval/x2.py names wall geoms wall_<index into app.boxes>)
  touching(m, d, ids, rb)   robot body groups in contact with them now (any contact with dist <= 0, no force threshold)
  clearance(m, d, ids, rg)  minimum distance (m) from each robot body group to them now (mj_geomDistance, capped at CAP)
The harness records `notouch` per trial (first touch time, parts) and `headline_success_notouch`; tools/notouch_rescore.py rescoring
saved trials adds the same from their contact events and a qpos replay.
"""
from __future__ import annotations

import numpy as np

NOTOUCH = {"ours_v4": ["group_38"]}
CAP = 0.30


def names(app) -> list:
    return NOTOUCH.get(getattr(app, "name", ""), [])


def geoms(x, app) -> list:
    want = set(names(app))
    if not want:
        return []
    m = x.model
    out = []
    for g in range(m.ngeom):
        n = m.geom(g).name
        if n.startswith("wall_"):
            try:
                i = int(n.split("_")[1])
            except ValueError:
                continue
            if 0 <= i < len(app.boxes or []) and (app.boxes[i].get("name") or "").split("/")[-1] in want:
                out.append(g)
    return out


WALK_NEAR, WALK_STAND = 0.30, 0.30


def box_of(x, app, g):
    """the course box (centre, half, quat) behind a wall_<i> or solid_<i> geom, or None"""
    n = x.model.geom(g).name
    try:
        kind, i = n.split("_")[0], int(n.split("_")[1])
    except (ValueError, IndexError):
        return None
    L = app.boxes if kind == "wall" else getattr(app, "solid_boxes", None) if kind == "solid" else None
    return L[i] if L is not None and 0 <= i < len(L) else None


def box_aabb(b):
    import seen_map
    cr = seen_map._corners(np.asarray(b["center"], float), np.maximum(np.asarray(b["half"], float), 1e-4), seen_map.quat_R(b["quat"]))
    return cr.min(0), cr.max(0)


CLASSES = ("wall", "walk", "under", "low", "overhead")


def _shift(a, di, dj, fill):
    out = np.full_like(a, fill)
    nx, ny = a.shape
    out[max(di, 0):nx + min(di, 0), max(dj, 0):ny + min(dj, 0)] = a[max(-di, 0):nx + min(-di, 0), max(-dj, 0):ny + min(-dj, 0)]
    return out


def reachable(v, res, seeds, step=0.32, flat=0.04, foot=0.12, jump=0.12):
    """(nx, ny) bool: standable cells (a flat foot-sized patch) of the height map v reachable from the seed cells by moves of up to `jump`
    m rising or falling at most `step` m; the same rule as training's acp/route_seen.reachable (4 cm cells: 3 x 3, 3 cells)"""
    v = np.asarray(v, np.float32)
    h = max(1, int(round(foot / res / 2)))
    mx, mn = v.copy(), v.copy()
    for di in range(-h, h + 1):
        for dj in range(-h, h + 1):
            mx = np.maximum(mx, _shift(v, di, dj, -1e9)); mn = np.minimum(mn, _shift(v, di, dj, 1e9))
    st = (mx - mn) <= flat
    r = np.zeros(v.shape, bool)
    for i, j in seeds:
        if 0 <= i < v.shape[0] and 0 <= j < v.shape[1]:
            r[max(i - 2, 0):i + 3, max(j - 2, 0):j + 3] |= st[max(i - 2, 0):i + 3, max(j - 2, 0):j + 3]
    J = max(1, int(round(jump / res)))
    offs = [(di, dj) for di in range(-J, J + 1) for dj in range(-J, J + 1) if 0 < abs(di) + abs(dj) <= J]
    while True:
        n = r.copy()
        for di, dj in offs:
            n |= _shift(r, di, dj, False) & (np.abs(v - _shift(v, di, dj, -1e9)) <= step)
        n &= st
        if (n == r).all():
            return r
        r = n


def classify(app, walk_tol=0.02, protrude=0.05, top_min=0.45, bot_max=1.3):
    """Every wall box and solid box of a prebuilt course -> one class (user 2026-12-07: "we got to make sure they are separated from
    obstacles and stairs"; ours_v4's r3_walls.json mixes stair treads, the landing and its frame with the walls):
      walk      its top is the course's walkable surface over at least half its footprint (the CAD design raster app.design_grid
                within walk_tol) and that surface is reached from the route (reachable(): foot-sized flat cells, steps <= 0.32 m):
                treads, risers, landing, 4x4s, wedges, blocks, slabs (a diagonal fence brace touching the floor at one end, or a
                button pedestal in the design raster but out of reach, are not)
      under     nowhere above the walkable surface (stringers, cleats, frame under treads / the landing)
      wall      above the walkable surface by more than `protrude` everywhere it stands, top > top_min and bottom < bot_max over the floor:
                walls, fences, rails, frame boards, cabinets, the door; the zero-contact rule applies to these only
      low       above the walkable surface but top <= top_min over the floor (scored by the obstacle rules)
      overhead  bottom >= bot_max over the floor (door headers)
    Returns [dict(kind, i, name, cls, top, bot, protrude)] (heights over the floor = the design raster's lowest cell under the box)."""
    import math
    import seen_map
    D = getattr(app, "design_grid", None)
    D = np.asarray(D if D is not None else app.grid, float)
    x0, y0, res = app.x0, app.y0, app.res
    nx, ny = D.shape
    out = []
    route = seen_map.route_floor(app) if getattr(app, "waypoints", None) is not None else None
    seeds = [] if route is None else [(int(round((px - x0) / res)), int(round((py - y0) / res))) for px, py in route[:, :2]]
    R0 = reachable(D, res, seeds)
    RCH = np.zeros_like(R0)                                                # reachable, dilated by 2 cells (an edge cell of a tread)
    for di in range(-2, 3):
        for dj in range(-2, 3):
            RCH |= _shift(R0, di, dj, False)
    RV = np.where(R0, D, -9.0)
    for kind, L in (("wall", app.boxes or []), ("solid", getattr(app, "solid_boxes", None) or [])):
        for i, b in enumerate(L):
            c, h, R = np.asarray(b["center"], float), np.maximum(np.asarray(b["half"], float), 1e-4), seen_map.quat_R(b["quat"])
            cr = seen_map._corners(c, h, R)
            i0 = max(int(math.floor((cr[:, 0].min() - x0) / res)) - 1, 0); i1 = min(int(math.ceil((cr[:, 0].max() - x0) / res)) + 1, nx - 1)
            j0 = max(int(math.floor((cr[:, 1].min() - y0) / res)) - 1, 0); j1 = min(int(math.ceil((cr[:, 1].max() - y0) / res)) + 1, ny - 1)
            name = (b.get("name") or b.get("part") or b.get("type") or "").split("/")[-1]
            if i1 < i0 or j1 < j0:
                out.append(dict(kind=kind, i=i, name=name, cls="overhead", top=0.0, bot=0.0, protrude=0.0)); continue
            I, J = np.meshgrid(np.arange(i0, i1 + 1), np.arange(j0, j1 + 1), indexing="ij")
            X, Y = x0 + I * res, y0 + J * res
            t = seen_map.box_top_at(c, h, R, X, Y)
            if not np.isfinite(t).any():                                   # thinner than a cell: the cells it overlaps
                t = seen_map.box_top_grown(c, h, R, X, Y, 0.5 * res)
            m = np.isfinite(t)
            d = D[I[m], J[m]]; tt = t[m]
            fl = float(d.min())
            top, bot = float(cr[:, 2].max()) - fl, float(cr[:, 2].min()) - fl
            pr = tt - d
            lv = np.abs(pr) < walk_tol
            if bot >= bot_max:
                k = "overhead"
            elif lv.mean() >= 0.5 and (RCH[I[m], J[m]][lv].any() or (np.abs(RV[I[m], J[m]] - tt) < walk_tol).any()):
                k = "walk"                                                   # its top is walkable surface the route reaches
            elif (pr <= walk_tol).all():
                k = "under"
            elif top > top_min:
                k = "wall"
            else:
                k = "low"
            out.append(dict(kind=kind, i=i, name=name, cls=k, top=round(top, 3), bot=round(bot, 3), protrude=round(float(pr.max()), 3)))
    return out


def rule_walls(x, app) -> set:
    """geom ids under the zero-contact rule: the boxes classify() calls walls (docs/EVAL.md 2026-12-07), not the floor obstacles the
    harness scores as terrain (x.wall_cls), in contact in the model"""
    m = x.model
    cls = {(r["kind"], r["i"]): r["cls"] for r in classify(app)}
    out = set()
    for g in range(m.ngeom):
        n = m.geom(g).name
        if not (n.startswith("wall_") or n.startswith("solid_")) or g in x.wall_cls or not (m.geom_contype[g] or m.geom_conaffinity[g]):
            continue
        try:
            k = (n.split("_")[0], int(n.split("_")[1]))
        except (ValueError, IndexError):
            continue
        if cls.get(k) == "wall":
            out.add(g)
    return out


def touching(m, d, ids, body_group) -> set:
    """robot body groups touching any geom of ids now"""
    if not ids:
        return set()
    S = set(ids)
    hit = set()
    for k in range(d.ncon):
        c = d.contact[k]
        if c.dist > 0:
            continue
        if c.geom1 in S:
            b = m.geom_bodyid[c.geom2]
        elif c.geom2 in S:
            b = m.geom_bodyid[c.geom1]
        else:
            continue
        hit.add(body_group.get(b, m.body(b).name) if isinstance(body_group, dict) else body_group[b])
    return hit


def clearance(m, d, ids, robot_geoms, part_of, cap=CAP) -> dict:
    """{part: min signed distance (m)} from the robot geoms to the geoms ids, by MuJoCo's collision pipeline with a margin of cap on both
    (needs mj_kinematics done; changes and restores geom_margin). Not mj_geomDistance: in MuJoCo 3.6 it returned 0.0 for mesh-box pairs
    the physics had apart (2026-12-07: 270 of 298 replayed "touches" were not contacts). Parts farther than cap are absent."""
    import mujoco
    S, Rg = set(int(g) for g in ids), set(int(g) for g in robot_geoms)
    keep = m.geom_margin.copy()
    m.geom_margin[list(Rg)] = cap; m.geom_margin[list(S)] = cap
    try:
        mujoco.mj_collision(m, d)
        out = {}
        for k in range(d.ncon):
            c = d.contact[k]
            g1, g2 = int(c.geom1), int(c.geom2)
            r_ = g2 if g1 in S and g2 in Rg else g1 if g2 in S and g1 in Rg else None
            if r_ is None:
                continue
            p = part_of[r_]
            if float(c.dist) < out.get(p, cap):
                out[p] = float(c.dist)
        return out
    finally:
        m.geom_margin[:] = keep
