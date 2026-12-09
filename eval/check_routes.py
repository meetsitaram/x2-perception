"""Check each eval route against the apparatus it runs through, and draw it.

For every 2 cm of the route (spawn -> waypoints, straight segments):
  * step: along the centre line and FOOT_OFF to either side, the walk raster must not jump more than MAX_STEP between
    samples (a wall or deck edge the robot cannot step);
  * corridor: no wall box that overlaps the body's height band (ground + BODY_LO .. ground + BODY_HI) may be closer to the
    centre line than HALF_W (robot half width). Reported: the tightest clearance of every segment and at each waypoint.
  * arrival: the ground heights inside each waypoint's arrival disc, so a disc that spans an obstacle is seen.

    python eval/check_routes.py [ours nist] [--png DIR]       (CPU, seconds)
    APP_ROUTE=route_v2.json python eval/check_routes.py ours --vary 50
                              route v2 and 50 of its per-trial draws (seeds 2000..2049, eval/route_v2.py vary): one line per draw
"""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from apparatus import Apparatus

MAX_STEP = 0.25      # m (apparatus riser 0.186)
HALF_W = 0.25        # m: X2 half width, arms at its sides (model: 0.48 m across the elbows at the default pose)
FOOT_OFF = 0.10      # m: foot lanes either side of the centre line
BODY_LO, BODY_HI = 0.30, 1.30   # m above the ground under the robot: the band walls are checked in
DS = 0.02
RADIUS = 0.20        # m: arrival radius of the eval (docs/EVAL.md)
BEAM_HALF = 0.045    # m: half width of a 4x4
END_CLEAR = 0.25     # m: a route leg must cross a beam at least this far from the beam's ends (the robot's half width)
DOOR_MIN = 2 * HALF_W + 2 * 0.05     # m: least clear width of the doorway: the robot's width plus 5 cm either side


def seg_cross(p, q, a, b):
    """Where segment p-q crosses segment a-b: distance along a-b from a (m), or None."""
    p, q, a, b = (np.asarray(v, float) for v in (p, q, a, b))
    r, s = q - p, b - a
    den = r[0] * s[1] - r[1] * s[0]
    if abs(den) < 1e-12:
        return None
    t = ((a[0] - p[0]) * s[1] - (a[1] - p[1]) * s[0]) / den
    u = ((a[0] - p[0]) * r[1] - (a[1] - p[1]) * r[0]) / den
    return float(u * np.linalg.norm(s)) if 0 <= t <= 1 and 0 <= u <= 1 else None


def seg_dist(p, a, b):
    p, a, b = (np.asarray(v, float) for v in (p, a, b))
    t = np.clip((p - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
    return float(np.linalg.norm(a + t * (b - a) - p))


def check_beams(app):
    """Per beam: the route legs that cross it (leg index, distance from the nearer end, crossing angle) and the
    waypoint whose arrival disc comes closest to it. Problems as text."""
    P, out, bad = app.path(), [], []
    for bm in app.route.get("beams", []):
        a, b = np.array(bm["a"]), np.array(bm["b"])
        L = float(np.linalg.norm(b - a))
        cross = []
        for s, (p, q) in enumerate(zip(P[:-1], P[1:])):
            u = seg_cross(p, q, a, b)
            if u is not None:
                d = (q - p) / np.linalg.norm(q - p)
                ang = float(np.degrees(np.arcsin(min(1.0, abs(d[0] * (b - a)[1] - d[1] * (b - a)[0]) / L))))
                cross.append(dict(leg=s, end_clear=round(min(u, L - u), 3), angle=round(ang)))
        gaps = [seg_dist([w["x"], w["y"]], a, b) - BEAM_HALF for w in app.waypoints]
        k = int(np.argmin(gaps))
        out.append(dict(name=bm["name"], length=round(L, 2), crossings=cross, nearest_wp=k, nearest_gap=round(gaps[k], 3)))
        if not cross:
            bad.append("%s: no route leg crosses it" % bm["name"])
        for c in cross:
            if c["end_clear"] < END_CLEAR:
                bad.append("%s: leg %d crosses %.2f m from its end" % (bm["name"], c["leg"], c["end_clear"]))
        if gaps[k] < RADIUS:
            bad.append("%s: the arrival disc of waypoint %d reaches it (%.2f m from the beam)" % (bm["name"], k, gaps[k]))
    return out, bad


def check_door(app):
    """Clear width of the doorway: the longest run across the door plane (and 10 cm either side of it) with no wall
    box at body height. The open leaf is one of the boxes. Returns (dict, problems)."""
    dr = app.route.get("door")
    if not dr:
        return None, ["no door described in route.json"]
    ys = np.arange(dr["span_y"][0], dr["span_y"][1] + 1e-9, 0.01)
    free = np.ones(len(ys), bool)
    for x in np.arange(dr["plane_x"] - 0.10, dr["plane_x"] + 0.101, 0.02):
        for i, y in enumerate(ys):
            if free[i]:
                g = app.height_patch(x, y, 0.06, np.max)
                free[i] = app.wall_clearance(x, y, g + BODY_LO, g + BODY_HI) > 0.005
    P = app.path()
    through = [float(p[1] + (dr["plane_x"] - p[0]) * (q[1] - p[1]) / (q[0] - p[0])) for p, q in zip(P[:-1], P[1:])
               if (p[0] - dr["plane_x"]) * (q[0] - dr["plane_x"]) < 0]
    runs, i = [], 0                                         # free runs (from_y, to_y); the doorway is the one the route is in
    while i < len(ys):
        if free[i]:
            j = i
            while j + 1 < len(ys) and free[j + 1]:
                j += 1
            runs.append((float(ys[i]), float(ys[j])))
            i = j + 1
        else:
            i += 1
    yr = through[0] if through else None
    mine = [r for r in runs if yr is not None and r[0] <= yr <= r[1]]
    lo, hi = mine[0] if mine else (max(runs, key=lambda r: r[1] - r[0]) if runs else (float("nan"), float("nan")))
    width = hi - lo
    leaf = [seg_dist(c, dr["leaf"][0], dr["leaf"][1]) for c in np.concatenate([np.linspace(p, q, 50) for p, q in zip(P[:-1], P[1:])])]
    out = dict(clear_width=round(width, 2), from_y=round(lo, 2), to_y=round(hi, 2), open_deg=dr["open_deg"],
               route_crosses_at_y=[round(v, 2) for v in through], leaf_to_route=round(float(min(leaf)), 2))
    bad = []
    if not mine:
        bad.append("the route does not pass through a free part of the door plane")
    if not width >= DOOR_MIN:
        bad.append("doorway clear width %.2f m is under %.2f m" % (width, DOOR_MIN))
    if mine and min(yr - lo, hi - yr) < HALF_W:
        bad.append("the route passes the doorway %.2f m from a jamb" % min(yr - lo, hi - yr))
    if min(leaf) < HALF_W + 0.05:
        bad.append("the open leaf is %.2f m from the route" % min(leaf))
    return out, bad


def check_doorways(app):
    """Every doorway the route goes through, found from the physics boxes (a box labelled door_header spans each opening;
    training-map courses have no route.json door): the clear width across the door plane (10 cm either side of it), with
    every physics box at body height counted (walls, jambs, an open door leaf), must be at least DOOR_MIN, and the route
    must pass at least HALF_W from either jamb. Returns (list of dicts, problems). Eval monitor, 2026-11-12."""
    P, out, bad = app.path(), [], []
    for b in app.boxes:
        if "door_header" not in str(b.get("label") or ""):
            continue
        lo, hi = np.array(b["lo"], float), np.array(b["hi"], float)
        ax = 1 if hi[1] - lo[1] > hi[0] - lo[0] else 0         # the opening runs along `ax`; the door plane is across the other axis
        n_ax = 1 - ax
        plane = 0.5 * (lo[n_ax] + hi[n_ax])
        for p, q in zip(P[:-1], P[1:]):
            if (p[n_ax] - plane) * (q[n_ax] - plane) >= 0:
                continue
            at = float(p[ax] + (plane - p[n_ax]) * (q[ax] - p[ax]) / (q[n_ax] - p[n_ax]))
            if not lo[ax] - 0.10 <= at <= hi[ax] + 0.10:
                continue
            s = np.arange(lo[ax] - 0.40, hi[ax] + 0.401, 0.01)
            free = np.ones(len(s), bool)
            for v in np.arange(plane - 0.10, plane + 0.101, 0.02):
                for i, w in enumerate(s):
                    if free[i]:
                        x, y = (w, v) if ax == 0 else (v, w)
                        g = app.height_patch(x, y, 0.06, np.max)
                        free[i] = app.wall_clearance(x, y, g + BODY_LO, g + BODY_HI) > 0.005
            i = int(np.argmin(np.abs(s - at)))
            if not free[i]:
                bad.append("doorway under %s at %.2f: the route crosses the door plane where a box stands" % (b.get("label"), at))
                continue
            j0, j1 = i, i
            while j0 > 0 and free[j0 - 1]:
                j0 -= 1
            while j1 + 1 < len(s) and free[j1 + 1]:
                j1 += 1
            width = float(s[j1] - s[j0])
            jamb = min(at - s[j0], s[j1] - at)
            out.append(dict(header=[round(float(v), 2) for v in (lo[0], lo[1], hi[0], hi[1])], crosses_at=round(at, 2),
                            clear_width=round(width, 2), jamb=round(float(jamb), 2)))
            if width < DOOR_MIN:
                bad.append("doorway at %.2f: clear width %.2f m is under %.2f m" % (at, width, DOOR_MIN))
            if jamb < HALF_W:
                bad.append("doorway at %.2f: the route passes %.2f m from a jamb" % (at, jamb))
    return out, bad


LOW_MIN = 0.05       # m: a box standing on the floor whose top is this far above it is an obstacle (eval monitor 2026-11-12)
ON_FLOOR = 0.10      # m: a box "stands on the floor" when its bottom is within this of the floor under it
LEG_HALF_W = 0.18    # m: below BODY_LO only the legs pass: feet 0.10 m either side of the centre line plus half a sole (0.06) and 2 cm


def floor_boxes(app):
    """Indices of the physics boxes that stand on the floor and are not 4x4s (which routes must step over): blocks, rocks,
    plants, furniture, posts and walls. Overhead pieces (door headers, rails) are left out."""
    out = []
    for k, b in enumerate(app.boxes):
        if b.get("cls") == "4x4":
            continue
        c = b["center"]
        g = float(app.height_patch(c[0], c[1], max(0.04, min(b["half"][0], b["half"][1])), np.min))
        if b["lo"][2] <= g + ON_FLOOR and b["hi"][2] > g + LOW_MIN:
            b["_floor"] = g
            out.append(k)
    return out


def _foot_dist(b, x, y):
    """Horizontal distance from (x, y) to the box (exact footprint for boxes with a vertical axis; a tilted box: its points below BODY_LO)."""
    from apparatus import quat_mat
    R = quat_mat(b["quat"])
    if abs(np.abs(R[2]).max() - 1.0) < 1e-6:
        p = R.T @ (np.array([x, y, 0.0]) - np.array([b["center"][0], b["center"][1], 0.0]))
        d = np.maximum(np.abs(p) - np.array(b["half"]), 0.0)
        d[int(np.argmax(np.abs(R[2])))] = 0.0
        return float(np.linalg.norm(d))
    if "_pts" not in b:                                   # a tilted box (a brace, a leaning board): points every 2 cm inside it
        h = np.array(b["half"])
        n = [max(2, int(2 * hh / 0.02) + 1) for hh in h]
        g = np.meshgrid(*[np.linspace(-hh, hh, nn) for hh, nn in zip(h, n)], indexing="ij")
        Q = np.stack([v.ravel() for v in g], 1) @ R.T + np.array(b["center"])
        f = b.get("_floor", b["lo"][2])
        b["_pts"] = Q[(Q[:, 2] > f + LOW_MIN) & (Q[:, 2] < f + BODY_LO)][:, :2]     # the part below the band `check` tests
    Q = b["_pts"]
    return float(np.hypot(Q[:, 0] - x, Q[:, 1] - y).min()) if len(Q) else np.inf


def check_floor_obstacles(app, half_w=HALF_W, warn=None):
    """Every leg against every box standing on the floor, at any height above LOW_MIN (the band test in `check` starts 0.30 m
    up and the step test sees only the raster, so a 0.27 m block on the line passed both): blocked if the centre line comes
    closer than the legs' half width (LEG_HALF_W) below BODY_LO; closer than `half_w` is appended to `warn`."""
    P, idx, blocked = app.path(), floor_boxes(app), []
    for s, (a, b) in enumerate(zip(P[:-1], P[1:])):
        n = max(2, int(float(np.linalg.norm(b - a)) / DS) + 1)
        c = a + (b - a) * np.linspace(0, 1, n)[:, None]
        for k in idx:
            bx = app.boxes[k]
            if (c[:, 0].min() > bx["hi"][0] + half_w or c[:, 0].max() < bx["lo"][0] - half_w
                    or c[:, 1].min() > bx["hi"][1] + half_w or c[:, 1].max() < bx["lo"][1] - half_w):
                continue
            dmin = min(_foot_dist(bx, x, y) for x, y in c)
            if dmin < half_w and warn is not None:
                warn.append((s, app.waypoints[s]["name"], "%s (top %.2f m) %.2f m from the centre line at (%.2f, %.2f): between the legs' and the body's half width" % (
                    bx.get("label"), float(bx["hi"][2]), dmin, bx["center"][0], bx["center"][1])))
            if dmin < LEG_HALF_W:
                blocked.append((s, app.waypoints[s]["name"], "%s (top %.2f m) %.2f m from the centre line at (%.2f, %.2f)" % (
                    bx.get("label"), float(bx["hi"][2]), dmin, bx["center"][0], bx["center"][1])))
    return blocked


def check(app: Apparatus, half_w=HALF_W):
    P = app.path()
    rows, blocked = [], []
    for s, (a, b) in enumerate(zip(P[:-1], P[1:])):
        L = float(np.linalg.norm(b - a))
        n = max(2, int(L / DS) + 1)
        c = a + (b - a) * np.linspace(0, 1, n)[:, None]
        u = (b - a) / max(L, 1e-9)
        nrm = np.array([-u[1], u[0]])
        worst_step = 0.0
        for off in (0.0, -FOOT_OFF, FOOT_OFF):
            h = app.height(c[:, 0] + nrm[0] * off, c[:, 1] + nrm[1] * off)
            worst_step = max(worst_step, float(np.abs(np.diff(h)).max()))
        clear, where = np.inf, None
        for k in range(n):
            g = app.height_patch(c[k, 0], c[k, 1], 0.10, np.max)
            d = app.wall_clearance(c[k, 0], c[k, 1], g + BODY_LO, g + BODY_HI)
            if d < clear:
                clear, where = d, c[k]
        w = app.waypoints[s]
        rows.append(dict(seg=s, to=w["name"], length=round(L, 2), max_step=round(worst_step, 3), clearance=round(float(clear), 3),
                         at=[round(float(v), 2) for v in where] if where is not None else None))
        if worst_step > MAX_STEP:
            blocked.append((s, w["name"], "step of %.2f m" % worst_step))
        if clear < half_w:
            blocked.append((s, w["name"], "wall %.2f m from the centre line at (%.2f, %.2f)" % (clear, where[0], where[1])))
    app.route_warnings = []
    blocked += check_floor_obstacles(app, half_w, app.route_warnings)
    app.doorways, bad_dw = check_doorways(app)
    blocked += [(-1, "doorway", m) for m in bad_dw]
    return rows, blocked


def arrival(app: Apparatus, radius=RADIUS):
    out = []
    k = int(round(radius / app.res))
    ii, jj = np.mgrid[-k:k + 1, -k:k + 1]
    m = (ii ** 2 + jj ** 2) <= k * k
    for i, w in enumerate(app.waypoints):
        ci, cj = app.cell(w["x"], w["y"])
        z = app.grid[np.clip(ci + ii[m], 0, app.nx - 1), np.clip(cj + jj[m], 0, app.ny - 1)]
        g = app.height_patch(w["x"], w["y"], 0.10, np.max)
        out.append(dict(i=i, name=w["name"], ground=round(app.height_patch(w["x"], w["y"]), 3), disc_min=round(float(z.min()), 3),
                        disc_max=round(float(z.max()), 3), wall=round(app.wall_clearance(w["x"], w["y"], g + BODY_LO, g + BODY_HI), 3)))
    return out


def draw(app: Apparatus, path, rows, radius=RADIUS, door=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.patches as mp
    import matplotlib.pyplot as plt
    full = np.load(app.dir / app.route["raster_full"])["grid"]
    ext = [app.x0, app.x0 + app.nx * app.res, app.y0, app.y0 + app.ny * app.res]
    fig, ax = plt.subplots(2, 1, figsize=(24, 19))
    for a, g, t in ((ax[0], app.grid, "walk raster (physics floor) + wall boxes (magenta)"), (ax[1], full, "full raster (tall cells kept)")):
        im = a.imshow(np.clip(g, app.floor - 0.2, app.floor + 1.3).T, origin="lower", extent=ext, cmap="terrain")
        plt.colorbar(im, ax=a, shrink=0.6, label="height (m)")
        P = app.path()
        a.plot(P[:, 0], P[:, 1], "r-", lw=1.4)
        a.plot(P[0, 0], P[0, 1], "r*", ms=14)
        for i, w in enumerate(app.waypoints):
            a.add_patch(mp.Circle((w["x"], w["y"]), radius, fill=False, ec="r", lw=0.8))
            a.text(w["x"], w["y"], str(i), color="k", fontsize=9, bbox=dict(fc="w", pad=0.4, alpha=0.75))
        a.set_title("%s: %s  (orange: 4x4 centre lines; green: open door leaf and hinge; cyan: clear doorway)" % (app.name, t))
        a.set_aspect("equal")
    for a in ax:
        for bm in app.route.get("beams", []):
            a.plot([bm["a"][0], bm["b"][0]], [bm["a"][1], bm["b"][1]], color="orange", lw=2.5, solid_capstyle="butt")
        dr = app.route.get("door")
        if dr:
            a.plot([dr["leaf"][0][0], dr["leaf"][1][0]], [dr["leaf"][0][1], dr["leaf"][1][1]], color="lime", lw=3)
            a.plot(dr["hinge"][0], dr["hinge"][1], "o", color="lime", ms=6)
            if door:
                a.plot([dr["plane_x"]] * 2, [door["from_y"], door["to_y"]], color="cyan", lw=3)
                a.text(dr["plane_x"], app.y0 + app.ny * app.res - 0.9, "doorway %.2f m clear, leaf open %.0f deg" % (door["clear_width"], dr["open_deg"]),
                       color="w", fontsize=10, ha="center")
    for b in app.boxes:
        ax[0].add_patch(mp.Rectangle((b["lo"][0], b["lo"][1]), b["hi"][0] - b["lo"][0], b["hi"][1] - b["lo"][1], fill=False, ec="m", lw=0.4))
    for r in rows:
        if r["at"] and r["clearance"] < 0.35:
            ax[0].plot(r["at"][0], r["at"][1], "kx", ms=9)
    plt.tight_layout()
    plt.savefig(path, dpi=70)
    plt.close()


def check_varied(n, seed0=2000, name="ours"):
    """The route's per-trial draws (route_v2.vary): the same checks per draw. Returns the number that pass."""
    import route_v2 as RV
    app = Apparatus(name)
    base = list(app.waypoints)
    C = RV.clearance(app)[0]
    ok = 0
    for i in range(n):
        app.waypoints = RV.vary(app, base, seed0 + i, C)
        rows, blocked = check(app)
        _, bad_b = check_beams(app)
        _, bad_d = check_door(app)
        moved = [w for w, b in zip(app.waypoints, base) if (w["x"], w["y"]) != (b["x"], b["y"])]
        cl = min(float(RV.clear_at(app, C, w["x"], w["y"])) for w in moved) if moved else float("nan")
        probs = ["seg %d -> %s: %s" % b for b in blocked] + bad_b + bad_d
        ok += not probs
        print("  draw seed %d: %d waypoints moved, max shift %.3f m, least clearance of a moved waypoint %.2f m, tightest leg %.3f m, max step %.3f m: %s" % (
            seed0 + i, len(moved), max([math.hypot(w["x"] - b["x"], w["y"] - b["y"]) for w, b in zip(app.waypoints, base)] or [0]), cl,
            min(r["clearance"] for r in rows), max(r["max_step"] for r in rows), "PASS" if not probs else "FAILED " + "; ".join(probs)))
    app.waypoints = base
    print("  varied draws: %d of %d PASS" % (ok, n))
    return ok


if __name__ == "__main__":
    import math
    if "--vary" in sys.argv:
        check_varied(int(sys.argv[sys.argv.index("--vary") + 1]), name=next((a for a in sys.argv[1:] if a in ("ours", "ours_v2", "ours_v3", "ours_s", "nist", "ours_v4")), "ours"))
        sys.exit(0)
    names = [a for a in sys.argv[1:] if not a.startswith("--") and a in ("ours", "ours_v2", "ours_v3", "ours_s", "nist", "ours_v4")] or ["ours", "ours_v4"]
    png = sys.argv[sys.argv.index("--png") + 1] if "--png" in sys.argv else None
    for name in names:
        app = Apparatus(name)
        rows, blocked = check(app)
        print("== %s: %d waypoints, %.1f m, %d wall boxes" % (name, len(app.waypoints), sum(r["length"] for r in rows), len(app.boxes)))
        for r in rows:
            print("  seg %2d -> %-26s %5.2f m  max step %.3f  wall clearance %.3f at %s" % (r["seg"], r["to"][:26], r["length"], r["max_step"], r["clearance"], r["at"]))
        print("  arrival discs (r = %.2f m):" % RADIUS)
        for a in arrival(app):
            print("   %2d %-26s ground %.3f  disc %.3f..%.3f  wall %.3f" % (a["i"], a["name"][:26], a["ground"], a["disc_min"], a["disc_max"], a["wall"]))
        beams, bad_b = check_beams(app)
        for b in beams:
            print("  beam %-10s %.2f m long; crossed by legs %s; nearest arrival disc: waypoint %d, %.2f m from the beam" % (
                b["name"], b["length"], [(c["leg"], "%.2f m from its end" % c["end_clear"], "%d deg" % c["angle"]) for c in b["crossings"]],
                b["nearest_wp"], b["nearest_gap"]))
        door, bad_d = check_door(app)
        if door:
            print("  door: leaf open %.1f deg; doorway clear %.2f m (y %.2f..%.2f, needs %.2f); route passes at y %s; leaf %.2f m from the route" % (
                door["open_deg"], door["clear_width"], door["from_y"], door["to_y"], DOOR_MIN, door["route_crosses_at_y"], door["leaf_to_route"]))
        for wn in getattr(app, "route_warnings", []):
            print("  near (not a failure): seg %d -> %s: %s" % wn)
        problems = ["seg %d -> %s: %s" % b for b in blocked] + bad_b + bad_d
        if problems:
            print("  FAILED:")
            for b in problems:
                print("   " + b)
        else:
            print("  PASS: no segment blocked (half width %.2f m, max step %.2f m), both beams crossed clear of their ends, doorway open" % (HALF_W, MAX_STEP))
        if png:
            draw(app, str(pathlib.Path(png) / ("route_%s.png" % name)), rows, door=door)
