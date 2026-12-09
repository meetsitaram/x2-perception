"""slab19 goal tiles (2026-12-05; docs/findings/SLAB_19CM_INVESTIGATION_20261205.md; user: "make all the routes just getting onto the slab
and getting down"). CPU, numpy only. Appends the family "slab19" to a goal-tile file and writes a data cfg that points at it.

Geometry (user, 2026-12-05: "similar to the setup i have in my pics"; = make_scene park_all block_one / block_step and
eval/tools/block_step_test.py, solid boxes, the open block cores not modelled). Procedural tiles like acp/goals.py: per-world mocap prop
boxes sunk into the floor so their top is the step height (4 new slot sizes: the platform and the 3 stair tiers, one geom per world each).
  slab19          the single-step platform: one box SLAB_DEPTH (1.0) m deep x SLAB_WIDTH (1.182) m wide, top U(0.17, 0.21) m
  slab19_stairs   the 3-step block stairs (SLAB_STAIRS_SHARE of the tiles, 0.25): rises U(0.17, 0.21) m, treads 0.25 / 0.28 / 0.25,
                  1.0 m top landing (stairs_tile below)
Both yawed U(-a, a), a = 30 deg x level / 9 (level 0 square, level 9 up to 30 deg off square).
Route: spawn heading +x; waypoint 1 = a STATION on the top (stop on top), placed so the stance toe is U(0.05, 0.70) m from the far
edge (the step-down starts from rest on top); waypoint 2 = the goal station 0.8 m past the far edge on the floor. Starts (user,
2026-12-05: "lets limit the scope to stepping from rest or just under 1 meter away from the slab"): every episode from rest, stance toe
d0 from the face sampled continuously, 60 % U(0.02, 0.95) m + 40 % U(0.02, 0.30) m ("all the way to right next to the stair step") (make_scene block_step TOE_OFF: toe 0.13 m ahead of the pelvis).

Scripted footholds (tile info "footholds": [x, y, z, foot] in walking order, foot 0 = left (+y), 1 = right; the foot contact point =
sole centre, x 0.038 m in the ankle frame; acp/slab19.py follows them for the scripted share of episodes):
  floor approach   (starts beyond 0.45 m) steps 0.15-0.45 m; the last two floor footholds: the step-up foot's stance toe (collision front, 0.13 m ahead of
                   the point) d_B in U(0.05, 0.45) m from the face, the other foot's d_A <= 0.26 m (so the step-up keeps the feet
                   <= 0.55 m apart); a from-rest start at <= 0.45 m keeps its spawn stance as the last floor footholds
  step-up          on the top with the heel (collision rear, 0.13 m behind) >= 3 cm past the face, toe >= 3 cm from the far edge,
                   feet <= 0.55 m apart
  top              steps 0.15-0.45 m to the step-down: the last top foothold's toe 0.03-0.15 m from the far edge
  step-down        landing point 0.16-0.45 m past the edge (heel >= 3 cm past it), feet <= 0.55 m apart; then the floor to the goal
  feet             half width U(0.09, 0.12) m; jitter +-2 cm along, +-1.5 cm across where the margins above still hold

    python tools/build_slab19.py SRC_GOALS.json SRC_CFG.json OUT_DIR [TILES_PER_LEVEL=48] [SEED=20261205]
"""
import copy
import json
import math
import os
import sys

import numpy as np

X_OFF, Y_OFF = -40.0, 0.0                       # acp/goals.py: the procedural tiles' place (flat floor)
DEPTH = float(os.environ.get("SLAB_DEPTH", "1.0"))       # platform top depth (m; estimated from the user's photo, make_scene block_one)
WIDTH = float(os.environ.get("SLAB_WIDTH", "1.182"))     # platform / block stairs width (three 0.394 m blocks)
TREADS = (0.25, 0.28, 0.25)                              # block stairs (eval/tools/block_step_test.py, user's measurement)
ST_LANDING = 1.0
STAIRS_SHARE = float(os.environ.get("SLAB_STAIRS_SHARE", "0.25"))
TOE, HEEL = 0.13, 0.13                          # point -> padded collision front / rear (0.148 + 0.02 - 0.038; 0.072 + 0.02 + 0.038)
TOE_OFF = 0.13                                  # pelvis -> toe at spawn (make_scene / block_step_test.py)
X_FACE0 = 2.6                                   # local x of the face at y = 0


def fill_back(x_end, x_prev, rng, lo=0.15, hi=0.45):
    """footholds from just after x_prev to x_end (x_end last, walking order), steps within [lo, hi] (even spacing, +-0.04 m
    jitter on the inner ones); [x_end] when the gap is already one step."""
    gap = x_end - x_prev
    n = max(1, int(math.ceil(gap / (0.5 * (lo + hi)))))
    while n > 1 and gap / n < lo:
        n -= 1
    xs = [x_prev + gap * (i + 1) / n for i in range(n)]
    for i in range(n - 1):
        xs[i] += float(rng.uniform(-0.04, 0.04))
    return xs


def tile(level, k, rng):
    top = float(rng.uniform(0.17, 0.21))
    half = (DEPTH / 2, WIDTH / 2, 0.15)          # sunk into the floor: top = slab height
    amax = math.radians(30.0) * level / 9.0
    th = float(rng.uniform(-amax, amax)) if amax > 0 else 0.0
    t = math.tan(th)
    d0 = float(rng.uniform(0.02, 0.30) if rng.random() < 0.4 else rng.uniform(0.02, 0.95))   # from rest: U(0.02, 0.95), 40 % extra on 0.02-0.30
    e0 = float(rng.uniform(0.05, 0.70))                                                       # step-down from rest on top
    cx, cy = X_FACE0 + half[0] * math.cos(th), half[0] * math.sin(th)
    x_far0 = X_FACE0 + DEPTH / math.cos(th)
    face = lambda y: X_FACE0 - y * t            # noqa: E731
    far = lambda y: x_far0 - y * t              # noqa: E731
    hw = float(rng.uniform(0.09, 0.12))
    yof = (hw, -hw)
    spawn_x = face(0.0) - d0 - TOE_OFF
    st_x = far(0.0) - e0 - TOE_OFF                # top station: pelvis such that the toe is e0 from the far edge
    # ---- floor: the last two floor footholds
    fB = int(rng.integers(2))                     # step-up foot
    fA = 1 - fB
    if d0 <= 0.45:                                # from rest: the spawn stance is the last floor stance
        dB = dA = d0
        floor = []
    else:
        dB = float(rng.uniform(0.05, 0.45))
        lo, hi = max(0.05, dB - 0.30), min(0.26, dB + 0.05)
        dA = float(rng.uniform(lo, hi)) if lo < hi else min(0.26, dB)
        xA = face(yof[fA]) - dA - TOE; xB = face(yof[fB]) - dB - TOE
        xs = fill_back(min(xA, xB), spawn_x + 0.04, rng)[:-1]      # earlier floor steps, alternating, ending before B, A
        n = len(xs)
        feet = [(fA if (n - 1 - i) % 2 == 0 else fB) for i in range(n)]
        floor = [[x, yof[f], 0.0, f] for x, f in zip(xs, feet)] + [[xB, yof[fB], 0.0, fB], [xA, yof[fA], 0.0, fA]]
    xA_last = face(yof[fA]) - dA - TOE
    # ---- step-up
    lo = face(yof[fB]) + 0.03 + HEEL
    xBu = lo + float(rng.uniform(0.0, max(0.0, min(0.25, xA_last + 0.55 - lo))))
    loA = max(face(yof[fA]) + 0.03 + HEEL, xBu - 0.05)
    xAu = loA + float(rng.uniform(0.0, max(0.0, min(0.30, xBu + 0.55 - loA))))
    xAu = min(xAu, far(yof[fA]) - 0.03 - TOE)
    up = [[xBu, yof[fB], top, fB], [xAu, yof[fA], top, fA]]
    # ---- top to the step-down: last top foothold (stance C) toe 0.03-0.15 from the far edge, D's last top foothold behind it
    eC = float(rng.uniform(0.03, 0.15))
    fC = int(rng.integers(2)); fD = 1 - fC
    xC = far(yof[fC]) - eC - TOE
    xD = xC - float(rng.uniform(0.0, 0.30))
    mid = [x for x in fill_back(min(xC, xD), max(xBu, xAu), rng)[:-1]]
    last_up_foot = fA
    feet_top = []
    f = 1 - last_up_foot
    for _ in mid:
        feet_top.append(f); f = 1 - f
    # the last two top footholds must be D then C with alternation: fix C / D to the parity reached
    fD = f; fC = 1 - f
    xC = far(yof[fC]) - eC - TOE
    xD = min(xC - float(rng.uniform(0.0, 0.30)), far(yof[fD]) - 0.03 - TOE)
    xD = max(xD, face(yof[fD]) + 0.03 + HEEL)
    top_fh = [[x, yof[ff], top, ff] for x, ff in zip(mid, feet_top)] + [[xD, yof[fD], top, fD], [xC, yof[fC], top, fC]]
    # ---- step-down: D lands first, then C
    lo = far(yof[fD]) + 0.03 + HEEL
    xDl = lo + float(rng.uniform(0.0, max(0.0, min(0.45 - 0.16, xC + 0.55 - lo))))
    loC = max(far(yof[fC]) + 0.03 + HEEL, xDl - 0.10)
    xCl = loC + float(rng.uniform(0.0, max(0.0, min(0.30, xDl + 0.55 - loC))))
    down = [[xDl, yof[fD], 0.0, fD], [xCl, yof[fC], 0.0, fC]]
    goal_x = far(0.0) + 0.8
    rest = []
    f = fD; x = max(xDl, xCl)
    while x + 0.15 < goal_x + 0.04:
        x = min(x + float(rng.uniform(0.15, 0.45)), goal_x + 0.04)
        rest.append([x, yof[f], 0.0, f]); f = 1 - f
    rest.append([goal_x + 0.04, yof[f], 0.0, f])
    fh = floor + up + top_fh + down + rest
    # ---- jitter, kept only where the margins hold
    out = []
    for x, y, z, ff in fh:
        jx, jy = float(rng.uniform(-0.02, 0.02)), float(rng.uniform(-0.015, 0.015))
        nx, ny = x + jx, y + jy
        on_top = z > 0.05
        ok = (face(ny) + 0.03 + HEEL <= nx <= far(ny) - 0.03 - TOE) if on_top else (nx + TOE <= face(ny) - 0.03 or nx - HEEL >= far(ny) + 0.03)
        okx = (face(y) + 0.03 + HEEL <= x <= far(y) - 0.03 - TOE) if on_top else True
        out.append([nx, ny, z, ff] if (ok or not okx) else [x, y, z, ff])
    L = lambda p: [p[0] + X_OFF, p[1] + Y_OFF, p[2], int(p[3])]   # noqa: E731
    box = dict(center=[cx + X_OFF, cy + Y_OFF, top - half[2]], half=list(half), yaw=th)
    route = [[st_x + X_OFF, 0.0 + Y_OFF, top, 0.0, 1.0], [goal_x + X_OFF, 0.0 + Y_OFF, 0.0, 0.0, 1.0]]
    info = dict(slab=dict(top=top, yaw_deg=math.degrees(th), half=list(half), face_x0=X_FACE0 + X_OFF, far_x0=x_far0 + X_OFF),
                start_toe_m=d0, down_toe_m=e0, liftoff_toe_m=[dB, dA], footholds=[L(p) for p in out])
    return dict(name=f"slab19_L{level}_k{k}", family="slab19", level=level, boxes=[box], spawn=[spawn_x + X_OFF, 0.0 + Y_OFF, 0.0, 0.0],
                route=route, v_max=0.8, info=info)


def stairs_tile(level, k, rng):
    """the 3-step block stairs (rises r = U(0.17, 0.21) m each, treads 0.25 / 0.28 / 0.25 m, a 1.0 m top landing, WIDTH wide; tiers as
    one solid box each from its riser to the back, sunk to their top); from rest d0 from riser 1; the route ends with a station on the
    landing (no 0.57 m drop at its back). No scripted footholds (the padded sole does not fit a 0.25 m tread with 3 cm margins): these
    episodes always use the planner."""
    r = float(rng.uniform(0.17, 0.21))
    amax = math.radians(30.0) * level / 9.0
    th = float(rng.uniform(-amax, amax)) if amax > 0 else 0.0
    d0 = float(rng.uniform(0.02, 0.30) if rng.random() < 0.4 else rng.uniform(0.02, 0.95))
    xs = [0.0, TREADS[0], TREADS[0] + TREADS[1], sum(TREADS) + ST_LANDING]
    c, s_ = math.cos(th), math.sin(th)
    boxes = []
    for i in range(3):
        hx = (xs[3] - xs[i]) / 2
        lx = X_FACE0 + xs[i] + hx                                   # local centre along the stair axis (riser 1 at X_FACE0)
        cxl, cyl = X_FACE0 + (lx - X_FACE0) * c, (lx - X_FACE0) * s_
        boxes.append(dict(center=[cxl + X_OFF, cyl + Y_OFF, r * (i + 1) - 0.30], half=[hx, WIDTH / 2, 0.30], yaw=th))
    spawn_x = X_FACE0 - d0 - TOE_OFF
    land_x = X_FACE0 + (xs[2] + TREADS[2] + 0.5) / c
    route = [[land_x + X_OFF, 0.0 + Y_OFF, 3 * r, 0.0, 1.0]]
    info = dict(slab=dict(top=3 * r, rise=r, yaw_deg=math.degrees(th), treads=list(TREADS), landing=ST_LANDING), start_toe_m=d0)
    return dict(name=f"slab19st_L{level}_k{k}", family="slab19_stairs", level=level, boxes=boxes,
                spawn=[spawn_x + X_OFF, 0.0 + Y_OFF, 0.0, 0.0], route=route, v_max=0.8, info=info)


def main():
    src_g, src_c, out = sys.argv[1], sys.argv[2], sys.argv[3]
    per = int(sys.argv[4]) if len(sys.argv) > 4 else 48
    rng = np.random.default_rng(int(sys.argv[5]) if len(sys.argv) > 5 else 20261205)
    g = json.load(open(src_g))
    assert "slab19" not in g["families"]
    new = [tile(l, k, rng) for l in range(10) for k in range(per)]
    nst = max(1, int(round(per * STAIRS_SHARE / (1 - STAIRS_SHARE))))
    new_st = [stairs_tile(l, k, rng) for l in range(10) for k in range(nst)]
    g2 = dict(g); g2["tiles"] = g["tiles"] + new + new_st; g2["families"] = list(g["families"]) + ["slab19", "slab19_stairs"]
    g2["note"] = (g.get("note", "") + " | slab19 (2026-12-05, tools/build_slab19.py): + %d single-slab tiles (19 +- 2 cm, 0-30 deg, "
                  "near / walking starts, stop on top, step down, scripted footholds in info)" % len(new))
    os.makedirs(out, exist_ok=True)
    gname = os.path.basename(src_g).replace(".json", "_slab19.json")
    json.dump(g2, open(os.path.join(out, gname), "w"))
    c = json.load(open(src_c))
    c2 = copy.deepcopy(c)
    c2["goal_tiles"] = dict(c["goal_tiles"]); c2["goal_tiles"]["file"] = os.path.join(os.path.dirname(c["goal_tiles"]["file"]), gname)
    c2["note"] = "slab19 (2026-12-05): = %s with the goal tiles + slab19 (%s) | %s" % (os.path.basename(src_c), gname, c.get("note", ""))
    cname = os.path.basename(src_c).replace(".json", "_slab19.json")
    json.dump(c2, open(os.path.join(out, cname), "w"), indent=1)
    lv = [t["info"]["liftoff_toe_m"][0] for t in new]
    print(f"{len(new_st)} slab19_stairs tiles; {len(new)} slab19 tiles -> {out}/{gname}; cfg {out}/{cname} (goal file path {c2['goal_tiles']['file']}); "
          f"step-up lift-off toe-to-face: <0.15 {sum(x < 0.15 for x in lv)}, 0.15-0.30 {sum(0.15 <= x < 0.30 for x in lv)}, "
          f">=0.30 {sum(x >= 0.30 for x in lv)}; footholds per tile {min(len(t['info']['footholds']) for t in new)}-"
          f"{max(len(t['info']['footholds']) for t in new)}")


if __name__ == "__main__":
    main()
