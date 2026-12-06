"""Open-riser stair tiles for the depth student (2026-12-05, user: "Figure out what is needed for the student").

The competition stair (NIST open-riser stair; our held-out apparatus ours_v3 has it in physics): tread boards 3.8 cm thick,
0.267 m deep, 0.914 m wide, rise 20.3 cm, each tread 3.1 cm over the one below, NOTHING under the treads (the waist camera
sees through the open risers to the floor behind and below), solid side panels with rails. The student's training data held
18 open-riser courses in 2,048 (terrain-park real_stairs v9 open_riser_deck, rise 0.15-0.20, 4 cm boards, open sides).

This family covers the same construction with the dimensions drawn around and beyond the official ones; it is NOT the apparatus
course (no copy of its layout, its 4x4s, ramps, or its exact board numbers): per tile rise, board thickness, board depth,
overlap, width, tread count, side construction, what lies under the flight and the approach are drawn from ranges.

Variants (v):
  0 panels      solid side panels both sides (floor to 0.10-0.25 m above the nosing line) + rails, landing deck on top
  1 open_sides  two stringers only (the camera sees the floor beside and under the flight), one rail
  2 angled      panels one side, the flight turned 15-35 deg from the approach (route comes in at an angle, then turns)
  3 under_stuff panels both sides; bins / boxes under the flight and a back wall behind it (what shows through the risers varies)
  4 narrow      0.80-0.95 m between tall solid panels (to 1.0 m above the treads), like a boxed stair
  5 landing_turn panels both sides, a deck at the top and the route turns 90 deg left or right on it (like a landing exit)
By level (0 -> 9): rise 0.14 -> 0.22 m, overlap 0 -> 4.5 cm, board 2.5 -> 4.5 cm, 2 -> 6 boards (+ the step up to the deck),\nthe deck at most 1.15 m high (an open board > 1.2 m over the ground would be overhead in the eval's seen map).
Routes: each tile's route 0 goes up the flight onto the deck; route 1 is its reverse (down); route 2 starts 0.6-1.2 m off-axis.

    python make_open_riser_stairs.py <out dir>     (writes open_riser_stairs.json / .npz with terrain-park's make_fields.write)
"""
import math
import pathlib
import sys

import numpy as np

TP = pathlib.Path.home() / "Projects/terrain-park/terrains/generator/addons"
sys.path.insert(0, str(TP))
import make_fields as MF            # noqa: E402
import make_real_stairs as RS       # noqa: E402  (Tile, off, the board / rail / box helpers; labels)

KINDS = ("panels", "open_sides", "angled", "under_stuff", "narrow", "landing_turn")
LABELS = RS.LABELS
lerp, r4, off = MF.lerp, MF.r4, RS.off


def flight(T, rng, d, kind):
    """The flight along +x in a local frame rotated by yaw about p0; returns geometry facts and route points."""
    U = lambda a, b: float(rng.uniform(a, b))
    rise = U(lerp(0.14, 0.18, d), lerp(0.17, 0.22, d))
    thick = U(0.025, 0.045)
    depth = U(0.24, 0.30)
    overlap = U(lerp(-0.01, 0.0, d), lerp(0.02, 0.045, d))
    run = depth - overlap
    n = int(rng.integers(int(round(lerp(2, 3, d))), int(round(lerp(4, 6, d))) + 1))       # boards; the deck is step n + 1
    n = max(2, min(n, int(1.15 / rise) - 1))                       # deck top <= 1.15 m: an open board whose underside is > 1.2 m over
                                                                  # the ground counts as overhead in the eval's seen map (seen_map.OVERHEAD_Z)
    W = U(0.80, 0.95) if kind == "narrow" else U(lerp(1.30, 0.85, d), lerp(1.60, 1.05, d))
    yaw = math.radians(U(15, 35) * (1 if rng.random() < 0.5 else -1)) if kind == "angled" else 0.0
    L = n * run                                                   # deck front at u = L (last board front at (n-1) * run)
    u0 = -L / 2 - 0.5                                             # first board front, local u
    p0 = (u0 * math.cos(yaw), u0 * math.sin(yaw))                 # flight origin in the tile
    top = (n + 1) * rise
    for k in range(1, n + 1):                                     # board k: front at (k-1) run, top k rise, nothing under it
        T.board(p0, yaw, (k - 1) * run, (k - 1) * run + depth, W, k * rise, thick)
    deck_len = U(1.2, 1.6)
    deck_open = kind == "open_sides" and rng.random() < 0.5      # the deck front also a board on posts (open below) or a solid slab
    if deck_open:
        T.board(p0, yaw, L, L + deck_len, max(W, 1.6), top, thick)
        for s in (-1, 1):
            for uu in (L + 0.1, L + deck_len - 0.1):
                T.post(off(p0, yaw, uu, s * (max(W, 1.6) / 2 - 0.05)), 0.0, top - thick, 0.08)
    else:
        T.slab(p0, yaw, L, L + deck_len, max(W, 1.6) if kind != "narrow" else W, top)
    ext = (n + 1) * run
    if kind in ("panels", "under_stuff", "narrow", "landing_turn", "angled"):
        sides = (1, -1) if kind != "angled" else ((1,) if rng.random() < 0.5 else (-1,))
        hi = U(0.10, 0.25) if kind != "narrow" else U(0.8, 1.0)
        for s in sides:                                           # solid panel: per tread a box from the floor to above its nosing line
            v = s * (W / 2 + 0.02)
            for k in range(n + 1):
                a, b = off(p0, yaw, k * run - (0.3 if k == 0 else 0.0), v), off(p0, yaw, (k + 1) * run, v)
                T.box(a, b, 0.03, 0.0, (k + 1) * rise + hi, "wall", role=1)
            T.rail(off(p0, yaw, 0.0, v + s * 0.03), off(p0, yaw, L, v + s * 0.03), rise, top, 0.93)
    else:                                                         # open sides: stringers under the board ends, one rail
        for s in (1, -1):
            v = s * (W / 2 + 0.03)
            T.box(off(p0, yaw, 0.0, v), off(p0, yaw, L, v), 0.05, 0.0, rise - thick, "wall", role=1, z1b=top - thick)
        s = 1 if rng.random() < 0.5 else -1
        T.rail(off(p0, yaw, 0.0, s * (W / 2 + 0.06)), off(p0, yaw, L, s * (W / 2 + 0.06)), rise, top, 0.93)
    if kind == "under_stuff":                                     # bins under the flight and a back wall behind it
        for _ in range(int(rng.integers(2, 5))):
            uu, vv = U(0.1, L - 0.1), U(-W / 2 + 0.15, W / 2 - 0.15)
            hz = U(0.03, max(0.035, 0.4 * (rise - thick)))                  # below the middle of the lowest slot: the first riser stays open
            T.box(off(p0, yaw, uu - 0.12, vv), off(p0, yaw, uu + 0.12, vv), U(0.2, 0.35), 0.0, hz, "bench", role=1)
        T.box(off(p0, yaw, L - 0.02, -W / 2), off(p0, yaw, L - 0.02, W / 2), 0.03, 0.0, top - 0.05, "wall", role=1) if rng.random() < 0.5 else None
    c, s_ = math.cos(yaw), math.sin(yaw)
    T.boxes.append((p0[0] + c * L / 2, p0[1] + s_ * L / 2, top / 2, L / 2, W / 2, top / 2, yaw, 0.0, "stair_zone", 0, True))
    # routes: approach 1.2-2.0 m before the first board, up the middle, onto the deck (and a turn on it for landing_turn / angled)
    app = U(1.2, 2.0)
    start = off(p0, yaw, -app, U(-0.1, 0.1) * W) if kind != "angled" else (p0[0] - app, p0[1] + U(-0.15, 0.15))
    if kind == "angled":                                          # come in straight along x, line up with the flight before it
        pre = off(p0, yaw, -0.45, 0.0)
        mid = [pre]
    else:
        mid = []
    end_u = L + deck_len - 0.35
    deck_mid = off(p0, yaw, L + 0.45, 0.0)
    if kind == "landing_turn":
        sgn = 1 if rng.random() < 0.5 else -1
        endp = off(p0, yaw, L + 0.55, sgn * min(1.3, max(W, 1.6) / 2 + 0.5))
    else:
        endp = off(p0, yaw, end_u, 0.0)
    R0 = [start] + mid + [off(p0, yaw, L / 2, 0.0), deck_mid, endp]
    R2 = [off(p0, yaw, -app, s_off) for s_off in [U(0.6, 1.2) * (1 if rng.random() < 0.5 else -1)]] + [off(p0, yaw, -0.5, 0.0)] + R0[-3:]
    real = dict(rise=r4(rise), board_thick=r4(thick), board_depth=r4(depth), overlap=r4(overlap), run=r4(run), boards=n, width=r4(W),
                yaw_deg=r4(math.degrees(yaw)), deck_open=bool(deck_open), open_slot=r4(rise - thick), top=r4(top))
    for q in R0 + R2:
        assert -3.7 < q[0] < 3.7 and -3.7 < q[1] < 3.7, (kind, q)
    return real, [R0, R0[::-1], R2]


def tile(level, v):
    kind = KINDS[v]; d = level / 9
    rng = np.random.default_rng(700000 + 100 * level + v)
    T = RS.Tile()
    real, routes = flight(T, rng, d, kind)
    h, ht = T.finish()
    n = {}
    for b in T.boxes:
        n[b[8]] = n.get(b[8], 0) + 1
    P = dict(kind=kind, rise_m=[r4(lerp(0.14, 0.18, d)), r4(lerp(0.17, 0.22, d))], board_m=[0.025, 0.045], depth_m=[0.24, 0.30],
             overlap_m=[r4(lerp(-0.01, 0.0, d)), r4(lerp(0.02, 0.045, d))])
    return dict(variant_kind=kind, params=P, scan_top=True, realised=dict(primitive_counts=n, stairs=dict(kind="open_riser_" + kind, **real))), h, ht, T.boxes, [], routes


if __name__ == "__main__":
    out = pathlib.Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    M = MF.write(out, "open_riser_stairs", tile, LABELS, nvar=len(KINDS), seed0=700000)
    for m in M:
        if m["level"] in (0, 5, 9):
            print("  L%d %-12s %s" % (m["level"], m["variant_kind"], {k: v for k, v in m["realised"]["stairs"].items() if k != "kind"}))
