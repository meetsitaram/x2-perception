"""Route of ours_v2 (the official apparatus, eval/build_ours_v2.py) by the November 2026 rules (rules PDF of 2026-11-18): the
mobility "buttons" are floor target regions the robot steps in. User / coordinator, 2026-12-01.

  * Target regions: centres read off the rules picture (p. 3; the CAD has no markings): APPROXIMATE, +-0.2 m.
  * Station rule (user): stop up to 0.30 m from the target centre (here: inside the region), facing the walking direction (the arrival
    leg), 1 s hold; then turn in place toward the roomier side (eval/route_v2.py station_waypoints / turn_plan, <= 60 deg steps,
    back-up of 0.30 m first when the turn is tight). No stop faces into structure: the stop is the point within 0.30 m of the centre
    with the most clearance to tall structure (route_v2.tall_mask), arrival heading kept.
  * 4x4 V: crossed square-ish (62-90 deg, eval/check_routes.py), the front 4x4 twice, the back one once, as the rules' A.
  * Sections: door, 4x4s, ramps, flat (headline ends at the C2 region before the stairs) | stairs, landing (scored beside).

    python eval/tools/build_route_ours_v2.py          (CPU, < 1 min; writes eval/data/apparatus/ours_v2/route.json)
"""
from __future__ import annotations

import json
import math
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
DIR = HERE / "data" / "apparatus" / "ours_v2"

STOP_R = 0.30
# (name, x, y, kind, section): "pass" (varied with APP_VARY unless fixed), "fixed" pass, "target" region (approximate centre)
PLAN = [
    ("to the door", 2.05, 1.215, "fixed", "door"),
    ("through the door", 2.85, 1.215, "pass", "door"),
    ("in the V, front side", 2.90, 1.00, "fixed", "4x4s"),
    ("A1 region (right of the door, past the front 4x4)", 3.25, 0.32, "target", "4x4s"),
    ("back over the front 4x4", 2.90, 1.00, "fixed", "4x4s"),
    ("in the V, back side", 2.95, 1.42, "fixed", "4x4s"),
    ("A2 region (past the back 4x4)", 3.25, 2.10, "target", "4x4s"),
    ("ramps, back side", 4.00, 1.85, "pass", "ramps"),
    ("over the back hill", 5.00, 1.85, "pass", "ramps"),
    ("B1 region (ramps' far end, back side)", 5.80, 2.05, "target", "ramps"),
    ("ramps, diagonal", 5.00, 1.20, "pass", "ramps"),
    ("B2 region (ramps' start, front side)", 4.25, 0.55, "target", "ramps"),
    ("ramps, front side", 5.45, 0.62, "pass", "ramps"),
    ("C1 region (before the small wall)", 6.70, 0.35, "target", "flat"),
    ("around the small wall", 7.30, 1.05, "pass", "flat"),
    ("C2 region (after the small wall, foot of the stairs)", 8.00, 0.35, "target", "flat"),
    ("foot of the stairs", 8.25, 0.464, "fixed", "stairs"),
    ("up the stairs", 9.60, 0.464, "fixed", "stairs"),
    ("landing, turn left", 10.30, 0.55, "fixed", "landing"),
    ("D region (landing, end)", 10.40, 1.50, "target", "landing"),
]
SECTIONS = ["door", "4x4s", "ramps", "flat", "stairs", "landing"]
HEADLINE_SECTIONS = ["door", "4x4s", "ramps", "flat"]


def beam_lines(solids):
    out = []
    for nm, key in (("front 4x4", ("group_147", "group_148")), ("back 4x4", ("group_145", "group_146"))):
        S = [b for b in solids if any(k in b["name"] for k in key)]
        C = np.array([b["center"] for b in S])[:, :2].mean(0)
        b0 = max(S, key=lambda b: max(b["half"][:2]))
        w, x, y, z = b0["quat"]
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z)]])
        ax = int(np.argmax(b0["half"][:2]))
        u = R[:, ax] / np.linalg.norm(R[:, ax]); L = b0["half"][ax]
        top = max(b["center"][2] + b["half"][2] for b in S)
        out.append(dict(name=nm, a=[round(float(v), 3) for v in C - u * L], b=[round(float(v), 3) for v in C + u * L], top=round(float(top), 3)))
    return out


def main():
    solids = json.load(open(DIR / "cad_solids.json"))["boxes"]
    base = dict(
        name="ours_v2_mobility", apparatus="ours_v2", units="m",
        frame="our eval frame (x along the lane from the start end, y across, z up, deck top z = 0); official CAD turned 180 deg: "
              "x = 12.192 - x_nist, y = 5.4324 - y_nist, z = z_nist - 0.14",
        source="eval/tools/build_route_ours_v2.py: November 2026 rules (floor target regions, centres APPROXIMATE +-0.2 m from the rules "
               "picture p.3), station rule of 2026-12-01 (stop within 0.30 m, facing the walking direction, turn toward the open side)",
        raster="cad_20mm_walk.npz", raster_full="cad_20mm.npz", walls="cad_walls.json", solids="cad_solids.json", floor=0.0,
        spawn=[0.80, 1.215, 0.0], sections=SECTIONS, headline_sections=HEADLINE_SECTIONS,
        beams=beam_lines(solids),
        zones=[dict(cls="wedge", rect=[3.655, -0.02, 6.105, 2.46]), dict(cls="stair", rect=[8.50, -0.05, 9.76, 0.95])],
        door=dict(name="door", plane_x=2.50, span_y=[0.73, 1.70], hinge=[2.436, 1.667], open_deg=94.5,
                  leaf=[[2.436, 1.667], [1.499, 1.742]], leaf_in_walls=True),
        vary=dict(xy_m=0.15, heading_deg=15.0, min_clear_m=0.3, salt=7919,
                  rule="APP_VARY=1: pass-through waypoints (kind pass, not fixed) shifted perpendicular to the path, seeded by the trial seed"),
        waypoints=[])
    json.dump(base, open(DIR / "route.json", "w"), indent=1)          # so Apparatus loads; waypoints follow
    from apparatus import Apparatus
    import route_v2 as RV
    app = Apparatus("ours_v2")
    C = RV.clearance(app)[0]
    M = RV.tall_mask(app)
    wps, notes = [], []
    prev = np.array(base["spawn"][:2])
    for k, (name, x, y, kind, sec) in enumerate(PLAN):
        if kind != "target":
            wps.append(dict(name=name, x=x, y=y, heading_deg=None, hold_s=0.0, section=sec, kind="pass", fixed=kind == "fixed"))
            prev = np.array([x, y])
            continue
        best = None
        for dx in np.arange(-STOP_R, STOP_R + 1e-9, 0.01):
            for dy in np.arange(-STOP_R, STOP_R + 1e-9, 0.01):
                if dx * dx + dy * dy > STOP_R ** 2:
                    continue
                q = (x + dx, y + dy)
                if RV.on_obstacle(app, *q) or RV.beam_gap(app, *q) < 0.20:
                    continue
                v = float(RV.clear_at(app, C, *q)) - 0.05 * math.hypot(dx, dy)     # most clearance, then nearest the centre
                if best is None or v > best[0]:
                    best = (v, q)
        stop = (round(best[1][0], 3), round(best[1][1], 3))
        hd = math.degrees(math.atan2(stop[1] - prev[1], stop[0] - prev[0]))
        nxt = next(((p[1], p[2]) for p in PLAN[k + 1:]), None)
        sw, plan = RV.station_waypoints(app, C, M, name, sec, stop, round(hd, 1), nxt)
        sw[0].update(target=[x, y], target_note="approximate centre (+-0.2 m)", stop_from_target_m=round(math.hypot(stop[0] - x, stop[1] - y), 3),
                     clearance_m=round(float(RV.clear_at(app, C, *stop)), 3))
        if name.startswith("C2"):
            for w in sw[1:]:
                w["section"] = "stairs"                      # the headline ends at the C2 hold; turning to the stairs is the stairs part
        wps += sw
        notes.append((name, stop, round(hd, 1), sw[0]["clearance_m"], plan and plan.get("side"), plan and plan.get("backup")))
        prev = np.array(stop) if not (plan and plan.get("backup")) else np.array([sw[1]["x"], sw[1]["y"]])
    base["waypoints"] = wps
    json.dump(base, open(DIR / "route.json", "w"), indent=1)
    for n in notes:
        print(n)
    print(len(wps), "waypoints; beams", base["beams"])


if __name__ == "__main__":
    main()
