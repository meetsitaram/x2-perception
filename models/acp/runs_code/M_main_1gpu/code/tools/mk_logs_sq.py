"""Straight-4x4 goal tiles (2026-11-30; user: "focus on 4x4s alone first to verify if all these fixes help improve the walks",
"only focus on straight 4x4s first"). One family, logs_sq: a single 4x4 (8.9 x 8.9 cm, the LOG4 prop slot, a solid MuJoCo box, no
heightfield) lying across a straight route, crossed square-on (yaw within +-10 deg of perpendicular), then the logs family's turn and
leg to a station. Built from acp/goals.py's own helpers (box / wp / turn_after / leg_after), so the tiles live where the goal tiles
always live (x = -40) and use only the prop slot the logs family already uses (one LOG4 per tile).
Levels: top 5.5 cm at L0 rising to the full 8.9 cm 4x4 from L4 on (L4-L9 all full height); run-up from spawn to the 4x4 face
1.2-3.2 m (the deploy sim's straight-beam course has 3.1 m; shorter run-ups test the start), drawn per tile.

    python tools/mk_logs_sq.py <in goal_tiles json (for default_q, stand_root_h, offsets)> <out json> [seeds=24]
Output keeps only the logs_sq family (stage 3 then trains goal routes over straight 4x4s only; the reference-motion half is unchanged).
"""
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from acp import goals as G  # noqa: E402

YAW_MAX = math.radians(10.0)
V_SQ = 0.5          # route speed cap (user, 2026-11-30: "can we cap max speed to 0.5 m/s"); was G.V_MAX 2.0 copied from logs


def logs_sq(level, rng):
    top = min(2 * G.LOG4[2], 0.055 + level * (2 * G.LOG4[2] - 0.055) / 4)
    yaw = math.pi / 2 + rng.uniform(-YAW_MAX, YAW_MAX)
    xl = rng.uniform(1.2, 3.2) + G.LOG4[1]                 # spawn to the face: 1.2-3.2 m
    boxes = [G.box(G.LOG4, xl, 0.0, top, yaw)]
    xe = xl + 0.6
    route = [G.wp(xe, 0.0, 0.0, 0.0)]
    h = G.turn_after(level, rng)
    x, y = G.leg_after(xe, 0.0, h, rng.uniform(1.0, 1.6))
    route.append(G.wp(x, y, 0.0, h, station=True))
    return boxes, [0.0, 0.0, 0.0, 0.0], route, V_SQ, dict(log_height=round(top, 3), log_yaw=round(yaw, 3),
                                                            yaw_off_deg=round(math.degrees(yaw - math.pi / 2), 1), runup_m=round(xl - G.LOG4[1], 2))


def main():
    src, out = sys.argv[1], sys.argv[2]
    seeds = int(sys.argv[3]) if len(sys.argv) > 3 else 24
    d = json.load(open(src))
    tiles = []
    for level in range(10):
        for s in range(seeds):
            rng = np.random.default_rng(777000 + 100 * level + s)
            b, sp, rt, vm, info = logs_sq(level, rng)
            sp = [sp[0] + G.X_OFF, sp[1] + G.Y_OFF, sp[2], sp[3]]
            tiles.append(dict(name=f"goal_logs_sq_L{level}_s{s}", family="logs_sq", level=level, boxes=b, spawn=sp, route=rt, v_max=vm, info=info))
    o = dict(note="straight 4x4 only (tools/mk_logs_sq.py, 2026-11-30): family logs_sq, one 8.9 cm 4x4 box square-on (+-10 deg) per "
                  "route, top 5.5 cm (L0) to 8.9 cm (L4-L9), run-up 1.2-3.2 m | from " + os.path.basename(src),
             default_q=d["default_q"], stand_root_h=d["stand_root_h"], families=["logs_sq"], x_off=d["x_off"], y_off=d["y_off"],
             tiles=tiles, tile_walls={})
    yo = [abs(t["info"]["yaw_off_deg"]) for t in tiles]
    print(f"{len(tiles)} tiles, levels 0-9 x {seeds}; |yaw off| max {max(yo):.1f} deg, full-height 4x4 tiles "
          f"{sum(t['info']['log_height'] >= 0.088 for t in tiles)}")
    json.dump(o, open(out, "w"))


if __name__ == "__main__":
    main()
