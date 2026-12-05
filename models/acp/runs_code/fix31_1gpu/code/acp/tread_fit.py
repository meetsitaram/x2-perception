"""fix31r tread fit of the padded foot (2026-12-02; CPU). Usage (code folder on PYTHONPATH):
    python -m acp.tread_fit GOAL_TILES_JSON [TILES_PER_FAMILY]
For every goal stair family: the route of each sampled tile (spawn + waypoints) is sampled every 5 mm; the box-only ground height
(goal-tile props boxes + the tile's tile_walls, exact, gear_sonic Terrain) gives runs of constant height = treads (2 cm above the
floor up to 0.6 m long; longer runs are landings); a tread's usable length is the part with nothing solid in the padded ring's band
(1 to 5 cm above the tread: a nosing overhang counts). Free length = usable - 0.26 m (foot outline 0.22 + 2 x 2 cm pad). Prints per
family: treads, min / median usable length, min free length, share of treads with free < 0 and < 2 cm; one "TREADFIT {json}" line.
Note: the route crosses the treads along the stair direction; a diagonal route would read longer treads (the minimum is the figure)."""
from __future__ import annotations

import ast
import json
import sys

import torch

STAIRS = ("stairs_up", "stairs_down", "ext_stairs", "ext_nosed_stairs", "ext_real_stairs")
PAD_FOOT = 0.22 + 2 * 0.02


def _v(x):
    return ast.literal_eval(x) if isinstance(x, str) else x


def main():
    from gear_sonic.supermimic.terrain import Terrain
    path = sys.argv[1]
    k_per = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    g = json.load(open(path))
    tw = g.get("tile_walls") or {}
    out = {}
    for fam in STAIRS:
        tiles = [t for t in g["tiles"] if t["family"] == fam]
        if not tiles:
            continue
        step = max(1, len(tiles) // k_per)
        sel = tiles[::step][:k_per]
        names, props, routes = [], {}, []
        for t in sel:
            bx = [dict(center=b["center"], half=b["half"], **({"quat": b["quat"]} if b.get("quat") else {"yaw": b.get("yaw", 0.0)}))
                  for b in (_v(t.get("boxes")) or [])]
            info = _v(t.get("info")) or {}
            for w in (tw.get(info.get("tile_id", ""), []) or tw.get(t["name"], []) or []):
                bx.append(dict(center=w[:3], half=w[3:6], quat=w[6:10]))
            names.append(t["name"]); props[t["name"]] = bx
            sp = _v(t["spawn"]); rt = _v(t["route"])
            routes.append([sp[:2]] + [w[:2] for w in rt])
        T = Terrain(names, props, "cpu", world_slots=True)
        usable = []
        for c, poly in enumerate(routes):
            pts = []
            for a, b in zip(poly[:-1], poly[1:]):
                a, b = torch.tensor(a, dtype=torch.float32), torch.tensor(b, dtype=torch.float32)
                L = float((b - a).norm())
                n = max(2, int(L / 0.005))
                s = torch.linspace(0, 1, n)[:, None]
                pts.append(a + s * (b - a))
            P = torch.cat(pts)
            clip = torch.tensor([c])
            h = T.height(P[None, :, 0], P[None, :, 1], clip, with_raster=False)[0]
            band = torch.zeros_like(h, dtype=torch.bool)
            for dz in (0.01, 0.02, 0.03, 0.04, 0.05):
                q = torch.stack((P[:, 0], P[:, 1], h + dz), -1)[None]
                band |= T.penetration(q, clip)[0] > 0
            ds = (P[1:] - P[:-1]).norm(dim=-1)
            # runs of constant height (within 5 mm), above the floor
            i = 0
            while i < len(h):
                j = i
                while j + 1 < len(h) and abs(float(h[j + 1] - h[i])) < 0.005:
                    j += 1
                if float(h[i]) > 0.02:
                    seg_ok = ~band[i:j + 1]
                    best, cur = 0.0, 0.0                              # longest band-free stretch of the run
                    for k in range(i, j + 1):
                        cur = cur + (float(ds[k - 1]) if k > i else 0.0) if bool(seg_ok[k - i]) else 0.0
                        best = max(best, cur)
                    run = float(ds[i:j].sum()) if j > i else 0.0
                    if 0.05 < run <= 0.6:
                        usable.append(best)
                i = j + 1
        if not usable:
            out[fam] = dict(treads=0); continue
        u = torch.tensor(usable)
        # walking up or down a stair the padded foot meets ONE riser per tread (up: the riser ahead; down: the riser behind; the other
        # end is a drop): free1 = usable - (0.22 + 0.02). free2 = usable - 0.26 (a face at both ends, e.g. a tread between walls ahead
        # and behind). p05 = 5th percentile (the minimum includes partial runs where a route turns on a landing).
        f1 = u - (0.22 + 0.02)
        f2 = u - PAD_FOOT
        q = lambda x, k: round(float(torch.quantile(x, k)), 3)
        out[fam] = dict(tiles=len(sel), treads=len(usable), usable_min=round(float(u.min()), 3), usable_p05=q(u, 0.05), usable_med=q(u, 0.5),
                        free1_p05=q(f1, 0.05), free1_med=q(f1, 0.5), share_free1_lt0=round(float((f1 < 0).float().mean()), 3),
                        free2_p05=q(f2, 0.05), share_free2_lt0=round(float((f2 < 0).float().mean()), 3))
        print(fam, out[fam], flush=True)
    print("TREADFIT " + json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
