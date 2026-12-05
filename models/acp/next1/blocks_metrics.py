"""Short-block course metrics for one deploy-sim walk on scene blocks12 (deploy/hiking/sim/make_scene.py; 2026-11-30 late): 12 solid
8.9 cm blocks at x = 1.0 + 1.5 k, 1 ft / 2 ft across the walk, yaw 0 / 20 / 45 deg. The recording (sim_record_*.npz: t, qpos) is
replayed with mj_fwdPosition; foot-block contacts are classified by the foot sphere (toe tip: local x >= 0.10 m, as next_terms) and the
contact normal (|n_z| < 0.7 = against a side).
Per block: met (a foot touched it or the pelvis passed within half its span + 0.15 m when crossing its x), toe_side (a toe-tip
sphere against a side), other_side (any other sphere against a side), on_top (a foot stood on it). Grade: GOOD met and no side contact,
MIXED side contact by a non-toe sphere only, BAD a toe-tip side contact; MISSED not met (lateral drift).
    python blocks_metrics.py SCENE_XML REC_DIR   -> REC_DIR/blocks_metrics.json
"""
import glob
import json
import math
import os
import sys

import mujoco
import numpy as np

BLOCKS = [(1.0 + 1.5 * k, (0.305, 0.61)[k % 2], (0.0, 20.0, 45.0)[(k // 2) % 3]) for k in range(12)]


def main():
    xml, rd = sys.argv[1], sys.argv[2]
    m = mujoco.MjModel.from_xml_path(xml); d = mujoco.MjData(m)
    Z = [np.load(f) for f in sorted(glob.glob(os.path.join(rd, "sim_record_*.npz")))]
    t = np.concatenate([z["t"] for z in Z]); o = np.argsort(t, kind="stable")[::2]
    q = np.concatenate([z["qpos"] for z in Z])[o]
    feet = [m.body(n).id for n in ("left_ankle_roll_link", "right_ankle_roll_link")]
    fg = {g: (f, m.geom_pos[g][0] >= 0.10) for f in (0, 1) for g in range(m.ngeom) if m.geom_bodyid[g] == feet[f] and m.geom_contype[g]}
    bg = {}
    for k in range(12):
        try:
            bg[m.geom(f"beam_solid_{k}").id] = k
        except KeyError:
            pass
    S = [dict(met=False, toe_side=0, other_side=0, on_top=0) for _ in BLOCKS]
    pel = np.zeros((len(q), 3))
    for i in range(len(q)):
        d.qpos[:] = q[i]; mujoco.mj_fwdPosition(m, d); pel[i] = d.qpos[:3]
        for j in range(d.ncon):
            c = d.contact[j]; a, b = int(c.geom1), int(c.geom2)
            if c.dist > 0.002:
                continue
            f_, k_ = (fg.get(a), bg.get(b)) if a in fg else (fg.get(b), bg.get(a))
            if f_ is None or k_ is None:
                continue
            S[k_]["met"] = True
            if abs(c.frame[2]) < 0.7:
                S[k_]["toe_side" if f_[1] else "other_side"] += 1
            else:
                S[k_]["on_top"] += 1
    for k, (x, L, yaw) in enumerate(BLOCKS):
        i = int(np.argmax(pel[:, 0] > x)) if (pel[:, 0] > x).any() else None
        span = 0.5 * (L * math.cos(math.radians(yaw)) + 0.089 * math.sin(math.radians(yaw)))
        if i is not None and abs(pel[i, 1]) <= span + 0.15:
            S[k]["met"] = True
    rows = []
    for k, (x, L, yaw) in enumerate(BLOCKS):
        s = S[k]
        g = "MISSED" if not s["met"] else ("BAD" if s["toe_side"] else ("MIXED" if s["other_side"] else "GOOD"))
        rows.append(dict(block=k + 1, x=x, length_ft=round(L / 0.3048), yaw_deg=yaw, grade=g, **s))
    fell = bool((pel[:, 2] < 0.45).any())
    tot = {g: sum(r["grade"] == g for r in rows) for g in ("GOOD", "MIXED", "BAD", "MISSED")}
    out = dict(blocks=rows, totals=tot, fell=fell, max_x=round(float(pel[:, 0].max()), 2))
    json.dump(out, open(os.path.join(rd, "blocks_metrics.json"), "w"), indent=1)
    print(json.dumps(dict(totals=tot, fell=fell, max_x=out["max_x"])))


if __name__ == "__main__":
    main()
