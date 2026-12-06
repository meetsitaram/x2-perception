"""Realism gate for the open_riser_stairs family (2026-12-05). Per tile and route, the checks every eval / collect trial runs
(harness.solid_gate: no height-field obstacle; harness.seen_gate: the perfect-map scan is what the physics stands on), the course
slope gate, plus the open-riser checks of this family:
  open:  a horizontal ray at mid-slot height (between board k's underside and board k-1's top) from 0.4 m before the flight
         along the flight axis passes the first board front (the slot is open, as on the official stair)
  tops:  a ray down at the middle of every board hits it at its top (+-1 cm), and the scan (app.scan_height) says the same
usage: PA_TERRAIN_DIR=<dir with open_riser_stairs.json> gate_open_riser.py out.json   (run from the repo root)"""
import sys, json, math, os, traceback
import numpy as np, mujoco
sys.path.insert(0, "eval")
import ladder as L, x2 as X, harness as H, solid_course as S

J = json.load(open(os.path.join(os.environ["PA_TERRAIN_DIR"], "open_riser_stairs.json")))
gg = np.zeros(6, np.uint8); gg[4] = gg[5] = 1; gid = np.zeros(1, np.int32)
out, bad = [], 0
for t in J["tiles"]:
    st = t["realised"]["stairs"]
    for r in range(len(t["routes"])):
        rec = dict(tile=t["tile_id"], route=r, kind=t["variant_kind"])
        try:
            c = L.tile("g", "open_riser_stairs", t["tile_id"], route=r)
            x = X.build(c); m = x.m if hasattr(x, "m") else x.model
            d = mujoco.MjData(m); mujoco.mj_forward(m, d)
            H.solid_gate(m, c); H.seen_gate(m, c)
            rec["solid_seen"] = "ok"
            sg = S.slope_gate(c); rec["slope_gate"] = bool(sg[0])
            if r == 0:                                            # geometry checks once per tile
                yaw = math.radians(st["yaw_deg"]); cy, sy = math.cos(yaw), math.sin(yaw)
                n, run, rise, th = st["boards"], st["run"], st["rise"], st["board_thick"]
                Lf = n * run; u0 = -Lf / 2 - 0.5
                P0 = np.array([u0 * cy, u0 * sy])
                w = lambda u, v=0.0: P0 + u * np.array([cy, sy]) + v * np.array([-sy, cy])
                zs = 0.75 * (rise - th)                               # 3/4 up the first slot (floor .. board 1 underside), above any bin
                o = np.r_[w(-0.4), zs]; dist = mujoco.mj_ray(m, d, o, np.array([cy, sy, 0.0]), gg, 1, -1, gid)
                rec["open_first_slot_ray_m"] = round(float(dist), 3)
                rec["open"] = bool(dist < 0 or dist > 0.4 + 0.05)  # no hit (-1) or a hit past the first board's front (at u = 0)
                tops = []
                for k in range(1, n + 1):
                    q = w((k - 1) * run + run / 2)
                    hit = 3.0 - mujoco.mj_ray(m, d, np.r_[q, 3.0], np.array([0, 0, -1.0]), gg, 1, -1, gid)
                    tops.append((round(hit - k * rise, 3), round(float(c.scan_height(np.array([q[0]]), np.array([q[1]]))[0]) - k * rise, 3)))
                rec["board_top_err_phys_scan"] = tops
                rec["tops"] = all(abs(a) < 0.01 and abs(b) < 0.01 for a, b in tops)
                ok = rec["open"] and rec["tops"]
            else:
                ok = True
            rec["ok"] = bool(ok and rec["solid_seen"] == "ok")
        except Exception as e:
            rec["ok"] = False; rec["error"] = repr(e)[:300]
        bad += not rec["ok"]
        out.append(rec)
        print(json.dumps(rec), flush=True)
json.dump(dict(n=len(out), failed=bad, rows=out), open(sys.argv[1], "w"), indent=1)
print("GATE %s: %d tile-routes, %d failed" % ("PASS" if bad == 0 else "FAIL", len(out), bad))
