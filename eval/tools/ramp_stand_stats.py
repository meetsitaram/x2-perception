"""Numbers for the ramp-stand goal file: (1) every new route against the eval/check_routes step rule on its own tile's surface (largest
raster step per leg at the centre line and both foot lanes <= 0.25 m) and each waypoint's z against that surface; (2) the share of
goal-route station time on 5-15.5 deg slopes for a family-weight string, before and after; (3) the share of goal envs on ramp-stand
routes; (4) the part of the ext_slopes route length on such slopes (where a gamepad-route stop can fall).
    python3 eval/tools/ramp_stand_stats.py BUILD_DIR OUT.json"""
import collections, json, math, pathlib, sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import build_ramp_stand as RS
B = pathlib.Path(sys.argv[1])
G = json.load(open(B / "goal_tiles_v5zb_app_rs.json")); rep = json.load(open(B / "ramp_stand_report.json"))
R = RS.Rast(B / "hmap_ext_v5zb_app_phys_40mm.npz", B / "hmap_ext_v5zb_app_40mm.npz")
new = [t for t in G["tiles"] if t["info"].get("kind") == "ramp_stand"]
bad, worst, zerr, last = [], 0.0, 0.0, None
for t in sorted(new, key=lambda t_: t_["info"]["tile_id"]):
    tid = t["info"]["tile_id"]
    if tid != last:
        R.use_tile(G["tile_walls"].get(tid), overlay=not t["family"].startswith("ext_app")); last = tid
    pts = [t["spawn"][:2]] + [w[:2] for w in t["route"]]
    for a, b in zip(pts[:-1], pts[1:]):
        L = math.dist(a, b)
        if L < 1e-6:
            continue
        n = max(2, int(L / 0.02) + 1); c = np.array(a) + (np.array(b) - np.array(a)) * np.linspace(0, 1, n)[:, None]
        u = (np.array(b) - np.array(a)) / L; nr = np.array([-u[1], u[0]])
        st = max(float(np.abs(np.diff(R.zp(c[:, 0] + nr[0] * o, c[:, 1] + nr[1] * o))).max()) for o in (0.0, -0.1, 0.1))
        worst = max(worst, st)
        if st > 0.25:
            bad.append((t["name"], round(st, 3))); break
    if not t["family"].startswith("ext_app"):
        zerr = max(zerr, max(abs(w[2] - float(R.zp(w[0], w[1]))) for w in t["route"][-1:]))
ft = rep["family_time"]
def share(W):
    num = sum(w * ft[f]["slope_s"] / ft[f]["routes"] for f, w in W.items()); den = sum(w * ft[f]["station_s"] / ft[f]["routes"] for f, w in W.items())
    return num / den
def share_before(W):
    num = sum(w * ft[f]["before_slope_s"] / max(1, sum(t["family"] == f and t["info"].get("kind") != "ramp_stand" for t in G["tiles"])) for f, w in W.items())
    den = sum(w * ft[f]["before_station_s"] / max(1, sum(t["family"] == f and t["info"].get("kind") != "ramp_stand" for t in G["tiles"])) for f, w in W.items())
    return num / den
old = [f for f in G["families"] if not f.startswith("ext_rs_")]
W0 = {f: (8 if f.startswith("ext_app") else 2) for f in old}
n_rs = collections.Counter(t["family"] for t in new); n_all = collections.Counter(t["family"] for t in G["tiles"])
out = dict(new_routes=len(new), routes_over_step_rule=bad, worst_leg_step_m=round(worst, 3), final_wp_z_err_m=round(zerr, 4),
           station_time_share_on_slopes=dict(before_main_weights=round(share_before(W0), 4)), goal_env_share_ramp_stand={})
for k in (1, 2, 3):
    W = dict(W0, ext_rs_slopes=k, ext_rs_wedges=k)
    tot = sum(W.values())
    out["station_time_share_on_slopes"]["after_rs_weight_%d" % k] = round(share(W), 4)
    out["goal_env_share_ramp_stand"]["rs_weight_%d" % k] = round(sum(W[f] / tot * (1.0 if f.startswith("ext_rs_") else n_rs[f] / n_all[f]) for f in W), 4)
    out.setdefault("fam_w", {})["rs_weight_%d" % k] = ",".join("%s:%d" % (f, W[f]) for f in G["families"])
# gamepad routes: where a stop phase can fall on ext_slopes (uniform along the route)
R.use_tile(None); on = tot_ = 0; last = None
for t in sorted((t for t in G["tiles"] if t["family"] == "ext_slopes"), key=lambda t_: t_["info"]["tile_id"]):
    if t["info"]["tile_id"] != last:
        R.use_tile(G["tile_walls"].get(t["info"]["tile_id"])); last = t["info"]["tile_id"]
    for k_, x, y in RS.dense([t["spawn"][:2]] + [w[:2] for w in t["route"]], 0.25):
        f = R.fit(x, y, 0.2); tot_ += 1; on += bool(f and RS.LO <= f["slope"] <= RS.HI and f["res_p"] <= RS.RES_MAX)
out["ext_slopes_route_length_on_slope_share"] = round(on / tot_, 4)
json.dump(out, open(sys.argv[2], "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "fam_w"}, indent=0)); print("DONE")
