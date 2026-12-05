"""Simulator check of ramp-stand stops (eval/tools/build_ramp_stand.py): MuJoCo with the eval's X2 model (eval/x2.py, deploy plant) on
the TRAINING physics of the stop's tile (physics raster as a height field + the tile's solid boxes with their full rotation).
Per sampled stop: (1) rays from above over the 0.2 m arrival disc: slope, uphill direction and largest residual from one plane, against
the builder's numbers (a hidden box or riser shows as a residual); (2) the robot at the stop in the pose the env resets to (default
joint pose, root at floor z + stand_root_h, the stop's heading): deepest contact at the first step; No stand test: 3 s under the plain PD at the default pose
(no policy) fell on 42 of 45 stops AND on flat ground (the control), so it says nothing about slopes and was removed (2026-12-04).
--all: every stop of every new route, rays only (scene without the robot).

    PA_ROBOT_DIR=... python3 eval/tools/simcheck_ramp_stand.py BUILD_DIR OUT.json [N per family, default 9]
"""
import collections, json, math, pathlib, sys
import numpy as np
import mujoco
HERE = pathlib.Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1])); sys.path.insert(0, str(HERE.parent))
import x2 as X2M  # noqa: E402
import solid_course as SC  # noqa: E402
import build_ramp_stand as RS  # noqa: E402

B = pathlib.Path(sys.argv[1]); N = int(sys.argv[3]) if len(sys.argv) > 3 else 9
ALL = "--all" in sys.argv          # every stop of every new route, geometry only (the scene without the robot)
G = json.load(open(B / "goal_tiles_v5zb_app_rs.json"))
Zp = np.load(B / "hmap_ext_v5zb_app_phys_40mm.npz"); P = Zp["grid"]; x0, y0, res = float(Zp["x0"]), float(Zp["y0"]), float(Zp["res"])
rng = np.random.default_rng(7)
new = [t for t in G["tiles"] if (t["info"].get("kind") == "ramp_stand")]
by = collections.defaultdict(list)
for t in new:
    by[(t["family"], t["info"]["rs"]["src_family"])].append(t)
sample = []
for k, ts in sorted(by.items()):
    # spread over facings and types, curb stops and multi-stop routes first
    ts = sorted(ts, key=lambda t: (not t["info"]["rs"]["curb_behind"], t["info"]["rs"]["type"] != "multi_stop", rng.random()))
    seen, pick = collections.Counter(), []
    for t in ts:
        f = t["info"]["rs"]["facing"]
        if seen[f] < math.ceil(N / 4) and len(pick) < N:
            pick.append(t); seen[f] += 1
    sample += pick
out = []
if ALL:
    sample = [dict(t, _stop=s_) for t in new for s_ in t["info"]["rs"]["stops"]]
for t in sample:
    rs = t["info"]["rs"]; s = t.get("_stop") or rs["stops"][0]
    st = next(w for w in t["route"] if w[4] > 0.5 and abs(w[0] - s[0]) < 2e-3 and abs(w[1] - s[1]) < 2e-3)
    sx, sy, sz, hd = st[0], st[1], st[2], st[3]
    i, j = int(round((sx - x0) / res)), int(round((sy - y0) / res)); k = 64
    # the crop is clipped at the raster's edge (2026-12-04: an unclipped slice at the +x edge gave a narrower height field stretched
    # over the full size, and 7 stops on slopes_L9 "failed" on the check's own scene, not on the route)
    ia, ib, ja, jb = max(i - k, 0), min(i + k + 1, P.shape[0]), max(j - k, 0), min(j + k + 1, P.shape[1])
    Z = P[ia:ib, ja:jb].astype(float)
    W = np.asarray(G["tile_walls"].get(t["info"]["tile_id"], []), float).reshape(-1, 10)
    W = W[np.hypot(W[:, 0] - sx, W[:, 1] - sy) < 4.0] if len(W) else W

    def dress(spec):
        if Z.max() > 1e-4:
            hf = spec.add_hfield(name="tile", nrow=Z.shape[1], ncol=Z.shape[0], size=[(Z.shape[0] - 1) * res / 2, (Z.shape[1] - 1) * res / 2, float(Z.max()), 0.05])
            hf.userdata = (Z.T / Z.max()).ravel().tolist()
            spec.worldbody.add_geom(name="tile", type=mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname="tile", pos=[x0 + (ia + ib - 1) / 2 * res - sx, y0 + (ja + jb - 1) / 2 * res - sy, 0.0])
        for n, w in enumerate(W):
            spec.worldbody.add_geom(name="tw_%d" % n, type=mujoco.mjtGeom.mjGEOM_BOX, size=[max(float(v), 0.005) for v in w[3:6]],
                                    pos=[w[0] - sx, w[1] - sy, w[2]], quat=list(w[6:10] / np.linalg.norm(w[6:10])))
        return None
    if ALL:
        sp_ = mujoco.MjSpec(); sp_.worldbody.add_geom(name="terrain", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[20, 20, 0.1]); dress(sp_)
        m = sp_.compile(); d = mujoco.MjData(m)
    else:
        x = X2M.build(app=None, dress=dress)
        m = x.model; d = mujoco.MjData(m)
    if Z.max() > 1e-4:
        hid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_HFIELD, "tile"); a = m.hfield_adr[hid]
        m.hfield_data[a:a + Z.size] = (Z.T / Z.max()).ravel()
    if not ALL:
        q0 = np.asarray(x.plant["default_q"], float)
        gq = np.asarray(G["default_q"], float)
        d.qpos[:3] = [30.0, 30.0, 5.0]; d.qpos[3:7] = [1, 0, 0, 0]
    mujoco.mj_forward(m, d)
    pts, zz = [], []
    gid = np.zeros(1, np.int32)
    for r_, n_ in ((0.0, 1), (0.1, 8), (0.2, 12)):
        for a_ in np.arange(n_) * 2 * math.pi / n_:
            px, py = r_ * math.cos(a_), r_ * math.sin(a_)
            dist = mujoco.mj_ray(m, d, np.array([px, py, 3.0]), np.array([0.0, 0.0, -1.0]), None, 1, -1, gid)
            pts.append((px, py)); zz.append(3.0 - dist)
    A = np.c_[np.array(pts), np.ones(len(pts))]; zz = np.array(zz)
    c, *_ = np.linalg.lstsq(A, zz, rcond=None)
    slope = math.degrees(math.atan(np.hypot(c[0], c[1]))); resid = float(np.abs(A @ c - zz).max())
    up = math.atan2(c[1], c[0])
    rel = RS.wrap(hd - up)                                   # heading against the uphill direction
    if ALL:
        pen = 0.0
    else:
        d.qpos[:3] = [0.0, 0.0, float(c[2]) + G["stand_root_h"] + 0.005]
        d.qpos[3:7] = [math.cos(hd / 2), 0, 0, math.sin(hd / 2)]
        d.qpos[x.qadr] = gq if len(gq) == 31 else q0; d.qvel[:] = 0
        mujoco.mj_forward(m, d)
        pen = min([float(d.contact[n].dist) for n in range(d.ncon)] + [0.0])
    out.append(dict(tile=t["name"], family=t["family"], src=rs["src_family"], type=rs["type"], facing=s[3], slope_builder=round(s[2], 2),
                    slope_sim=round(slope, 2), plane_resid_m=round(resid, 4), z_route=round(sz, 3), z_sim=round(float(c[2]), 3),
                    heading_vs_uphill_deg=round(math.degrees(rel), 1), spawn_deepest_contact_m=round(pen, 4), boxes=int(len(W)),
                    curb_behind=rs["curb_behind"]))
    if not ALL:
        print(json.dumps(out[-1]), flush=True)
want = {"up": 0, "down": 180, "across_l": 90, "across_r": -90}
ok = [o for o in out if abs(o["slope_sim"] - o["slope_builder"]) <= 1.0 and o["plane_resid_m"] <= 0.015 and abs(o["z_sim"] - o["z_route"]) <= 0.02
      and abs(RS.wrap(math.radians(o["heading_vs_uphill_deg"] - want[o["facing"]]))) <= math.radians(12)]
# not in the pass rule: the deepest contact of the flat default pose set on the tilted face (a level sole on a 15 deg face dips
# half a sole length x tan(slope) = 2-4 cm; the env does not reset at a stop, the route's spawn is the source route's)
bad = [o for o in out if o not in ok]
summ = dict(mode="all stops, geometry" if ALL else "sample with the robot placed", n=len(out), geometry_ok=len(ok),
            failed=[(o["tile"], o["slope_builder"], o["slope_sim"], o["plane_resid_m"], o["heading_vs_uphill_deg"], o["facing"]) for o in bad][:40],
            failed_by_family=dict(collections.Counter(o["src"] for o in bad)), max_plane_resid_m=max(o["plane_resid_m"] for o in out),
            spawn_deepest_contact_m=min(o["spawn_deepest_contact_m"] for o in out))
json.dump(dict(summary=summ, rows=out), open(sys.argv[2], "w"), indent=1)
print("SUMMARY", json.dumps(summ)); print("DONE")
