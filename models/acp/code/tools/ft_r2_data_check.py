"""s3_ft1 restart (r2) data check on the CPU: loads the new cfg exactly as a rank does (acp/data.py Dataset, writes the contact-label
cache the restart then reuses) and checks what the restart relies on.
    python tools/ft_r2_data_check.py <new cfg> <running cfg> <base goal tiles (v5u)>   -> prints one JSON line, exit 1 on a failed check
Checks: same reference sets as the running cfg; goal clips = base tiles in order, then appended ones (existing clip indices unchanged:
the planner pool archive and the route-adaptive table are keyed by clip index); ext_beam_pile is the last family and has routes at
every level; every wall-station route is a goal clip in its family's pool; every goal clip has a route_seen patch; a draw emulation
(families equal, levels uniform, pool entries uniform, as env.py without the curriculum) samples beam pile and wall-station routes."""
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from acp.data import Dataset  # noqa: E402


def main():
    new_cfg, run_cfg, base_gt = sys.argv[1:4]
    a, b = json.load(open(new_cfg)), json.load(open(run_cfg))
    res, bad = {}, []
    if a["sets"] != b["sets"]:
        bad.append("reference sets differ from the running cfg")
    cache = os.path.join(os.path.dirname(new_cfg), "labels_" + os.path.basename(new_cfg) + ".pt")
    ds = Dataset(new_cfg, "cpu", cache=cache)
    m = ds.motion
    gs = len(ds.cfg["sets"]) - 1                                # the goal set (appended by load_sets)
    names = list(m.names)
    goal_names = [n.split("/", 1)[1] for n in names if n.startswith(f"s{gs}/")]
    base = [t["name"] for t in json.load(open(base_gt))["tiles"]]
    first_goal = next(i for i, n in enumerate(names) if n.startswith(f"s{gs}/"))
    res["reference_clips"] = first_goal
    res["goal_clips"] = len(goal_names)
    if goal_names[:len(base)] != base:
        bad.append("goal clips do not start with the base tiles in order (clip indices would shift)")
    fams = ds.goal_families
    res["families"] = len(fams)
    eb = os.environ.get("EXPECT_BEAM", "1") == "1"; ew = os.environ.get("EXPECT_WST", "1") == "1"
    if eb and fams[-1] != "ext_beam_pile":
        bad.append("ext_beam_pile is not the last family")
    fb = fams.index("ext_beam_pile") if "ext_beam_pile" in fams else -1
    pn = ds.goal_pool_n
    res["beam_pile_pool_per_level"] = pn[fb].tolist() if fb >= 0 else None
    if eb and (fb < 0 or int((pn[fb, :10] == 0).sum())):
        bad.append("beam pile has an empty level pool")
    wst = [i for i, n in enumerate(names) if n.startswith(f"s{gs}/") and n.endswith("_wst")]
    res["wall_station_clips"] = len(wst)
    inpool = torch.zeros(len(names), dtype=torch.bool)
    for f in range(pn.shape[0]):
        for l in range(pn.shape[1]):
            inpool[ds.goal_pool[f, l, :int(pn[f, l])]] = True
    if not bool(inpool[wst].all()):
        bad.append("wall-station clips missing from the pools")
    if not bool(ds.is_goal[wst].all()) or bool((ds.goal_family[wst] < 0).any()):
        bad.append("wall-station clips not goal clips")
    rs = getattr(ds, "route_seen", None)
    po = ds.terrain.patch["of"].cpu() if getattr(ds.terrain, "patch", None) is not None else None
    if po is None:
        bad.append("no route_seen patches (cfg route_seen_maps?)")
    else:
        g_idx = torch.arange(first_goal, first_goal + len(goal_names))
        res["goal_clips_without_patch"] = int((po[g_idx] < 0).sum())
        if res["goal_clips_without_patch"]:
            bad.append("goal clips without a route_seen patch")
    res["route_seen"] = rs
    if os.environ.get("ACP_SEEN_FOOTMAX", "0") == "1":                    # the footprint-max seen copy is loaded and read by seen queries
        res["seen_footmax_copy"] = po is not None and "flat_seen" in ds.terrain.patch
        if not res["seen_footmax_copy"]:
            bad.append("ACP_SEEN_FOOTMAX=1 but no seen copy of the route patches")
    res["goal_T_max_steps"] = int(ds.goal_T.max())
    # draw emulation
    g = torch.Generator().manual_seed(0)
    K = 200000
    f = torch.randint(0, pn.shape[0], (K,), generator=g)
    nl = ds.goal_nlev[f]
    l = (torch.rand(K, generator=g) * nl.float()).long()
    n = pn[f, l]
    ok = n > 0
    f, l, n = f[ok], l[ok], n[ok]
    j = (torch.rand(len(f), generator=g) * n.float()).long()
    c = ds.goal_pool[f, l, j]
    is_w = torch.zeros(len(names), dtype=torch.bool); is_w[wst] = True
    res["draws"] = int(len(c))
    res["draw_share_wall_station"] = round(float(is_w[c].float().mean()), 4)
    res["draw_share_beam_pile"] = round(float((ds.goal_family[c] == fb).float().mean()), 4)
    if (ew and res["draw_share_wall_station"] < 0.02) or (eb and res["draw_share_beam_pile"] < 0.02):
        bad.append("beam pile or wall-station routes are (almost) never drawn")
    # station heading (coordinator / user 2026-12-01: the robot stands squared up to the counter / tall structure; it leaves by an
    # in-place turn away, towards the open side): checked on every drawn wall-station route, independently of tools/wall_stations.py's
    # own bookkeeping: nearest tall box of the tile's storage within 0.35 m, heading to its nearest footprint point within 0.1 rad
    import math
    import numpy as np
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import wall_stations as WS
    gt = json.load(open(a["goal_tiles"]["file"]))
    tby = {t["name"]: t for t in gt["tiles"]}
    drawn = sorted({names[i].split("/", 1)[1] for i in c.tolist() if is_w[i]})
    herr, derr, leave_bad, nleave = [], [], 0, 0
    for nm in drawn:
        t = tby[nm]; r = t["route"]
        W = np.asarray(gt["tile_walls"].get((t.get("info") or {}).get("tile_id"), []), dtype=np.float64).reshape(-1, 10)
        si = t["info"]["wall_station"]["station_index"]; st = r[si]; P = np.array(st[:2])
        fz = st[2]; ext = WS.z_extent(W); tall = W[(W[:, 2] + ext >= fz + WS.TALL_M) & (W[:, 2] - ext <= fz + 0.15)]
        dd = WS.foot_dist(tall, P[None])[:, 0]; j = int(np.argmin(dd)); w = tall[j]; R_ = WS.quat_R(w[6:10])
        lp = R_.T @ np.array([P[0] - w[0], P[1] - w[1], 0.0]); qp = np.clip(lp, -w[3:6], w[3:6]); qp[2] = 0.0
        q = w[:2] + (R_ @ qp)[:2]
        herr.append(abs(math.remainder(st[3] - math.atan2(q[1] - P[1], q[0] - P[0]), 2 * math.pi))); derr.append(float(dd[j]))
        if si + 1 < len(r):
            nleave += 1
            tr, en = r[si + 1], r[si + 2]
            same = abs(tr[0] - st[0]) < 1e-6 and abs(tr[1] - st[1]) < 1e-6 and tr[4] > 0.5
            away = WS.foot_dist(tall, np.array([en[:2]]))[:, 0].min() > dd[j] + 0.1
            leave_bad += int(not (same and away))
    res["drawn_wall_station_routes"] = len(drawn)
    res["station_heading_err_max_rad"] = round(max(herr), 3) if herr else None
    res["station_wall_dist_m"] = [round(min(derr), 3), round(max(derr), 3)] if derr else None
    res["drawn_leaving_by_turn"] = nleave
    res["leaving_not_turn_then_away"] = leave_bad
    if (ew and not herr) or (herr and (max(herr) > 0.1 + 1e-6 or min(derr) < 0.25 - 1e-6 or max(derr) > 0.35 + 1e-6 or leave_bad)):
        bad.append("drawn wall-station routes: heading not squared up to the structure, distance outside 0.25-0.35 m, or no turn-away")
    res["label_cache"] = cache
    res["ok"] = not bad
    res["failed"] = bad
    print(json.dumps(res, default=str))
    sys.exit(0 if not bad else 1)


if __name__ == "__main__":
    main()
