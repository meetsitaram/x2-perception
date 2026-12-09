"""slab19SD trace of ss_eval.py (same set-up; families env SS_FAMS, default garage_down): logs per control step pelvis, yaw, ankle poses,
contacts, planner targets and waypoint index to OUT.npz for the stall analysis (sd_ss_analyze.py). Copy of: Stair-start routes, closed loop on the node's GPU (an eval, not training): a checkpoint's tracker + its own planner (eta 1, planner
contacts only), training env in eval mode (no noise, no randomisation, no reset yaw: the route's spawn pose is the start), paper stage-3
rules on. Every env is fixed to one new route (force_clip). Per route: paper success (final point within 0.5 m / 0.1 m), station held,
fall, timeout, waypoints reached, and on the flight: max |lateral| from the centre line, max |yaw - travel axis|.

    ACP_CODE=<run code dir> <run's ACP_* env> python ss_eval.py CKPT DATA_CFG SS_ROUTES.json OUT.json [PER=24]
"""
import collections
import json
import math
import os
import sys
import time

import torch

CODE = os.environ["ACP_CODE"]
sys.path.insert(0, CODE)
from acp import env as E  # noqa: E402
from acp import planner as P  # noqa: E402
from acp.data import Dataset  # noqa: E402
from acp.train import ActorCritic  # noqa: E402


def main():
    ckpt, cfg, ssf, out = sys.argv[1:5]
    per = int(sys.argv[5]) if len(sys.argv) > 5 else 24
    dev = torch.device(os.environ.get("SS_DEV", "cuda"))                     # slab19SD scoring: SS_DEV=cpu on node acp
    torch.set_num_threads(int(os.environ.get("SS_THREADS", "4")))
    ss = json.load(open(ssf))["tiles"]
    by = collections.defaultdict(list)
    for t in ss:
        by[(t["family"], t["info"]["start_level"])].append(t)
    fams_sel = os.environ.get("SS_FAMS", "garage_down").split(",")
    sel = [t for k in sorted(by) if k[0] in fams_sel for t in by[k][:per]]
    data = Dataset(cfg, dev, cache=os.path.join(os.path.dirname(out), "labels_" + os.path.basename(cfg) + ".pt"))
    idx = {n.split("/", 1)[1]: c for c, n in enumerate(data.motion.names) if "/" in n}
    N = len(sel)
    env = E.AcpEnv(data, N, eval_mode=True, njmax=450, nconmax=int(os.environ.get("ACP_NCONMAX", 64)))
    env.paper_s3 = True
    env.setup_goals(1.0)
    fams = list(data.goal_families)
    env.force_clip = torch.tensor([idx[t["name"]] for t in sel], device=dev)
    env.g_fam = torch.tensor([fams.index(t["family"]) for t in sel], device=dev)
    env.g_level = torch.tensor([t["level"] for t in sel], device=dev)
    ck = torch.load(ckpt, map_location=dev, weights_only=False)
    ac = ActorCritic(env.actor_dim, env.critic_dim, env.NJ).to(dev); ac.load_state_dict(ck["model"]); ac.eval()
    pl = P.build(ck.get("planner_arch", os.environ.get("SS_PLANNER_ARCH", "attn")), 5 * env.PROP).to(dev)
    pl.load_state_dict(ck["planner"]); pl.eval()
    env.planner, env.eta_obs, env.eta_rew = pl, 1.0, 1.0
    env.gen = torch.Generator(device=dev).manual_seed(3) if env.gen.device.type == "cuda" else torch.Generator().manual_seed(3)
    env.reset_all()
    # flight frames per env
    U = torch.tensor([t["info"]["flight"]["u"] for t in sel], device=dev); C = torch.tensor([t["info"]["flight"]["c"] for t in sel], device=dev)
    S0 = torch.tensor([t["info"]["flight"]["s0"] for t in sel], device=dev); S1 = torch.tensor([t["info"]["flight"]["s1"] for t in sel], device=dev)
    HW = torch.tensor([t["info"]["flight"]["hw"] for t in sel], device=dev)
    sgn = torch.tensor([1.0 if t["info"]["ss_dir"] == "up" else -1.0 for t in sel], device=dev)
    Nn = torch.stack((-U[:, 1], U[:, 0]), -1)
    ax = torch.atan2(U[:, 1] * sgn, U[:, 0] * sgn)
    alive = torch.ones(N, dtype=torch.bool, device=dev); fell = torch.zeros_like(alive); tout = torch.zeros_like(alive)
    succ = torch.zeros_like(alive); held = torch.zeros_like(alive)
    wp_max = torch.zeros(N, dtype=torch.long, device=dev)
    lat_max = torch.zeros(N, device=dev); yaw_max = torch.zeros(N, device=dev); onfl = torch.zeros(N, device=dev)
    T = int(data.goal_T[env.force_clip].max()) + 160 if hasattr(data, "goal_T") else E.GOAL_T + 160
    t0 = time.time()
    LOG = {k: [] for k in ("p", "yaw", "P", "R", "c", "plan", "wp", "alive")}
    with torch.no_grad():
        for step in range(T):
            ao, _ = env.observe()
            a = ac.actor(ac.an(ao))
            r, term, timeout, info = env.step(a)
            p = env.qpos[:, :2].float()
            d = p - C
            s, l = (d * U).sum(-1), (d * Nn).sum(-1)
            q = env.qpos[:, 3:7].float()
            yaw = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
            on = alive & (s >= S0 - 0.1) & (s <= S1 + 0.1) & (l.abs() <= HW + 0.3)
            lat_max = torch.where(on, torch.maximum(lat_max, l.abs()), lat_max)
            ye = torch.remainder(yaw - ax + math.pi, 2 * math.pi) - math.pi
            yaw_max = torch.where(on, torch.maximum(yaw_max, ye.abs()), yaw_max)
            onfl += on.float()
            _pts, _v, _Rb, _P9 = env.data.body_points(env.state())
            for k_, v_ in (("p", env.qpos[:, :3]), ("yaw", yaw), ("P", _P9[:, :2]), ("R", _Rb[:, :2]), ("c", env.c_prev[:, :2]),
                           ("plan", env.plan_w[:, :2]), ("wp", env.g_wp), ("alive", alive)):
                LOG[k_].append(v_.detach().float().cpu())
            wp_max = torch.where(alive, torch.maximum(wp_max, env.g_wp), wp_max)
            succ |= alive & env.g_succ
            held |= alive & env.g_reached
            fell |= alive & term
            tout |= alive & timeout & ~term
            alive &= ~(term | timeout)
            if not bool(alive.any()):
                break
    rows, per_route = {}, []
    for i, t in enumerate(sel):
        per_route.append(dict(name=t["name"], family=t["family"], start_level=t["info"]["start_level"], kind=t["info"]["start_kind"],
                              frac=t["info"]["start_frac"], yaw_deg=t["info"]["start_yaw_deg"], success=bool(succ[i]), held=bool(held[i]),
                              fell=bool(fell[i]), timeout=bool(tout[i]), wp=int(wp_max[i]), n_wp=len(t["route"]),
                              flight_lat_max_m=round(float(lat_max[i]), 3), flight_hw=t["info"]["flight"]["hw"],
                              flight_yaw_max_deg=round(math.degrees(float(yaw_max[i])), 1), flight_steps=int(onfl[i])))
    agg = collections.defaultdict(list)
    for r_ in per_route:
        agg[(r_["family"], r_["start_level"])].append(r_)
    for (f, L), R in sorted(agg.items()):
        rows[f"{f} L{L}"] = dict(episodes=len(R), success=sum(r_["success"] for r_ in R), held=sum(r_["held"] for r_ in R),
                                 fell=sum(r_["fell"] for r_ in R), timeout=sum(r_["timeout"] for r_ in R),
                                 lat_max_med=sorted(r_["flight_lat_max_m"] for r_ in R)[len(R) // 2],
                                 yaw_max_med=sorted(r_["flight_yaw_max_deg"] for r_ in R)[len(R) // 2])
    import numpy as np
    np.savez_compressed(out.replace(".json", ".npz"), names=np.array([t["name"] for t in sel]),
                        **{k_: torch.stack(v_).numpy() for k_, v_ in LOG.items()})
    json.dump(dict(checkpoint=ckpt, cfg=cfg, routes=ssf, per=per, steps=step + 1, seconds=round(time.time() - t0, 1), rows=rows,
                   per_route=per_route), open(out, "w"), indent=1)
    for k, v in rows.items():
        print(f"{k:24s} {v}", flush=True)
    print("SS_EVAL_OK", out, flush=True)


if __name__ == "__main__":
    main()
