"""Where do the simulator faults of a stage-3 run come from? (user, 2026-11-27: "simulator faults - check if this has to go with
loose parts that can move on robot bumps"). A measurement only, on the CPU (does not touch the training GPU):
goal environments only, PER robots for each goal family at levels spread over 0-9, the checkpoint's tracker and planner in the
loop with training randomisation on (the same environment variables as the run), STEPS control steps with automatic resets.
Per family: episodes ended, share ended by a simulator fault (by the detector's reason), falls, successes; and for each fault the
height of the raster under the robot and the tallest raster cell within 0.5 m (a wall / rail / post written into the raster).

    CUDA_VISIBLE_DEVICES= NJMAX=450 <run's ACP_* env> python tools/fault_by_family.py CKPT OUT.json [PER=8] [STEPS=900]
"""
import collections
import json
import sys
import time

import torch

sys.path.insert(0, "/mnt/filesystem-g4/tracks/acp/code")
sys.path.insert(0, "/mnt/filesystem-g4/tracks/acp/code/tools")
from acp import env as E  # noqa: E402
from acp import planner as P  # noqa: E402
from acp.data import Dataset  # noqa: E402
from acp.train import ActorCritic  # noqa: E402
from handover import cpu_physics  # noqa: E402


def main():
    ckpt, out = sys.argv[1:3]
    per = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    steps = int(sys.argv[4]) if len(sys.argv) > 4 else 900
    torch.set_num_threads(12)
    dev = torch.device("cpu")
    ck = torch.load(ckpt, map_location=dev, weights_only=False)
    cfg = ck["data"]
    import os
    data = Dataset(cfg, dev, cache=os.path.join(os.path.dirname(cfg), "labels_" + os.path.basename(cfg) + ".pt"))
    fams = list(data.goal_families); F = len(fams); N = per * F
    E.AcpEnv._physics = cpu_physics
    njmax = int(os.environ.get("NJMAX", "450"))                 # the run's own limit (supervise.sh NJMAX, default 450); the first measurement
    env = E.AcpEnv(data, N, seed=3, njmax=njmax, nconmax=int(os.environ.get("NCONMAX", "64")))   # 64 = the trainer's default                # used the class default 300 and overflowed ("nefc overflow")
    print("njmax", njmax, flush=True)
    env.csi = False; env.paper_s3 = True
    env.setup_goals(1.0)
    top = (data.goal_nlev[env.g_fam] - 1) if hasattr(data, "goal_nlev") else torch.full_like(env.g_fam, 9)   # 9, stepping stones 19
    env.g_level = torch.minimum(torch.arange(N, device=env.g_fam.device) // F * top // max(per - 1, 1), top)
    if os.environ.get('FBF_LEVEL'):                                # every robot at one level (diagnosis of one rung)
        env.g_level = torch.minimum(torch.full_like(env.g_level, int(os.environ['FBF_LEVEL'])), top)
    FBF_FAM = os.environ.get('FBF_ROUTES', ''); routes = collections.defaultdict(lambda: collections.Counter()); wp_at = collections.defaultdict(list)      # robot k of a family at level top k / (per - 1)
    ac = ActorCritic(ck["actor_dim"], ck["critic_dim"], ck["act_dim"]); ac.load_state_dict(ck["model"]); ac.eval()
    pl = P.build(ck.get("planner_arch") or "attn", 5 * 99); pl.load_state_dict(ck["planner"]); pl.eval()
    env.planner, env.eta_obs, env.eta_rew = pl, 1.0, 1.0
    cap = {}
    orig = env.fault_det.update

    import mujoco
    import warp as wp
    m_host = env.x2.model
    gname = lambda g: (mujoco.mj_id2name(m_host, mujoco.mjtObj.mjOBJ_GEOM, g) or "geom%d(%s)" % (g, m_host.body(m_host.geom_bodyid[g]).name))
    cap["pair"] = {}

    def upd(*a, **k):
        bad, why = orig(*a, **k); cap["bad"], cap["why"] = bad.clone(), {n: x.clone() for n, x in why.items()}
        # which geom pair made a depth fault (2026-11-28: real stairs 78 % after the solid-box import; docs/TROUBLESHOOTING_SIM.md)
        cap["pair"] = {}
        if "depth" in why and bool(why["depth"].any()):
            T_ = wp.to_torch; n = min(int(T_(env.dd.nacon)[0]), T_(env.dd.contact.dist).shape[0])
            if n:
                dist, wid, geo = T_(env.dd.contact.dist)[:n], T_(env.dd.contact.worldid)[:n].long(), T_(env.dd.contact.geom)[:n]
                for i in why["depth"].nonzero().flatten().tolist():
                    sel = (wid == i).nonzero().flatten()
                    if len(sel):
                        j = sel[dist[sel].argmin()]
                        g1, g2 = int(geo[j, 0]), int(geo[j, 1])
                        cap["pair"][i] = "%s | %s %.0f mm" % (gname(g1), gname(g2), -1000 * float(dist[j]))
        return bad, why
    env.fault_det.update = upd
    env.reset_all(); env.fault_det.reset(torch.arange(N))
    grid = env.terrain.raster["t"]; x0, y0, res = (env.terrain.raster[k] for k in ("x0", "y0", "res"))
    S = collections.defaultdict(lambda: collections.Counter()); near = collections.defaultdict(list)
    pairs = collections.defaultdict(list)                             # family -> "geom | geom depth" of each depth fault
    KEEP = 250                                                        # the last 5 s of every robot, to replay the walks that ended in a fault
    ring = torch.zeros(N, KEEP, env.qpos.shape[1]); rlen = torch.zeros(N, dtype=torch.long); walks = []
    t0 = time.time()
    with torch.no_grad():
        for step in range(steps):
            ao, _ = env.observe()
            fam = env.g_fam.clone(); lvl = env.g_level.clone(); p = env.qpos[:, :3].clone()
            clip0 = env.motion.clip_id[env.f].clone(); wp0 = env.g_wp.clone(); st0 = env.ep_step.clone()
            ring = torch.roll(ring, -1, 1); ring[:, -1] = env.qpos; rlen = (rlen + 1).clamp(max=KEEP)
            r, term, timeout, info = env.step(ac.actor(ac.an(ao)))
            bad = cap["bad"]; done = info["done_mask"]
            for i in done.nonzero().flatten().tolist():
                c = S[fams[int(fam[i])]]
                if FBF_FAM and fams[int(fam[i])] == FBF_FAM:      # per route of one family: outcome, waypoint reached, time
                    nm = env.motion.names[int(clip0[i])]; out_ = 'fault' if bool(bad[i]) else ('fall' if bool(term[i]) else ('success' if bool(info['finished_mask'][i]) else 'timeout'))
                    routes[nm][out_] += 1; wp_at[nm].append((out_, int(wp0[i]), int(env.data.goal_n[int(clip0[i])]), round(float(st0[i]) * 0.02, 1)))
                c["episodes"] += 1; c["episodes_L%d" % (int(lvl[i]) // 4 * 4)] += 1
                if bool(bad[i]) or bool(term[i]):
                    kind = "fault" if bool(bad[i]) else "fall"
                    if sum(1 for w in walks if w["family"] == fams[int(fam[i])] and w["kind"] == kind) < 3:
                        walks.append(dict(family=fams[int(fam[i])], level=int(lvl[i]), kind=kind, step=int(step), qpos=ring[i, KEEP - int(rlen[i]):].clone().numpy(),
                                          why=[n for n, x in cap["why"].items() if bool(x[i])]))
                if bool(done[i]):
                    rlen[i] = 0
                if bool(bad[i]):
                    c["fault"] += 1; c["fault_L%d" % (int(lvl[i]) // 4 * 4)] += 1
                    for n, x in cap["why"].items():
                        if bool(x[i]): c["why:" + n] += 1
                    if i in cap["pair"]:
                        pairs[fams[int(fam[i])]].append(cap["pair"][i])
                    ii, jj = int((float(p[i, 0]) - x0) / res), int((float(p[i, 1]) - y0) / res)
                    sub = grid[max(ii - 12, 0):ii + 13, max(jj - 12, 0):jj + 13]
                    near[fams[int(fam[i])]].append((round(float(grid[min(max(ii, 0), grid.shape[0] - 1), min(max(jj, 0), grid.shape[1] - 1)]), 2), round(float(sub.max()) if sub.numel() else 0.0, 2), int(step)))
                elif bool(term[i]):
                    c["fall"] += 1
                elif bool(info["finished_mask"][i]):
                    c["success"] += 1
                else:
                    c["timeout"] += 1
            if step % 100 == 0:
                print("step", step, "faults", sum(c["fault"] for c in S.values()), "episodes", sum(c["episodes"] for c in S.values()), "%.0f s" % (time.time() - t0), flush=True)
    rep = {f: dict(S[f], tall_within_0p5m=sum(1 for a, b, _ in near[f] if b > 0.6), faults_listed=near[f][:12], depth_pairs=pairs[f][:20]) for f in fams}
    if FBF_FAM:
        for nm in sorted(routes):
            print('ROUTE %-52s %s | %s' % (nm[-52:], dict(routes[nm]), ' '.join('%s@wp%d/%d,%.0fs' % (o[:4], w, n_, t_) for o, w, n_, t_ in wp_at[nm][:5])), flush=True)
    json.dump(dict(checkpoint=ckpt, iteration=int(ck["it"]), per=per, steps=steps, families=rep), open(out, "w"), indent=1)
    import numpy as np
    np.savez_compressed(out.replace(".json", "_walks.npz"), walks=np.array(walks, dtype=object), joint_names=np.array(list(env.x2.joint_names)))
    print("%-22s %5s %6s %6s %5s %5s  %s" % ("family", "ends", "fault%", "tall", "fall", "succ", "reasons"))
    for f in fams:
        c = S[f]; e = max(c["episodes"], 1)
        print("%-22s %5d %5.0f%% %6d %5d %5d  %s" % (f, c["episodes"], 100 * c["fault"] / e, rep[f]["tall_within_0p5m"], c["fall"], c["success"], {k[4:]: v for k, v in c.items() if k.startswith("why:")}))


if __name__ == "__main__":
    main()
