"""Where do reference episodes of given clip sets end, and why (user, 2026-11-28: "Zero on even the wide stones is suspicious - find
out why and check at what point of the route do they collapse - right at beginning - midway or at the end").

    CUDA_VISIBLE_DEVICES= python tools/ref_set_diag.py CKPT OUT.json SET_PREFIX[,PREFIX...] [N=64] [STEPS=600]

Reference environments only (no goal tiles), clips drawn only from the sets whose pkl name starts with a prefix; the checkpoint's
tracker and planner in the loop with the run's environment variables. Per episode end: the clip, the phase reached (0 start ..
1 end of the clip), and why it ended: finished, term_pos (base > 0.5 m from the reference), term_rot (> 1 rad), fault (simulator),
timeout. Also writes the last 5 s of up to 6 failed walks (qpos) for replay: OUT_walks.npz."""
import collections, json, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from acp.data import Dataset
import acp.env as E
from acp.train import ActorCritic
import acp.planner as P

ckpt, out, prefixes = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
N = int(sys.argv[4]) if len(sys.argv) > 4 else 64
STEPS = int(sys.argv[5]) if len(sys.argv) > 5 else 600
torch.set_num_threads(12); dev = torch.device("cpu")
ck = torch.load(ckpt, map_location=dev, weights_only=False)
cfg = ck["data"]
data = Dataset(cfg, dev, cache=os.path.join(os.path.dirname(cfg), "labels_" + os.path.basename(cfg) + ".pt"))
m = data.motion
sel = torch.tensor([any(p in n for p in prefixes) for n in m.names])
print("clips selected:", int(sel.sum()), flush=True)
data.clip_w = torch.where(sel, data.clip_w, torch.zeros_like(data.clip_w)); data.clip_w = data.clip_w / data.clip_w.sum()
from handover import cpu_physics  # noqa: E402  (the CPU physics patch the per-family check uses)
E.AcpEnv._physics = cpu_physics
env = E.AcpEnv(data, N, seed=5, njmax=int(os.environ.get("NJMAX", "450")), nconmax=64)
env.csi = False; env.paper_s3 = True
env.setup_goals(1e-9)                                              # no goal environments
ac = ActorCritic(ck["actor_dim"], ck["critic_dim"], ck["act_dim"]); ac.load_state_dict(ck["model"]); ac.eval()
pl = P.build(ck.get("planner_arch") or "attn", 5 * 99); pl.load_state_dict(ck["planner"]); pl.eval()
env.planner, env.eta_obs, env.eta_rew = pl, 1.0, 1.0
env.reset_all()
rows, walks = [], []; KEEP = 250; ring = torch.zeros(N, KEEP, env.qpos.shape[1]); rlen = torch.zeros(N, dtype=torch.long)
t0 = time.time()
with torch.no_grad():
    for step in range(STEPS):
        ao, _ = env.observe()
        f = env.f.clone(); clip = m.clip_id[f]
        ph = ((f - m.clip_start[clip]).float() / (m.clip_len[clip] - 1).float().clamp(min=1)).clone()
        ring = torch.roll(ring, -1, 1); ring[:, -1] = env.qpos; rlen = (rlen + 1).clamp(max=KEEP)
        r, term, timeout, info = env.step(ac.actor(ac.an(ao)))
        done = info["done_mask"]
        for i in done.nonzero().flatten().tolist():
            name = m.names[int(clip[i])]
            if bool(info["finished_mask"][i]): why = "finished"
            elif bool(term[i]): why = "term"
            else: why = "timeout_or_fault"
            rows.append(dict(clip=name, phase=round(float(ph[i]), 3), why=why, step=step))
            if why == "term" and int(rlen[i]) >= 20 and len(walks) < 6:
                walks.append(dict(family=name[:40], level=len(walks), kind=why, step=step, qpos=ring[i, KEEP - int(rlen[i]):].clone().numpy(), why=["phase %.2f" % float(ph[i])]))
            rlen[i] = 0
        if step % 100 == 0:
            print("step", step, "episodes", len(rows), "%.0f s" % (time.time() - t0), flush=True)
json.dump(rows, open(out, "w"), indent=0)
np.savez_compressed(out.replace(".json", "_walks.npz"), walks=np.array(walks, dtype=object), joint_names=np.array(list(env.x2.joint_names)))
c = collections.Counter(r["why"] for r in rows); print("ends:", dict(c))
ph = np.array([r["phase"] for r in rows if r["why"] != "finished"])
if len(ph):
    print("failed episodes by phase reached: <0.1 %d | 0.1-0.5 %d | 0.5-0.9 %d | >=0.9 %d" % ((ph < 0.1).sum(), ((ph >= 0.1) & (ph < 0.5)).sum(), ((ph >= 0.5) & (ph < 0.9)).sum(), (ph >= 0.9).sum()))
by = collections.defaultdict(list)
for r in rows: by[r["clip"]].append(r)
for k, v in sorted(by.items())[:20]:
    print("  %-60s %s" % (k[:60], " ".join("%s@%.2f" % (r["why"][:4], r["phase"]) for r in v[:6])))
