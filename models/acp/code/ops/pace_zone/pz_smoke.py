"""Sim smoke of ACP_PACE_ZONE / ACP_PACE_OPEN (CPU): share of goal steps in the approach zone against the old 1 m rule, the two terms
per second on goal envs, speed inside / outside, stride after the zone. Usage: python pz_smoke.py CFG CKPT STEPS ENVS"""
import json, sys, torch
from acp import env as E
from acp import pace_zone as PZ
from acp import pq3_alt_sim_smoke as S
from acp import pq3 as PQ3
env, ac = S.build(sys.argv[1], sys.argv[2], N=int(sys.argv[4])); PQ3.set_it(10 ** 7)
ng, pace, opn, pos = 0.0, 0.0, 0.0, 0.0
with torch.no_grad():
    ao, co = env.observe()
    for t in range(int(sys.argv[3])):
        env.step(ac.actor(ac.an(ao))); ao, co = env.observe()
        tg = env.tg_last or {}; gm = env.goal_env
        if "app_pace_near_obstacle" not in tg: continue
        ng += float(gm.sum())
        pace += float((E.G["app_pace_near_obstacle"] * tg["app_pace_near_obstacle"])[gm].sum())
        if "app_pace_open" in tg:
            opn += float((E.G["app_pace_open"] * tg["app_pace_open"])[gm].sum())
        pos += float(sum((E.G[k] * x).clamp(min=0) for k, x in tg.items() if torch.is_tensor(x) and x.dim() == 1 and E.G.get(k, 0) != 0)[gm].sum())
pz = getattr(env.zones, "pz", None)
assert pz is not None, "pace zone tracker not built (flags off?)"
row = PZ.log_row([float(x) for x in pz.c])
m = max(ng, 1.0)
r = dict(ckpt=sys.argv[2].split("/")[-1], steps=int(sys.argv[3]), envs=int(sys.argv[4]), flags=[PZ.ZONE, PZ.OPEN], R_ZONE=PZ.R_ZONE, W_OPEN=PZ.W_OPEN,
         pace_per_s=round(pace / m, 3), open_per_s=round(opn / m, 3), positive_goal_reward_per_s=round(pos / m, 2),
         open_share_of_goal_reward=round(opn / max(pos, 1e-9), 4), log=row)
zs, on = row.get("pace_zone/zone_share", 1.0), row.get("pace_zone/old_near_share", 0.0)
# zone share: at most a quarter of goal steps and clearly below the old rule's own share in the same rollout
ok = zs < 0.7 * on and zs <= 0.25 and (pace < 0 or not PZ.ZONE) and (opn > 0 or not PZ.OPEN) and row.get("pace_zone/goal_steps", 0) > 0
print("SUMMARY " + json.dumps(r)); print("ALL PASS" if ok else "FAILED 1"); sys.exit(0 if ok else 1)
