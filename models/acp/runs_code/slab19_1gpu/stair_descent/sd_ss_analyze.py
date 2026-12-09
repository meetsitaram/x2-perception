"""slab19SD: stall analysis of an ss_trace.py run (stair-start routes) with the training terms of acp/stair_descent.py (CPU).
Per episode: the flight from the training code (stair_align.tile_flights on the cfg's scan + the tile), then every control step the edge
timer (stair_descent.Stall, intent down = alive, pelvis in the flight zone, above the flight's bottom nose) and every landing (contact
rising edge, judged one step later) the support terms. Intent: stair_descent.intent with the route direction to the env's current
waypoint and the station gate (as env.py). Refusal diagnostics: first step down (a sole on a lower tread), time with the
leading toe within 1.0 / 0.4 m of the top nose before it, foot lifts in that time (stepping in place), the planner's targets: the
smallest toe distance to the nose at which a target past the nose was first planned.
    python sd_ss_analyze.py SD_CODE DATA_CFG TRACE.npz SS_ROUTES.json OUT.json   (env: ACP_SD_* as training; W_STALL etc.)"""
import collections
import json
import os
import sys

import numpy as np

code, cfgf, trf, ssf, out = sys.argv[1:6]
os.environ.setdefault("ACP_STAIR_ALIGN", "1"); os.environ.setdefault("ACP_SD_SUP", "1"); os.environ.setdefault("ACP_SD_STALL", "1")
sys.path.insert(0, code)
import torch  # noqa: E402
from acp import stair_align as SA  # noqa: E402
from acp import stair_descent as SD  # noqa: E402

cfg = json.load(open(cfgf))
gt = json.load(open(cfg["goal_tiles"]["file"]))
walls = gt.get("tile_walls") or {}
h0 = SA.Scan(cfg["hmap"] if os.path.isabs(cfg["hmap"]) else os.path.join(cfg["dir"], cfg["hmap"]))
ss = {t["name"]: t for t in json.load(open(ssf))["tiles"]}
Z = np.load(trf)
names = [str(x) for x in Z["names"]]
N = len(names); T = Z["p"].shape[0]
NF, MAXN = SA.NF, SA.MAXN
sa = type("SAt", (), {})()
sa.on = torch.zeros(N, NF, dtype=torch.bool); sa.u = torch.zeros(N, NF, 2); sa.c = torch.zeros(N, NF, 2)
sa.s0 = torch.zeros(N, NF); sa.s1 = torch.zeros(N, NF); sa.hw = torch.ones(N, NF)
sa.nos = torch.full((N, NF, MAXN), 1e9); sa.tops = torch.zeros(N, NF, MAXN); sa.sk = torch.zeros(N, dtype=torch.long)
for i, nm in enumerate(names):
    t = ss[nm]
    fl = SA.tile_flights(h0, t, walls.get((t.get("info") or {}).get("tile_id")))
    for k, f in enumerate(fl[:NF]):
        sa.on[i, k] = True; sa.u[i, k] = torch.tensor(f["u"]); sa.c[i, k] = torch.tensor(f["c"])
        sa.s0[i, k], sa.s1[i, k], sa.hw[i, k] = f["s0"], f["s1"], f["hw"]
        o = np.argsort(f["noses"])[:MAXN]
        sa.nos[i, k, :len(o)] = torch.tensor([f["noses"][j] for j in o]); sa.tops[i, k, :len(o)] = torch.tensor([f["tops"][j] for j in o])
cid = torch.arange(N)
K_ = max(len(ss[nm]["route"]) for nm in names)
RW = torch.zeros(N, K_, 5)
for i, nm in enumerate(names):
    r_ = torch.tensor([w[:5] for w in ss[nm]["route"]]); RW[i, :len(r_)] = r_
NW = torch.tensor([len(ss[nm]["route"]) for nm in names])
wpi = torch.tensor(Z["wp"]).long()
p = torch.tensor(Z["p"]); P = torch.tensor(Z["P"]); R = torch.tensor(Z["R"]); C = torch.tensor(Z["c"]) > 0.5
plan = torch.tensor(Z["plan"]); alive = torch.tensor(Z["alive"]) > 0.5
stl = SD.Stall(N, "cpu")
st_cost = torch.zeros(N); tmax = torch.zeros(N); edge10 = torch.zeros(N); edge04 = torch.zeros(N); lifts = torch.zeros(N)
first_down = torch.full((N,), -1.0); plan_past_at = torch.full((N,), 9.0); lead_min = torch.full((N,), 9.0)
sup_o = torch.zeros(N); sup_s = torch.zeros(N); nland = torch.zeros(N); lead_at_end = torch.full((N,), 9.0)
cprev = C[0].clone()
for t in range(T):
    pxy = p[t, :, :2]
    d = pxy[:, None, :] - sa.c
    s_ = (d * sa.u).sum(-1); l_ = d[..., 1] * sa.u[..., 0] - d[..., 0] * sa.u[..., 1]
    w_ = RW[cid, wpi[t].clamp(max=K_ - 1)]                                          # the env's current waypoint (x, y, z, heading, station)
    ivec = w_[:, :2] - pxy
    gate = alive[t] & ~((w_[:, 4] > 0.5) & (ivec.norm(dim=-1) < 0.2))                # env: not inside a station's arrival disc
    dn, k = SD.intent(sa, cid, pxy, ivec, gate)                                         # the training rule (acp/stair_descent.intent)
    o = stl.step(sa, cid, P[t], R[t], pxy, dn, k)
    st_cost += o["sd_stall"] * SD.DT; tmax = torch.maximum(tmax, stl.t)
    # leading toe to the top nose of flight k, foot heights vs the top level
    W_ = P[t][:, :, None, :] + torch.einsum("nfij,kj->nfki", R[t], SD.sole_grid("cpu"))
    u = sa.u[cid, k]; c = sa.c[cid, k]; nos = sa.nos[cid, k]; tops = sa.tops[cid, k]
    nv = (nos < 1e8).long().sum(-1); i1 = (nv - 1).clamp(min=0)[:, None]
    s1 = nos.gather(1, i1).squeeze(1); z1 = tops.gather(1, i1).squeeze(1)
    sw = ((W_[..., :2] - c[:, None, None, :]) * u[:, None, None, :]).sum(-1)
    lead = (sw.min(-1).values - s1[:, None]).min(-1).values
    zb = W_[..., 2].min(-1).values
    below = ((zb < z1[:, None] - SD.DOWN_TOL) & (sw.max(-1).values <= s1[:, None] + 0.02)).any(-1) & alive[t]
    pre = alive[t] & (first_down < 0)
    first_down = torch.where(pre & below, torch.full_like(first_down, t * SD.DT), first_down)
    pre = pre & ~below
    edge10 += (pre & dn & (lead <= 1.0)).float() * SD.DT; edge04 += (pre & dn & (lead <= 0.4)).float() * SD.DT
    lift = cprev & ~C[t]
    lifts += (pre & dn & (lead <= 0.4))[:, None].float().mul(lift.float()).sum(-1)
    lead_min = torch.where(pre, torch.minimum(lead_min, lead), lead_min)
    sp = ((plan[t, :, :, :2] - c[:, None, :]) * u[:, None, :]).sum(-1)         # planned targets along the axis
    past = (sp < s1[:, None] - 0.05).any(-1) & pre & dn
    plan_past_at = torch.where(past & (plan_past_at > 8), lead, plan_past_at)
    lead_at_end = torch.where(alive[t], lead, lead_at_end)
    # landings
    td = ~cprev & C[t] & alive[t][:, None] & dn[:, None]
    if t + 1 < T and bool(td.any()):
        e_, f_ = td.nonzero(as_tuple=True)
        ov, sh, okj, top, _k, dep = SD.judge(sa, P[t + 1, e_, f_], R[t + 1, e_, f_], cid[e_])
        sup_o.index_add_(0, e_, SD.over_cost(ov, dep) * okj.float()); sup_s.index_add_(0, e_, SD.share_cost(sh) * okj.float())
        nland.index_add_(0, e_, okj.float())
    cprev = C[t].clone()
rows = collections.defaultdict(list); per = []
for i, nm in enumerate(names):
    inf = ss[nm]["info"]
    r = dict(name=nm, family=ss[nm]["family"], level=inf["start_level"], kind=inf["start_kind"], frac=inf["start_frac"], yaw=inf["start_yaw_deg"],
             start_d=inf.get("start_d_m"), descended=bool(first_down[i] >= 0), t_first_down=round(float(first_down[i]), 2),
             edge10_s=round(float(edge10[i]), 2), edge04_s=round(float(edge04[i]), 2), lifts_at_edge=int(lifts[i]),
             lead_min_m=round(float(lead_min[i]), 3), plan_past_at_lead_m=round(float(plan_past_at[i]), 3),
             timer_max_s=round(float(tmax[i]), 2), stall_cost=round(float(st_cost[i]) * SD.W_STALL, 1),
             support_cost=round(float(sup_o[i] * SD.W_OVER + sup_s[i] * SD.W_SHARE), 1), landings=int(nland[i]),
             lead_at_end_m=round(float(lead_at_end[i]), 3), lat_start=None)
    per.append(r); rows[(r["family"], r["level"], r["kind"])].append(r)
print("T0 %.1f T1 %.1f EDGE_M %.2f W_STALL %.0f | W_OVER %.0f W_SHARE %.0f" % (SD.T0, SD.T1, SD.EDGE_M, SD.W_STALL, SD.W_OVER, SD.W_SHARE))
print("| family | level | start | eps | never stepped down | edge time (toe <= 1.0 m) p50 / max s | toe <= 0.4 m s p50 | lifts at the edge p50 | "
      "closest toe to the nose p50 m | first target past the nose planned at toe p50 m | timer max p50 s | stall cost / ep: refused / descended | support cost / ep |")
print("|" + "---|" * 13)
for (fm, L, kd), R_ in sorted(rows.items()):
    ref = [r for r in R_ if not r["descended"]]; dsc = [r for r in R_ if r["descended"]]
    md = lambda v: float(np.median(v)) if len(v) else float("nan")  # noqa: E731
    pp = [r["plan_past_at_lead_m"] for r in R_ if r["plan_past_at_lead_m"] < 8]
    print("| %s | %d | %s | %d | %d | %.1f / %.1f | %.1f | %.0f | %.2f | %.2f (%d eps) | %.1f | %.0f / %.0f | %.0f |" % (
        fm, L, kd, len(R_), len(ref), md([r["edge10_s"] for r in R_]), max(r["edge10_s"] for r in R_), md([r["edge04_s"] for r in R_]),
        md([r["lifts_at_edge"] for r in R_]), md([r["lead_min_m"] for r in R_]), md(pp), len(pp), md([r["timer_max_s"] for r in R_]),
        md([r["stall_cost"] for r in ref]), md([r["stall_cost"] for r in dsc]), md([r["support_cost"] for r in R_])))
json.dump(per, open(out, "w"), indent=1)
print("SD_SS_ANALYZE_OK", out)
