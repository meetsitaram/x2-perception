"""fix31 simulator smoke (CPU MuJoCo, 64 envs, real env.step with the tracker + planner of CKPT; never the GPU), run flags from the
environment (flags_fix31.env):  CUDA_VISIBLE_DEVICES= python -m acp.fix31_sim_smoke CFG CKPT [STEPS] [N_ENVS]
Reports per family group (4x4 = ext_single_beams / ext_beam_fields; stairs up = stairs_up; stairs down = stairs_down; other stairs)
the raw sums of stance_near_face, planned_near_face, liftoff_distance, top_edge, stair_land, desc_land, and the top-landing counts.
Checks (each only when its switch is on): Fix B stair mask = no stance / plan / lift-off shaping on stair-family goal envs; non-stair
crossings counted (app_counts 13-14); Fix A top_edge = one event per edge landing on a top (== pq3 TOP edge count), none on stairs,
G weight -W / dt; stair_land up-only = no pay on stairs_down envs. Reward-hacking: top_edge and stair_land per second for goal envs
that moved (> 0.5 m) vs stayed (< 0.2 m). Pass = "ALL PASS"; one line "SUMMARY {json}" for the logs."""
from __future__ import annotations

import json
import os
import sys

import torch


def main():
    cfg, ckpt = sys.argv[1], sys.argv[2]
    steps = int(sys.argv[3]) if len(sys.argv) > 3 else 600
    from acp import pq3_alt_sim_smoke as S
    from acp import pq3 as PQ3
    env, ac = S.build(cfg, ckpt)
    PQ3.set_it(10 ** 7)
    fails = []

    def check(name, ok, info=""):
        print(("ok   " if ok else "FAIL ") + name + ("  " + str(info) if info != "" else ""), flush=True)
        if not ok:
            fails.append(name)

    z = env.zones
    fams = list(env.data.goal_families)
    STAIRS = ("stairs_up", "stairs_down", "ext_stairs", "ext_real_stairs", "ext_nosed_stairs")
    grp_of = {f: ("4x4" if f in ("ext_single_beams", "ext_beam_fields") else "up" if f == "stairs_up" else "down" if f == "stairs_down"
                  else "stair_other" if f in STAIRS else "other") for f in fams}
    GR = ("4x4", "up", "down", "stair_other", "other")
    gid = torch.tensor([GR.index(grp_of[f]) for f in fams])
    N = env.qpos.shape[0]
    TERMS = ("stance_near_face", "planned_near_face", "liftoff_distance", "face_contact_any_phase", "top_edge", "stair_land", "desc_land", "step_over")
    sums = {t: torch.zeros(len(GR)) for t in TERMS}
    per_env = {t: torch.zeros(N) for t in ("top_edge", "stair_land", "step_over")}
    codes = torch.zeros(len(GR), 6); so_max = 0.0
    top0 = [float(x) for x in PQ3.TOP] if hasattr(PQ3, "TOP") else [0, 0, 0]
    p0 = env.state()[0][:, :2].clone(); path = torch.zeros(N); pprev = p0.clone()
    seen_terms = set()
    with torch.no_grad():
        ao, co = env.observe()
        for t in range(steps):
            a = ac.actor(ac.an(ao))
            env.step(a)
            ao, co = env.observe()
            pn = env.state()[0][:, :2]
            jump = (pn - pprev).norm(dim=-1) > 0.5
            path += torch.where(jump, torch.zeros_like(path), (pn - pprev).norm(dim=-1)); pprev = pn.clone()
            raw = z.app_raw or {}
            seen_terms |= set(raw)
            g = gid[env.g_fam.clamp(max=len(fams) - 1)]
            g = torch.where(env.goal_env, g, torch.full_like(g, GR.index("other")))
            if getattr(z, "pq3_g", None) is not None:
                    for cv in range(1, 6):
                        codes[:, cv].index_add_(0, g, (z.pq3_g == cv).sum(-1).float().cpu())
            if "step_over" in raw:
                so_max = max(so_max, float(raw["step_over"].max()))
            for k in TERMS:
                if k in raw:
                    sums[k].index_add_(0, g, raw[k].float().cpu())
                    if k in per_env:
                        per_env[k] += raw[k].float().cpu()
    top1 = [float(x) for x in PQ3.TOP] if hasattr(PQ3, "TOP") else [0, 0, 0]
    dtop = [b - a for a, b in zip(top0, top1)]
    tab = {k: {GR[i]: round(float(v[i]), 3) for i in range(len(GR))} for k, v in sums.items()}
    for k, v in tab.items():
        print(f"{k:24s} " + "  ".join(f"{g_}={x}" for g_, x in v.items()), flush=True)
    print(f"top landings (face-rule families): stable {dtop[0]:.0f}, edge {dtop[1]:.0f}, graded landings {dtop[2]:.0f}", flush=True)
    DT = 0.02
    G = env.app_w.weights(DT) if getattr(env, "app_w", None) is not None else {}
    stairs_i = [GR.index(x) for x in ("up", "down", "stair_other")]
    if PQ3.STAIR_MASK:
        for k in ("stance_near_face", "planned_near_face", "liftoff_distance"):
            check(f"stair mask: {k} == 0 on stair-family goal envs", sum(tab[k][GR[i]] for i in stairs_i) == 0.0, tab[k])
        check("stair mask: stance_near_face still fires on 4x4 goal envs", tab["stance_near_face"]["4x4"] > 0, tab["stance_near_face"]["4x4"])
        check("stair mask: face contact still charged on stairs (not masked)", "face_contact_any_phase" in seen_terms)
        c = [float(x) for x in z.app_counts]
        check("non-stair crossing counts: 0 < c13 <= c0, c14 <= c13", len(c) == 15 and 0 < c[13] <= c[0] and c[14] <= c[13], [c[0], c[1], c[13], c[14]])
        if len(c) == 15 and c[0] > 0 and c[13] > 0:
            print(f"stance-gap rate: all crossings {c[1] / c[0]:.3f}, non-stair {c[14] / c[13]:.3f} (drives lambda)", flush=True)
    else:
        print(f"(mask off) stance_near_face on stairs: {sum(tab['stance_near_face'][GR[i]] for i in stairs_i):.3f}", flush=True)
    if PQ3.TOP_PEN:
        check("top_edge G weight = -W / dt", abs(G.get("app_top_edge", 0) + PQ3.TOP_PEN_W / DT) < 1e-6, G.get("app_top_edge"))
        te = sum(tab["top_edge"].values())
        check("top_edge events == edge landings on tops counted by the grade (stable landings not charged)", abs(te - dtop[1]) < 1e-6, (te, dtop))
        check("top_edge never on stair-family goal envs", sum(tab["top_edge"][GR[i]] for i in stairs_i) == 0.0, tab["top_edge"])
    if PQ3.STAIR_LAND:
        check("stair_land G weight = +LAND_W / dt", abs(G.get("app_stair_land", 0) - PQ3.LAND_W / DT) < 1e-6, G.get("app_stair_land"))
        if PQ3.LAND_UP_ONLY:
            check("stair_land up-only: no pay on stairs_down goal envs", tab["stair_land"]["down"] == 0.0, tab["stair_land"]["down"])
        s = z.sl_stats.tolist() if getattr(z, "sl_stats", None) is not None else [0, 0, 0, 0]
        print(f"stair_land settled landings (up+down seen) {s[0]:.0f}, still {s[1]:.0f}, paid {s[2]:.0f}, value sum {s[3]:.2f}", flush=True)
    print("grade codes by group (1 bad w0, 2 clean, 3 bad w1, 4 stable top, 5 edge top):", {GR[i]: codes[i, 1:].int().tolist() for i in range(len(GR))}, flush=True)
    if PQ3.TOP_GRADED:
        check("graded top codes 4 / 5 never on stair-family goal envs", float(codes[stairs_i][:, 4:].sum()) == 0.0, codes[stairs_i][:, 4:].tolist())
    if PQ3.SO_ON:
        check("step_over G weight = +W / dt", abs(G.get("app_step_over", 0) - PQ3.SO_W / DT) < 1e-6, G.get("app_step_over"))
        check("step_over never on stair-family goal envs", sum(tab["step_over"][GR[i]] for i in stairs_i) == 0.0, tab["step_over"])
        check("step_over at most 1 per env and step", so_max <= 1.0, so_max)
        ss = z.so_stats.tolist() if getattr(z, "so_stats", None) is not None else [0, 0]
        print(f"step-over: clean step-over landings {ss[0]:.0f}, paid {ss[1]:.0f} (latch)", flush=True)
        check("step_over paid <= clean step-over landings", ss[1] <= ss[0], ss)
    if PQ3.LB_ON and getattr(z, "lb_stats", None) is not None:
        lb = z.lb_stats.cpu()
        print("4x4 crossings / hit share by lift-off bin:", {PQ3.LB_LABELS[i]: (int(lb[0, i]), round(float(lb[1, i] / lb[0, i]), 3) if lb[0, i] > 0 else None) for i in range(lb.shape[1])}, flush=True)
    # reward hacking: per second, goal envs that moved vs stayed
    T = steps * DT
    gm = env.goal_env.cpu()
    g = gid[env.g_fam.clamp(max=len(fams) - 1).cpu()]
    hack = {}
    for nm, k, w, grp in (("top_edge_4x4", "top_edge", -getattr(PQ3, "TOP_PEN_W", 0.0), "4x4"), ("stair_land_up", "stair_land", PQ3.LAND_W, "up"),
                           ("step_over_4x4", "step_over", getattr(PQ3, "SO_W", 0.0), "4x4")):
        m_ = gm & (g == GR.index(grp))
        for lab, sel in (("moved", m_ & (path > 0.5)), ("stayed", m_ & (path < 0.2))):
            n_ = int(sel.sum())
            hack[f"{nm}_{lab}"] = (n_, round(float((per_env[k][sel] * w).sum()) / max(n_, 1) / T, 3))
    print("reward / s by env (n, value):", hack, flush=True)
    if getattr(PQ3, "SO_ON", False):
        check("step_over: 4x4 envs that stayed earn ~0 (< 0.5 / s)", hack["step_over_4x4_stayed"][1] < 0.5, hack["step_over_4x4_stayed"])
    if PQ3.STAIR_LAND:
        check("stair_land: envs that stayed earn ~0 (< 0.5 / s)", hack["stair_land_up_stayed"][1] < 0.5, hack["stair_land_up_stayed"])
    print("SUMMARY " + json.dumps(dict(ckpt=os.path.basename(ckpt), steps=steps, tab=tab, top=dtop, hack=hack)), flush=True)
    print("ALL PASS" if not fails else f"FAILED {len(fails)}: {fails}", flush=True)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
