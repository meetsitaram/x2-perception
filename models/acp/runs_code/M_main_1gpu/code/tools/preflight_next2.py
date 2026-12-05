"""Preflight of next2 (= preflight_next1 + walk-quality switches 5-7: walking speed shares, torso tilt / rate / sway, stable_walk,
reward per s after the goal stand cap). Preflight of the next-run terms (2026-11-30 late; acp/next_terms.py): the release pair in the loop, goal environments only, PER
robots per goal family spread over the levels, STEPS control steps with automatic resets, the run's ACP_* switches from the
environment. Per family and goal term: share of goal steps on which the term is non-zero, mean raw value when non-zero, and the
weighted reward per second of goal time (G weight x raw, averaged over all goal steps of that family). Prints the family pattern
shares of a training env (ACP_GOAL_FAM_W) first. Writes OUT.json; the table goes to stdout.

    <run's ACP_* env> python tools/preflight_next1.py CKPT DATA_CFG OUT.json [PER=16] [STEPS=750]
"""
import collections
import json
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from acp import env as E  # noqa: E402
from acp import planner as P  # noqa: E402
from acp.data import Dataset  # noqa: E402
from acp.train import ActorCritic  # noqa: E402

WATCH = ("stable_walk", "dbg_s_walk", "turn_head", "turn_prog", "turn_alt", "turn_inner", "turn_lead", "move2goal", "standatgoal", "app_stance_near_face",
         "app_face_contact_any_phase", "app_liftoff_distance", "app_clearance", "app_pace_near_obstacle", "app_stall", "app_in_place",
         "app_desc_land", "app_desc_support", "app_desc_nosing")


def main():
    ckpt, cfg, out = sys.argv[1:4]
    per = int(sys.argv[4]) if len(sys.argv) > 4 else 16
    steps = int(sys.argv[5]) if len(sys.argv) > 5 else 750
    dev = torch.device("cuda")
    ck = torch.load(ckpt, map_location=dev, weights_only=False)
    data = Dataset(cfg, dev, cache=os.path.join(os.path.dirname(cfg), "labels_" + os.path.basename(cfg) + ".pt"))
    fams = list(data.goal_families); F = len(fams); N = per * F
    env = E.AcpEnv(data, N, seed=5, njmax=int(os.environ.get("NJMAX", "450")), nconmax=int(os.environ.get("NCONMAX", "64")))
    env.csi = False; env.paper_s3 = True
    env.setup_goals(1.0)
    pat = collections.Counter(int(x) for x in env.g_fam.tolist())
    print("family shares of goal envs (ACP_GOAL_FAM_W=%r):" % os.environ.get("ACP_GOAL_FAM_W", ""),
          " ".join("%s %.1f%%" % (fams[k], 100 * v / N) for k, v in sorted(pat.items())), flush=True)
    top = data.goal_nlev[env.g_fam] - 1
    env.g_level = torch.minimum(torch.arange(N, device=dev) // F * top // max(per - 1, 1), top)
    ac = ActorCritic(ck["actor_dim"], ck["critic_dim"], ck["act_dim"]).to(dev); ac.load_state_dict(ck["model"]); ac.eval()
    pl = P.build(ck.get("planner_arch") or "attn", 5 * 99).to(dev); pl.load_state_dict(ck["planner"]); pl.eval()
    env.planner, env.eta_obs, env.eta_rew = pl, 1.0, 1.0
    env.reset_all(); env.fault_det.reset(torch.arange(N, device=dev))
    if getattr(env, "zones", None) is not None:
        env.zones.d_dbg = []; env.zones.d_prof = []                  # descent landings: heel gap, support, family, drop; profiles
    nz = torch.zeros(F, len(WATCH), device=dev); sm = torch.zeros(F, len(WATCH), device=dev); wsum = torch.zeros(F, len(WATCH), device=dev)
    gsteps = torch.zeros(F, device=dev); ends = collections.Counter(); falls = collections.Counter(); succ = collections.Counter()
    t0 = time.time()
    WQ = collections.defaultdict(list)                                # walking-step samples (subsampled) for the walk-quality table
    cap_r = [0.0, 0.0, 0.0, 0.0]                                      # reward sum / steps at the final goal: paying, capped
    with torch.no_grad():
        for step in range(steps):
            ao, _ = env.observe()
            fam = env.g_fam.clone()
            r, term, timeout, info = env.step(ac.actor(ac.an(ao)))
            tg = getattr(env, "tg_last", {})
            wq = getattr(env, "wq_last", None)
            if wq is not None and step % 5 == 0:
                wk = wq[6]
                for name, x in zip(("speed", "v_to", "roll", "pitch", "rate", "vlat"), wq[:6]):
                    WQ[name].append(x[wk].float().cpu())
                WQ["sw"].append(tg.get("stable_walk", tg.get("dbg_s_walk"))[wk].float().cpu()); WQ["fam"].append(fam[wk].cpu())
            cl = getattr(env, "cap_last", None)
            if cl is not None:
                fin, pay = cl
                for j, msk in ((0, fin & (pay > 0.5)), (2, fin & (pay < 0.5))):
                    cap_r[j] += float((r[msk] / E.DT).sum()); cap_r[j + 1] += float(msk.sum())
            gsteps.index_add_(0, fam, torch.ones(N, device=dev))
            for j, k in enumerate(WATCH):
                x = tg.get(k)
                if x is None:
                    continue
                x = x.float()
                nz[:, j].index_add_(0, fam, (x != 0).float()); sm[:, j].index_add_(0, fam, x)
                wsum[:, j].index_add_(0, fam, x * float(E.G.get(k, 0.0)))
            done = info["done_mask"]
            for i in done.nonzero().flatten().tolist():
                f_ = fams[int(fam[i])]; ends[f_] += 1
                falls[f_] += int(bool(term[i])); succ[f_] += int(bool(info["finished_mask"][i]))
            if step % 150 == 0:
                print("step", step, "%.0f s" % (time.time() - t0), flush=True)
    rep = {}
    for fi, f_ in enumerate(fams):
        g = max(float(gsteps[fi]), 1.0)
        rep[f_] = dict(episodes=ends[f_], falls=falls[f_], success=succ[f_],
                       terms={k: dict(fire=round(float(nz[fi, j]) / g, 5), mean_nz=round(float(sm[fi, j] / nz[fi, j].clamp(min=1)), 4),
                                      w_per_s=round(float(wsum[fi, j]) / g, 3)) for j, k in enumerate(WATCH)})
    ac_ = [float(x) for x in env.zones.app_counts] if getattr(env, "zones", None) is not None else []
    if len(ac_) > 7:
        nl = max(ac_[7], 1.0)
        print("descent: landings %d, far (gap > 9 cm) %.3f, support < 10 cm %.3f, nosing swings %.3f, heel gap mean %.3f m, support mean %.3f m"
              % (ac_[7], ac_[8] / nl, ac_[9] / nl, ac_[10] / nl, ac_[11] / nl, ac_[12] / nl))
        print("approach counts: crossings %d, stance gap %.3f, face before lift %.3f" % (ac_[0], ac_[1] / max(ac_[0], 1), ac_[2] / max(ac_[0], 1)))
    if getattr(env, "zones", None) is not None and env.zones.d_dbg:
        dd = torch.cat(env.zones.d_dbg)
        torch.save(dict(d=dd, prof=torch.cat(env.zones.d_prof)), out.replace(".json", "_descent.pt"))
        for fi in sorted(set(int(x) for x in dd[:, 2].tolist())):
            x = dd[dd[:, 2] == fi]; g, sp, dr = x[:, 0], x[:, 1], x[:, 3]
            fin = sp < 9
            print("descent %-18s n %4d drop med %.3f | heel gap med %.3f (none %d) | support med %.3f (none %d, < 10 cm %d)" % (
                fams[fi], len(x), dr.median(), g[g < 9].median() if (g < 9).any() else -1, int((g >= 9).sum()),
                sp[fin].median() if fin.any() else -1, int((~fin).sum()), int((sp < 0.10).sum())))
    wqs = {}
    if WQ:
        import math
        X = {k: torch.cat(v) for k, v in WQ.items()}
        sp = X["speed"]
        wqs = dict(n=int(len(sp)), share_lt03=float((sp < 0.3).float().mean()), share_03_05=float(((sp >= 0.3) & (sp <= 0.5)).float().mean()),
                   share_05_07=float(((sp > 0.5) & (sp <= 0.7)).float().mean()), share_gt07=float((sp > 0.7).float().mean()),
                   speed_med=float(sp.median()), pitch_med_deg=math.degrees(float(X["pitch"].median())),
                   roll_p95_deg=math.degrees(float(X["roll"].abs().quantile(0.95))), rate_p95_dps=math.degrees(float(X["rate"].quantile(0.95))),
                   vlat_p95=float(X["vlat"].abs().quantile(0.95)), stable_walk_mean=float(X["sw"].mean()))
        print("walking steps (goal envs, outside waypoint discs): %(n)d | speed share <0.3 %(share_lt03).3f, 0.3-0.5 %(share_03_05).3f, "
              "0.5-0.7 %(share_05_07).3f, >0.7 %(share_gt07).3f, median %(speed_med).3f m/s" % wqs)
        print("torso pitch median %(pitch_med_deg).2f deg (ACP_SW_P0 is measured about this), |roll| p95 %(roll_p95_deg).2f deg, rate p95 "
              "%(rate_p95_dps).1f deg/s, |v_lat| p95 %(vlat_p95).3f m/s, stable_walk mean %(stable_walk_mean).3f" % wqs)
        for lo, hi in ((0.0, 0.3), (0.3, 0.5), (0.5, 0.6), (0.6, 0.7), (0.7, 9.0)):
            mk = (sp >= lo) & (sp < hi)
            if mk.any():
                print("  speed %.1f-%.1f: n %6d stable_walk mean %.3f, |roll| mean %.2f deg, rate mean %.1f deg/s, |v_lat| mean %.3f" % (
                    lo, hi, int(mk.sum()), float(X["sw"][mk].mean()), math.degrees(float(X["roll"][mk].abs().mean())),
                    math.degrees(float(X["rate"][mk].mean())), float(X["vlat"][mk].abs().mean())))
    if cap_r[1] + cap_r[3] > 0:
        print("final goal: reward per s while paying %.2f (%d steps), after the 2 s cap %.2f (%d steps)" % (
            cap_r[0] / max(cap_r[1], 1), cap_r[1], cap_r[2] / max(cap_r[3], 1), cap_r[3]))
    json.dump(dict(walk_quality=wqs, cap_reward_per_s=[cap_r[0] / max(cap_r[1], 1), cap_r[2] / max(cap_r[3], 1)], checkpoint=ckpt, per=per, steps=steps, weights={k: E.G.get(k) for k in WATCH}, families=rep), open(out, "w"), indent=1)
    show = [k for k in WATCH if any(rep[f]["terms"][k]["fire"] > 0 for f in fams)]
    print("weights:", {k: round(float(E.G.get(k, 0.0)), 2) for k in show})
    print("per family: fire share of goal steps / weighted reward per s")
    print("%-20s %4s %4s " % ("family", "eps", "fall") + " ".join("%14s" % k.replace("app_", "")[:14] for k in show))
    for f_ in fams:
        t_ = rep[f_]["terms"]
        print("%-20s %4d %4d " % (f_[:20], rep[f_]["episodes"], rep[f_]["falls"]) + " ".join("%6.3f/%7.2f" % (t_[k]["fire"], t_[k]["w_per_s"]) for k in show))


if __name__ == "__main__":
    main()
