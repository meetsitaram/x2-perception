"""fix31 (2026-12-02): one 500-iteration window of a run's CURRENT restart segment -> one JSON line (strict-check proxies in training).
python3 fix31_window.py RUN IT_FROM IT_END
= seg_report.py (success per family, toe on face, stairs down / up unsafe, clean_report: falls, in-place, stall) + r10_extra.py (action std
mean / max, KEY instability, strikes per crossing, giant share of 4x4 walks) + fix31 proxies from metrics.jsonl:
  top_n / top_edge_share / top_of_landings  on-top landings of 4x4 crossings in the window (from the cumulative pq3/top_* rows; needs TOP_OK)
  up_heel_mean / up_toe_mean / up_unsafe      stairs-up landings: heel tip to the tread's back edge (< 0 = heel off), toe to the next riser,
                                              unsafe share (toe within 3 cm of the riser or heel off)  (stairs/up_* rows, landing-weighted)
  sl_value_mean / sl_paid_share               stair_land per settled up landing (needs STAIR_LAND)
  stance_gap_rate / lambda_stance_gap         the constraint rate that drives the stance multiplier (non-stair crossings with the mask)"""
import json
import os
import subprocess
import sys

run, a, b = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
H = os.path.dirname(os.path.abspath(__file__))
PY = os.path.expanduser("~/acp_env/bin/python")


def last_json(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    try:
        return json.loads(r.stdout.strip().splitlines()[-1])
    except Exception:
        return {"err": (r.stderr or r.stdout)[-300:]}


out = {"it_from": a, "it_to": b}
w = last_json([PY, os.path.join(H, "seg_report.py"), run, str(b), str(a)])
c = w.get("clean", {}) if isinstance(w.get("clean"), dict) else {}
fams = [k for k in c if k.startswith("fam_")]
out.update(success=w.get("success"), toe_on_face=w.get("toe_on_face"), stairs_down_unsafe=w.get("stairs_down_unsafe"),
           stairs_up_unsafe_walks=w.get("stairs_up_unsafe"),
           fall=round(sum(c[k]["fall"] for k in fams) / len(fams), 4) if fams else None,
           inplace=c.get("inplace_rate"), stall=c.get("stall_rate"),
           succ_fam={k[5:]: w[k] for k in w if k.startswith("succ_")})
x = last_json([PY, os.path.join(H, "r10_extra.py"), run, str(a), str(b)])
out.update(std_mean=x.get("action_std_mean"), std_max=x.get("action_std_max"), instability=x.get("key_instability", x.get("instability")),
           strikes_per_cross=x.get("strikes_per_crossing"), giant_4x4=x.get("giant_share_4x4", x.get("giant_share")))
# segment rows of metrics.jsonl
rows, last, start = [], None, 0
for l in open(os.path.join(run, "metrics.jsonl"), errors="ignore"):
    try:
        r = json.loads(l)
    except Exception:
        continue
    it = r.get("it")
    if last is not None and it is not None and it < last:
        start = len(rows)
    rows.append(r)
    if it is not None:
        last = it
M = [r for r in rows[start:] if a <= r.get("it", -1) < b]
T = [r for r in rows[start:] if r.get("it", -1) < b and "pq3/top_n" in r]
T0 = [r for r in T if r["it"] < a]


def cum(r):
    n = r["pq3/top_n"]; s = r.get("pq3/top_stable_share", 0.0); f = r.get("pq3/top_of_landings", 0.0)
    return n, n * s, (n / f if f > 0 else 0.0)


if T:
    n1, s1, l1 = cum(T[-1]); n0, s0, l0 = cum(T0[-1]) if T0 else (0.0, 0.0, 0.0)
    dn, ds, dl = n1 - n0, s1 - s0, l1 - l0
    out.update(top_n=int(round(dn)), top_edge_share=round((dn - ds) / dn, 4) if dn > 0 else None,
               top_of_landings=round(dn / dl, 4) if dl > 0 else None)


def wmean(k, wk):
    v = [(r[k], r.get(wk, 1)) for r in M if isinstance(r.get(k), (int, float)) and r[k] == r[k]]
    sw = sum(q for _, q in v)
    return round(sum(p * q for p, q in v) / sw, 4) if sw > 0 else None


out.update(up_heel_mean=wmean("stairs/up_heel_exec_mean", "stairs/up_landings"), up_toe_mean=wmean("stairs/up_toe_exec_mean", "stairs/up_landings"),
           up_unsafe=wmean("stairs/up_unsafe_exec_share", "stairs/up_landings"),
           sl_value_mean=wmean("stairland/value_mean", "stairland/settled"), sl_paid_share=wmean("stairland/paid_share", "stairland/settled"),
           stance_gap_rate=wmean("approach/rate_stance_gap", "approach/crossings"), lambda_stance_gap=wmean("approach/lambda_stance_gap", "x"),
           share_top_edge=wmean("approach/share_top_edge", "x"), share_step_over=wmean("approach/share_step_over", "x"),
           stepover_paid=sum(r.get("stepover/paid", 0) for r in M), stepover_clean=sum(r.get("stepover/clean_landings", 0) for r in M), rows=len(M))
lb = {}
for lab in ("0_2", "2_4", "4_7", "7_10", "10_15", "15_20", "20p"):        # 4x4 crossings and strike / graze / trip share by lift-off bin
    n_ = sum(r.get("liftbin/n_" + lab, 0) for r in M); h_ = sum(r.get("liftbin/n_" + lab, 0) * r.get("liftbin/hit_" + lab, 0) for r in M)
    if n_ > 0:
        lb[lab] = [int(n_), round(h_ / n_, 4)]
out["liftbin"] = lb
# gait2: level-ground gait from the training metrics (raw/goal/dbg_gait_*: per-step means over goal envs) and the arm / leg std
def _sum(k):
    return sum(r.get("raw/goal/" + k, 0.0) or 0.0 for r in M)
td_, st_, wk_ = _sum("dbg_gait_td"), _sum("dbg_gait_stride"), _sum("dbg_gait_walk")
if wk_ > 0:
    out["flat_stride"] = round(st_ / td_, 3) if td_ > 0 else None
    out["flat_cadence"] = round(td_ / (wk_ * 0.02), 2)
    out["arm_dev"] = round(_sum("dbg_arm_dev") / wk_, 4)
    out["short_share"] = round(_sum("dbg_gait_short") / td_, 3) if td_ > 0 else None
    out["gait_stride_raw"] = round(_sum("gait_stride") / len(M), 4) if M else None
    out["arm_swing_raw"] = round(_sum("arm_swing") / len(M), 4) if M else None
    out["arm_style_raw"] = round(_sum("arm_style") / len(M), 4) if M else None
    out["arm_pose_raw"] = round(_sum("arm_pose") / len(M), 4) if M else None
sa_ = [r["ppo/action_std_arm"] for r in M if "ppo/action_std_arm" in r]; sl_ = [r["ppo/action_std_leg"] for r in M if "ppo/action_std_leg" in r]
if sa_:
    out["std_arm"] = round(sa_[-1], 4); out["std_leg"] = round(sl_[-1], 4)
# fix31ol: overlift (true sole) share / mean excess / cost per swing, overall and per family, weighted by graded swings
on_ = sum(r.get("overlift/swings", 0) for r in M)
if on_ > 0:
    out["ol_share"] = round(sum(r.get("overlift/swings", 0) * r.get("overlift/share", 0) for r in M) / on_, 4)
    out["ol_cost_per_swing"] = round(sum(r.get("overlift/swings", 0) * r.get("overlift/cost_per_swing", 0) for r in M) / on_, 4)
    nol_ = sum(r.get("overlift/swings", 0) * r.get("overlift/share", 0) for r in M)
    out["ol_excess"] = round(sum(r.get("overlift/swings", 0) * r.get("overlift/share", 0) * r.get("overlift/excess_mean", 0) for r in M) / nol_, 4) if nol_ > 0 else 0.0
    fo_ = {}
    for r in M:
        for k, v in r.items():
            if k.startswith("overlift/swings_"):
                f_ = k[len("overlift/swings_"):]; e_ = fo_.setdefault(f_, [0, 0.0])
                e_[0] += v; e_[1] += v * r.get("overlift/share_" + f_, 0)
    out["ol_fam"] = {f_: round(e_[1] / e_[0], 3) for f_, e_ in fo_.items() if e_[0] > 0}
# curriculum level (coordinator 2026-12-03: flat success with rising levels is the curriculum's equilibrium, not a stall)
import math as _m
_lv = [r for r in M if isinstance(r.get("goal/level_mean"), (int, float)) and not _m.isnan(r["goal/level_mean"])]
if _lv:
    out["level_mean_start"] = round(_lv[0]["goal/level_mean"], 3); out["level_mean"] = round(_lv[-1]["goal/level_mean"], 3)
    out["level_fam"] = {k[len("goal/level/"):]: round(v, 2) for k, v in _lv[-1].items()
                        if k.startswith("goal/level/") and isinstance(v, (int, float)) and not _m.isnan(v)}
print(json.dumps(out))
