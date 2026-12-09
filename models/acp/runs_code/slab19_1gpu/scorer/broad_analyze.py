"""slab19 broad eval, stage 2: consistency measures from broad.py's episodes (eval monitor, 2026-12-06).

Per swing: analyze.py's replay and measures unchanged (toe = collision front of the toe sphere, ankle_roll_link (0.139, 0, -0.051)
r 0.02; heel = rear of the rear contact spheres; contacts foot vs block), run per episode with that episode's step height.
Planned step-up = an up swing (analyze.py's test) whose cleaned planner target for that foot at lift-off is on the top
(valid, z >= rise - 5 cm). Toe rule on planned step-ups: a lift-off inside the 10 cm zone is judged at the face line (toe over the
top when the toe front reaches the face, miss if < clear); the others by the zone rule (miss if the toe bottom dips under
top + clear anywhere in the zone before touchdown). Step-downs: heel rule (zone edge - 3 cm .. edge + 10 cm), toe front past the far
edge in the last top stance before the step-off (median over the 0.2 s before lift-off), heel landing distance past the edge.
Every swing from t = 0 is judged, including the 1.5 s stand with the stick centred (B 34,000 steps up during it from 0.02-0.05 m in
the narrow course too, where analyze.py's goal-on window left those step-ups unjudged). Start distance = the placed toe distance
(d_start); the stand moves the robot (toe at goal-on minus placed: stand_drift; up_in_stand = already on the top at goal-on).
CIs: toe / heel miss shares with a 95 % episode bootstrap (swings of one episode resampled together) and Wilson beside it.

    PY broad_analyze.py RUN_DIR OUT_PREFIX [--workers 16]          -> OUT_PREFIX.json, OUT_PREFIX_swings.json
    PY broad_analyze.py --compare OUT.md OUT.png LABEL=PREFIX ...    (one table + the toe-rule plot over checkpoints, det and noisy)
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import pathlib
import sys
from multiprocessing import Pool

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze as A  # noqa: E402

B = A.B
_orig_scene = A.scene


def scene(geom):
    key = (geom, round(B.RISE, 4), round(B.WIDTH, 3))
    if key not in A._SCENES:
        A._SCENES.clear()                                  # one scene per worker (memory: 20 workers x 9 heights OOMed at 40 GB)
        A._SCENES[key] = _orig_scene(geom)
        A._SCENES[key] = A._SCENES.pop(geom)
    return A._SCENES[key]


A.scene = scene
T_GO = 1.5             # goal-on (block_step_test.T_ON); swings that lift off before it happen with the stick centred
D_BK = [(-9, 0.2, "<0.20"), (0.2, 0.4, "0.20-0.40"), (0.4, 0.7, "0.40-0.70"), (0.7, 9, ">=0.70")]
Y_BK = [(0, 10, "0-10"), (10, 20, "10-20"), (20, 31, "20-30")]
H_BK = [(0, 0.1849, "17-18"), (0.1849, 0.1951, "18.5-19.5"), (0.1951, 1, "20-21")]


def bk(v, B_):
    for a, b, n in B_:
        if a <= v < b:
            return n
    return B_[-1][2]


def job(args):
    jf, run, prm = args
    B.T_ON = 0.0           # judge every swing from t = 0: B 34,000 stepped up during the 1.5 s stand (stick centred) from 0.02-0.05 m,
    r = json.load(open(jf))  # and analyze.py's T_ON window never judged those step-ups (narrow course too)
    B.RISE, B.WIDTH = r["rise"], r["width"]
    run_rec, sw, _ = A.analyse_job((jf, run, prm))
    pz = np.load(pathlib.Path(run) / "plan" / (r["job"] + ".npz"))
    pt, pp = pz["t"], pz["p"]
    for s in sw:
        lo = s["t_lo"] + B.T_ON
        k = min(int(np.searchsorted(pt, lo - 1e-4)), len(pt) - 1)
        tz, tv = float(pp[k, s["foot"], 2]), bool(pp[k, s["foot"], 3] > 0.5)
        s["plan_z"], s["plan_valid"] = round(tz, 4), tv
        s["planned_up"] = s["kind"] == "up" and tv and tz >= r["rise"] - 0.05
        if s["kind"] == "up":
            if s.get("lo_inside"):
                f0 = s["toe_at"].get("0.00")
                s["judged"] = f0 is not None
                s["miss"] = f0 is not None and f0 < prm["clear"]
            else:
                s["judged"] = bool(s["in_zone"])
                s["miss"] = bool(s["in_zone"] and s["toe_fail"])
    # uncommanded motion (coordinator 2026-12-06, from the render agent: B 34,000 stepped onto the slab during the stand): while the
    # stick is centred (t < goal-on), a foot lift-off (load under 10 N after a stance over 40 N) or the pelvis moving > 5 cm in xy
    z = np.load(str(pathlib.Path(run) / "traj" / (r["job"] + ".npz")))
    tt, Q, ld = z["t"], z["qpos"], z["load"].astype(float)
    w = tt < T_GO
    lift = False
    for i in range(2):
        on = False
        for v in ld[w, i]:
            if v > A.ON:
                on = True
            elif on and v < A.OFF:
                lift = True
    move = float(np.linalg.norm(Q[w, :2] - Q[0, :2], axis=1).max()) if w.any() else 0.0
    ep = dict(job=r["job"], unc_lift=lift, unc_move_m=round(move, 3), uncommanded=bool(lift or move > 0.05), k=r["seed"], fall=run_rec["fall"], success=run_rec["success"], reason=r["reason"], toe0=r["toe0"],
              yaw=r["yaw_deg"], rise=r["rise"], d_start=r["d_start"], t_up=r["t_up"], t_down=r["t_down"],
              stand_drift=round(r["toe0"] - r["d_start"], 3), up_in_stand=r["t_up"] is not None and r["t_up"] < 0.05)
    for s in sw:
        s.update(k=r["seed"], toe0=r["toe0"], d_start=r["d_start"], yaw=r["yaw_deg"], rise=r["rise"], in_stand=s["t_lo"] < T_GO)
    return ep, sw


def wilson(x, n, z=1.96):
    if n == 0:
        return None, None
    p = x / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(c - h, 0.0), min(c + h, 1.0)


def boot(per_ep, rng, nb=2000):
    """per_ep: list of (misses, judged) per episode; 95 % bootstrap of the pooled share, episodes resampled."""
    per_ep = [e for e in per_ep if e[1] > 0]
    if not per_ep:
        return None, None
    a = np.array(per_ep, float)
    idx = rng.integers(0, len(a), size=(nb, len(a)))
    s = a[idx].sum(1)
    sh = s[:, 0] / np.maximum(s[:, 1], 1)
    return float(np.percentile(sh, 2.5)), float(np.percentile(sh, 97.5))


def q(v, p):
    v = [a for a in v if a is not None]
    return float(np.percentile(v, p)) if v else None


def agg(eps, sw, rng):
    ks = [e["k"] for e in eps]
    pu = [s for s in sw if s.get("planned_up")]
    pj = [s for s in pu if s["judged"]]
    up = [s for s in sw if s["kind"] == "up"]
    uj = [s for s in up if s["judged"]]
    dn = [s for s in sw if s["kind"] == "down"]
    dz = [s for s in dn if s["in_zone"]]
    o = dict(episodes=len(eps), success=sum(e["success"] for e in eps), falls=sum(e["fall"] for e in eps))
    o["up_in_stand"] = sum(e["up_in_stand"] for e in eps)
    o["uncommanded"] = sum(e["uncommanded"] for e in eps)                 # foot lift-off or pelvis > 5 cm with the stick centred
    o["unc_lift"] = sum(e["unc_lift"] for e in eps)
    o["unc_move_p90"] = q([e["unc_move_m"] for e in eps], 90)                 # on the top before the stick went forward
    o["stand_drift_p10"], o["stand_drift_p90"] = q([e["stand_drift"] for e in eps], 10), q([e["stand_drift"] for e in eps], 90)
    o["toe_n"], o["toe_miss"] = len(pj), sum(s["miss"] for s in pj)
    o["toe_share"] = o["toe_miss"] / len(pj) if pj else None
    o["toe_ci_boot"] = boot([(sum(s["miss"] for s in pj if s["k"] == k), sum(1 for s in pj if s["k"] == k)) for k in ks], rng)
    o["toe_ci_wilson"] = wilson(o["toe_miss"], len(pj))
    o["toe_ep_any_miss"] = sum(any(s["miss"] for s in pj if s["k"] == k) for k in ks)
    o["toe_lead_n"] = sum(1 for s in pj if s["lead"]); o["toe_lead_miss"] = sum(s["miss"] for s in pj if s["lead"])
    o["toe_trail_n"] = sum(1 for s in pj if not s["lead"]); o["toe_trail_miss"] = sum(s["miss"] for s in pj if not s["lead"])
    f0 = [s["toe_at"].get("0.00") for s in pu]
    o["toe_face_p10"], o["toe_face_p50"] = q(f0, 10), q(f0, 50)
    o["up_all_n"], o["up_all_miss"] = len(uj), sum(s["miss"] for s in uj)          # every up swing (analyze.py's test), planned or not
    o["planned_up_n"], o["up_n"] = len(pu), len(up)
    o["face_per_up"] = sum(s["face"] for s in pu) / len(pu) if pu else None
    o["lip_per_up"] = sum(s["lip"] for s in pu) / len(pu) if pu else None
    o["ups_with_contact"] = sum((s["face"] + s["lip"]) > 0 for s in pu)
    o["heel_n"], o["heel_miss"] = len(dz), sum(s["heel_fail"] for s in dz)
    o["heel_share"] = o["heel_miss"] / len(dz) if dz else None
    o["heel_ci_boot"] = boot([(sum(s["heel_fail"] for s in dz if s["k"] == k), sum(1 for s in dz if s["k"] == k)) for k in ks], rng)
    o["heel_ci_wilson"] = wilson(o["heel_miss"], len(dz))
    tov = [s.get("top_toe_over") for s in dn]
    o["top_toe_p50"], o["top_toe_p90"] = q(tov, 50), q(tov, 90)
    hl = [s.get("heel_margin") for s in dn]
    o["land_heel_p10"], o["land_heel_p50"], o["land_heel_p90"] = q(hl, 10), q(hl, 50), q(hl, 90)
    o["dn_edge_contacts"] = sum(s["edge_contacts"] for s in dn)
    return o


def analyse(run, prefix, workers, prm):
    files = sorted(glob.glob(os.path.join(run, "jobs", "*.json")))
    with Pool(workers, maxtasksperchild=8) as pool:
        res = pool.map(job, [(f, run, prm) for f in files])
    eps = [x[0] for x in res]
    sw = [s for x in res for s in x[1]]
    rng = np.random.default_rng(0)
    out = dict(params=prm, all=agg(eps, sw, rng), by={})
    for nm, key, BK in (("start", "d_start", D_BK), ("yaw", "yaw", Y_BK), ("height", "rise", H_BK)):
        out["by"][nm] = {}
        for _, _, b in BK:
            f = (lambda v, b=b: bk(abs(v) if key == "yaw" else v, BK) == b)
            out["by"][nm][b] = agg([e for e in eps if f(e[key])], [s for s in sw if f(s[key])], rng)
    out["episodes"] = eps
    json.dump(out, open(prefix + ".json", "w"), indent=1, default=float)
    json.dump(sw, open(prefix + "_swings.json", "w"), default=float)
    print(line(out["all"]))
    return out


def pc(v):
    return "-" if v is None else "%.0f" % (100 * v)


def cm(v):
    return "-" if v is None else "%+.1f" % (100 * v)


def ci(c):
    return "-" if c is None or c[0] is None else "%.0f-%.0f" % (100 * c[0], 100 * c[1])


def cc(a, k):
    """the episode bootstrap, or Wilson when there are no misses (a bootstrap of zeros is 0-0)."""
    return ci(a[k + "_ci_wilson"] if a[k + "_miss"] == 0 else a[k + "_ci_boot"])


def line(a):
    return ("toe-rule misses %d/%d planned step-ups = %s %% (95 %% CI %s episode bootstrap, %s Wilson); episodes with a miss %d/%d; "
            "toe at the face p10/p50 %s/%s cm; face %.2f lip %.2f per step-up; heel misses %d/%d = %s %% (%s); top toe past edge p50/p90 %s/%s cm; "
            "heel landing p50/p90 %s/%s cm; success %d/%d, falls %d; up before goal-on %d; uncommanded motion %d/%d (lift-off %d)" % (
                a["toe_miss"], a["toe_n"], pc(a["toe_share"]), ci(a["toe_ci_boot"]), ci(a["toe_ci_wilson"]), a["toe_ep_any_miss"], a["episodes"],
                cm(a["toe_face_p10"]), cm(a["toe_face_p50"]), a["face_per_up"] or 0, a["lip_per_up"] or 0, a["heel_miss"], a["heel_n"],
                pc(a["heel_share"]), ci(a["heel_ci_boot"]), cm(a["top_toe_p50"]), cm(a["top_toe_p90"]), cm(a["land_heel_p50"]),
                cm(a["land_heel_p90"]), a["success"], a["episodes"], a["falls"], a["up_in_stand"], a["uncommanded"], a["episodes"], a["unc_lift"]))


HDR = ("| %s | toe misses / planned step-ups (%%, 95 %% CI) | episodes with a toe miss | toe at face p10 / p50 cm | face / lip per step-up | "
       "heel misses / step-downs (%%, CI) | top toe past edge p50 / p90 cm | heel landing p50 / p90 cm | success | falls | on top before goal-on | uncommanded motion (stick centred: lift-off or pelvis > 5 cm) |\n|" + "---|" * 12)


def row(lab, a):
    return "| %s | %d/%d (%s, %s) | %d/%d | %s / %s | %.2f / %.2f | %d/%d (%s, %s) | %s / %s | %s / %s | %d/%d | %d | %d | %d/%d (lift-off %d, pelvis p90 %s cm) |" % (
        lab, a["toe_miss"], a["toe_n"], pc(a["toe_share"]), cc(a, "toe"), a["toe_ep_any_miss"], a["episodes"], cm(a["toe_face_p10"]),
        cm(a["toe_face_p50"]), a["face_per_up"] or 0, a["lip_per_up"] or 0, a["heel_miss"], a["heel_n"], pc(a["heel_share"]),
        cc(a, "heel"), cm(a["top_toe_p50"]), cm(a["top_toe_p90"]), cm(a["land_heel_p50"]), cm(a["land_heel_p90"]),
        a["success"], a["episodes"], a["falls"], a["up_in_stand"], a["uncommanded"], a["episodes"], a["unc_lift"],
        "-" if a["unc_move_p90"] is None else "%.0f" % (100 * a["unc_move_p90"]))


def table(title, S):
    """S: broad_analyze output json (one checkpoint, one mode) -> markdown: all + per bucket."""
    L = ["### " + title, "", HDR % "slice", row("all", S["all"])]
    for nm in ("start", "yaw", "height"):
        for b, a in S["by"][nm].items():
            L.append(row("%s %s" % (nm, b), a))
    return "\n".join(L) + "\n"


def compare(md, png, items):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    L = ["# Broad eval: single step, 100 random approaches (start 0.02-0.95 m, yaw +-30 deg, height 17-21 cm), planner + cleanup", ""]
    rows = {}
    for it in items:
        lab, pre = it.split("=", 1)
        for mode in ("det", "noisy"):
            p = "%s_%s.json" % (pre, mode)
            if os.path.exists(p):
                rows[(lab, mode)] = json.load(open(p))
    labs = list(dict.fromkeys(l for l, _ in rows))
    for mode in ("det", "noisy"):
        L += ["## %s" % {"det": "Deterministic (mean action)", "noisy": "Noisy (action noise at the policy's own std, from goal-on)"}[mode], "",
              HDR % "checkpoint"]
        L += [row(l, rows[(l, mode)]["all"]) for l in labs if (l, mode) in rows]
        L.append("")
        L += ["Toe-rule misses / judged planned step-ups by placed start distance and |yaw| (deg):", "", "| checkpoint | " + " | ".join(b for *_, b in D_BK) +
              " | " + " | ".join("yaw " + b for *_, b in Y_BK) + " |", "|" + "---|" * (1 + len(D_BK) + len(Y_BK))]
        for l in labs:
            if (l, mode) not in rows:
                continue
            S = rows[(l, mode)]["by"]
            c = ["%d/%d" % (S["start"][b]["toe_miss"], S["start"][b]["toe_n"]) for *_, b in D_BK] + \
                ["%d/%d" % (S["yaw"][b]["toe_miss"], S["yaw"][b]["toe_n"]) for *_, b in Y_BK]
            L.append("| %s | %s |" % (l, " | ".join(c)))
        L.append("")
    open(md, "w").write("\n".join(L) + "\n")
    fig, ax = plt.subplots(figsize=(7, 4))
    for j, (mode, col) in enumerate((("det", "#2a6fdb"), ("noisy", "#d9822b"))):
        xs, ys, lo, hi = [], [], [], []
        for i, l in enumerate(labs):
            if (l, mode) not in rows or rows[(l, mode)]["all"]["toe_share"] is None:
                continue
            a = rows[(l, mode)]["all"]
            c = a["toe_ci_boot"] if a["toe_ci_boot"][0] is not None else a["toe_ci_wilson"]
            if a["toe_miss"] == 0:
                c = a["toe_ci_wilson"]
            xs.append(i + (j - 0.5) * 0.12); ys.append(100 * a["toe_share"])
            lo.append(100 * (a["toe_share"] - c[0])); hi.append(100 * (c[1] - a["toe_share"]))
        ax.errorbar(xs, ys, yerr=[lo, hi], fmt="o-", color=col, capsize=4, label={"det": "deterministic", "noisy": "noisy (policy std)"}[mode])
    ax.set_xticks(range(len(labs)), labs)
    ax.set_ylabel("toe-rule misses, % of planned step-ups")
    ax.set_ylim(0, 100)
    ax.set_title("Toe rule over checkpoints, 100 random approaches each (95 % CI)", fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(png, dpi=130)
    print(open(md).read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", nargs="?")
    ap.add_argument("prefix", nargs="?")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--gate", type=float, default=0.10)
    ap.add_argument("--clear", type=float, default=0.10)
    ap.add_argument("--compare", nargs="+", default=None, help="OUT.md OUT.png LABEL=PREFIX ...")
    ap.add_argument("--title", default=None)
    a = ap.parse_args()
    if a.compare:
        return compare(a.compare[0], a.compare[1], a.compare[2:])
    prm = dict(A.P, gate=a.gate, clear=a.clear)
    S = analyse(a.run, a.prefix, a.workers, prm)
    open(a.prefix + ".md", "w").write(table(a.title or pathlib.Path(a.prefix).name, S))


if __name__ == "__main__":
    main()
