"""slab19D primary score writer (2026-12-06): one markdown over checkpoints, in the style of eval/out/slab19C/primary_34500.md.

Inputs per checkpoint (PREFIX = OUT/<label>, written by broad_D.sh):
  PREFIX_slab_<mode>.json      broad_analyze.py on the single-slab episodes (family a: toe / heel rule as in slab19C's primary score)
  PREFIX_slabside_<mode>.json  analyze_D.py on the same episodes (roll-offs, time to goal, steps away, lean)
  PREFIX_fam_<mode>.json       analyze_D.py on sim_D.py's families (stairs, 4x4s, garage, NIST)

    PY report_D.py OUT.md "TITLE" LABEL=PREFIX [LABEL=PREFIX ...]     (first label = the checkpoint scored, then reference rows)
"""
from __future__ import annotations

import json
import os
import sys

MODES = (("det", "Deterministic (mean action, as on the robot)"), ("noisy", "Noisy (action noise at the policy's std, from goal-on)"))
FAMS = [("slab", "a. Single 19 cm slab, up and down (100 random approaches: start 0.02-0.95 m, yaw +-30 deg, 17-21 cm)"),
        ("stairs_up", "b1. Block stairs ascent (3 x 19 cm, treads 25 / 28 / 25 cm, 1.0 m landing; toe 0.02-0.95 m, yaw +-20 deg)"),
        ("stairs_down", "b2. Block stairs descent from the top landing (front toe 0.02-0.90 m behind the top edge, yaw +-15 deg)"),
        ("log1", "c1. One 4x4 on the floor (89 x 89 mm; toe 0.10-1.00 m, yaw +-30 deg)"),
        ("log2", "c2. Two parallel 4x4s, 0.30 m clear gap (toe 0.10-1.00 m, yaw +-30 deg)"),
        ("nist", "d. NIST apparatus, official route (35 waypoints, 22.5 m, 11 stations; randomised protocol) - PROVISIONAL course, see note"),
        ("garage_up", "e1. Captured garage staircase, up (2 flights x 9 x 18 cm; eval route, 4 start variants)"),
        ("garage_down", "e2. Captured garage staircase, down (eval route, 3 start variants)")]
STEP = {"slab", "stairs_up", "stairs_down", "garage_up", "garage_down"}


def pc(v):
    return "-" if v is None else "%.0f" % (100 * v)


def cm(v):
    return "-" if v is None else "%+.1f" % (100 * v)


def ci(c):
    return "-" if c is None or c[0] is None else "%.0f-%.0f" % (100 * c[0], 100 * c[1])


def cc(a, k):
    return ci(a[k + "_ci_wilson"] if a[k + "_miss"] == 0 or a.get(k + "_ci_boot") is None or a[k + "_ci_boot"][0] is None else a[k + "_ci_boot"])


def sec(v):
    return "-" if v is None else "%.1f" % v


def load(prefix, mode):
    out = {}
    p = "%s_fam_%s.json" % (prefix, mode)
    if os.path.exists(p):
        out.update({f: v["all"] for f, v in json.load(open(p))["families"].items()})
    p, ps = "%s_slab_%s.json" % (prefix, mode), "%s_slabside_%s.json" % (prefix, mode)
    if os.path.exists(p):
        a = dict(json.load(open(p))["all"])
        a["_ba"] = True
        if os.path.exists(ps):
            s = json.load(open(ps))["families"]["slab"]["all"]
            for k in ("t_goal_p50", "t_goal_p90", "away", "away_eps", "rolls", "roll_eps", "lean_share_mean", "lean_p10", "success_ci",
                      "falls_ci", "over_next_p50", "over_next_p90", "wall_s"):
                a[k] = s.get(k)
        out["slab"] = a
    return out


def common(a):
    n = a["episodes"]
    fb = " (off the back of the landing %d)" % a["fall_back"] if a.get("fall_back") else ""
    if a.get("back_off"):
        fb += "; backward step-offs %d (%d ep)" % (a["back_off"], a["back_off_eps"])
    return "%d/%d (%s, %s) | %d%s (%s) | %s / %s | %d/%d (lift-off %d) | %s (%s ep) | %s / %s | %s (%s ep)" % (
        a["success"], n, pc(a["success"] / n if n else None), ci(a.get("success_ci")), a["falls"], fb, ci(a.get("falls_ci")),
        sec(a.get("t_goal_p50")), sec(a.get("t_goal_p90")), a["uncommanded"], n, a["unc_lift"],
        a.get("away", "-"), a.get("away_eps", "-"), pc(a.get("lean_share_mean")), "-" if a.get("lean_p10") is None else "%.0f" % a["lean_p10"],
        a.get("rolls", "-"), a.get("roll_eps", "-"))


CH = ("success (%, 95 % CI) | falls (CI) | time to goal p50 / p90 s | moved with zero goal (lift-off or pelvis > 5 cm) | "
      "steps away from the goal (episodes) | backward lean: frames < -5 deg % / p10 deg | roll-offs (episodes)")


def step_cols(a):
    if a.get("_ba"):                                          # broad_analyze's slab numbers (slab19C's primary definitions)
        tov = "-"
    else:
        tov = "%s / %s" % (cm(a.get("over_next_p50")), cm(a.get("over_next_p90")))
    return "%d/%d (%s, %s) | %s / %s | %.2f / %.2f | %d/%d (%s, %s) | %s / %s | %s / %s | %s" % (
        a["toe_miss"], a["toe_n"], pc(a["toe_share"]), cc(a, "toe"), cm(a["toe_face_p10"]), cm(a["toe_face_p50"]),
        a["face_per_up"] or 0, a["lip_per_up"] or 0, a["heel_miss"], a["heel_n"], pc(a["heel_share"]), cc(a, "heel"),
        cm(a["top_toe_p50"]), cm(a["top_toe_p90"]), cm(a["land_heel_p50"]), cm(a["land_heel_p90"]), tov)


SH = ("toe misses / planned step-ups (%, 95 % CI) | toe at face p10 / p50 cm | face / lip per step-up | heel misses / step-downs (%, CI) | "
      "top support: toe past edge before step-down p50 / p90 cm | landing: heel past edge p50 / p90 cm | toe over the next edge p50 / p90 cm")


def log_cols(a):
    n = a["cross_n"]
    return "%s / %s | %d/%d (%s, %s) | %d/%d (%s, %s) | %.2f / %.2f | %d in %d ep (toe at face p50 %s) | %d: %s / %s cm, > 4 cm %s %%, off top %s %% | %d/%d (%s) | %s / %s" % (
        cm(a["cross_face_p10"]), cm(a["cross_face_p50"]), a["cross_m10"], n, pc(a["cross_m10"] / n if n else None), ci(a["cross_m10_ci"]),
        a["cross_m6"], n, pc(a["cross_m6"] / n if n else None), ci(a["cross_m6_ci"]), a["cross_face_per"] or 0, a["cross_lip_per"] or 0,
        a.get("bumps", 0), a.get("bump_eps", 0), cm(a.get("bump_face_p50")),
        a["top_n"], "-" if a["top_off_p50"] is None else "%.1f" % (100 * a["top_off_p50"]), "-" if a["top_off_p90"] is None else "%.1f" % (100 * a["top_off_p90"]),
        pc(a["top_over4"]), pc(a["top_off_top"]), a["heel_miss"], a["heel_n"], pc(a["heel_share"]), cm(a["land_heel_p50"]), cm(a["land_heel_p90"]))


LH = ("toe over the top at the face line p10 / p50 cm | misses at +10 cm (%, CI) | misses at +6 cm (%, CI) | face / lip per crossing | face bumps (toe at the face line, landed in front) | "
      "4x4-top touchdowns: sole middle off the centre line p50 / p90, share > 4 cm, share off the top | heel misses on step-downs from the top | "
      "landing past the back edge p50 / p90 cm")


def main():
    out, title, items = sys.argv[1], sys.argv[2], sys.argv[3:]
    rows = []
    for it in items:
        lab, pre = it.split("=", 1)
        for mode, _ in MODES:
            rows.append((lab, mode, load(pre, mode)))
    L = ["# " + title, "",
         "Families a-e, planner + foothold_clean + tracker, deploy PadGoal stick (a-c) or the eval's waypoint route (d, e), CPU, fixed "
         "episodes (the same for every checkpoint). Scorer: models/acp/runs_code/slab19_1gpu/scorer_D/ (README in broad_D.sh).", "",
         "## Headline: success per family", "",
         "| checkpoint | mode | " + " | ".join(f for f, _ in FAMS) + " |", "|" + "---|" * (2 + len(FAMS))]
    for lab, mode, R in rows:
        L.append("| %s | %s | %s |" % (lab, mode, " | ".join(("%d/%d" % (R[f]["success"], R[f]["episodes"]) + (" (%d falls)" % R[f]["falls"] if R[f]["falls"] else ""))
                                                       if f in R else "-" for f, _ in FAMS)))
    L.append("")
    for f, name in FAMS:
        if not any(f in R for _, _, R in rows):
            continue
        L += ["## " + name, ""]
        if f in STEP:
            L += ["| checkpoint | mode | " + SH + " |", "|" + "---|" * 9]
            L += ["| %s | %s | %s |" % (lab, mode, step_cols(R[f])) for lab, mode, R in rows if f in R]
            L.append("")
        elif f.startswith("log"):
            L += ["| checkpoint | mode | " + LH + " |", "|" + "---|" * 10]
            L += ["| %s | %s | %s |" % (lab, mode, log_cols(R[f])) for lab, mode, R in rows if f in R]
            L.append("")
        L += ["| checkpoint | mode | " + CH + " |", "|" + "---|" * 9]
        L += ["| %s | %s | %s |" % (lab, mode, common(R[f])) for lab, mode, R in rows if f in R]
        L.append("")
        if f == "nist":
            L += ["Waypoints reached (of 35) p50 / max, and failed trials by the number of waypoints reached (waypoint 8 = over the lower 4x4, 9 = bulbs):", ""]
            L += ["- %s %s: %s / %s; %s" % (lab, mode, R[f]["wp_p50"], R[f]["wp_max"], ", ".join("%s wp: %d" % (k, v) for k, v in sorted(R[f]["fail_at_wp"].items(), key=lambda kv: int(kv[0]))))
                  for lab, mode, R in rows if f in R]
            L.append("")
            L += ["NIST open stairs (slab19E): per settled stance on the floor before the flight or on treads 1-4, the foot's front-most point "
                  "minus the NEXT tread's nose (> 0 = under that tread; user: never):", ""]
            L += ["- %s %s: %s" % (lab, mode, ("n %d, toe past the nose %s, past nose - 2 cm %s, p50 / p90 / max %s / %s / %s cm, episodes with a toe past %s" % (
                R[f]["nose_n"], pc(R[f]["nose_past0_share"]), pc(R[f]["nose_past_m2_share"]), R[f]["nose_p50_cm"], R[f]["nose_p90_cm"], R[f]["nose_max_cm"],
                R[f]["nose_eps"])) if R[f].get("nose_n") else "no stair landings") for lab, mode, R in rows if f in R]
            L.append("")
        if f == "stairs_down":
            L += ["Landing per edge (heel rear past the edge stepped off / toe front past the next edge, p50 / p90 cm; riser 3 = top edge):", "",
                  "| checkpoint | mode | riser 3 (top) | riser 2 | riser 1 (bottom) |", "|---|---|---|---|---|"]
            for lab, mode, R in rows:
                if f in R:
                    be = R[f]["land_by_edge"]
                    L.append("| %s | %s | %s |" % (lab, mode, " | ".join(
                        "n %d: heel %s / %s, toe over %s / %s" % (be[e]["n"], cm(be[e]["heel_p50"]), cm(be[e]["heel_p90"]), cm(be[e]["over_p50"]), cm(be[e]["over_p90"]))
                        if e in be else "-" for e in ("riser 3", "riser 2", "riser 1"))))
            L.append("")
    L += ["## Notes", "",
          "- Toe rule (slab, stairs, garage): planned step-ups only (planner target on the upper tread); toe bottom >= top + 10 cm while "
          "the toe front is within 10 cm in front of the riser (lift-off inside that zone: judged at the face line). 4x4s: every crossing swing (lands on the top or "
          "past it), toe height over the top where its toe front crosses the face line; swings that reach the face line but land in front "
          "of it are counted as face bumps. Heel rule: heel bottom >= top + 10 cm from 3 cm before to 10 cm past "
          "the edge. CIs: episode bootstrap for the rules (Wilson when there is no miss), Wilson for success and falls.",
          "- Slab (a): toe / heel / top / landing columns are broad_analyze.py's (slab19C's primary score, unchanged); roll-offs, time, steps "
          "away and lean come from analyze_D.py on the same episodes.",
          "- Roll-off: a loaded foot whose toe and heel both end one stance > 6 cm lower, or a swing landing > 6 cm lower without "
          "rising 2 cm and with < 10 cm ankle travel. Moved with zero goal: the 1.5 s stand before goal-on (stick centred; routes: the "
          "harness prestand). Steps away: touchdowns > 5 cm behind their lift-off along the goal direction.",
          "- NIST (d): the plain 'nist' build is refused by the harness's slope gate; this runs NIST with slope-following riser tops "
          "(as ours_s is ours + slope tops), which still has 1.9 % of sloped cells 2-2.5 cm off the raster (gate allows 1 %), so the "
          "slope gate is set to warn for this family only. Results are provisional until a gate-clean NIST course exists.",
          "- Garage (e): the eval's waypoint route (route driver), not the stick: the eval pad driver fell in every garage trial for "
          "every model on 2026-12-05 (eval/out/pad_replay_20261205).", ""]
    open(out, "w").write("\n".join(L) + "\n")
    print("\n".join(L[:12 + len(rows)]))


if __name__ == "__main__":
    main()
