"""slab19 scorer, stage 4: score_<it>.md (verdict line first, one table) and score_<it>.json from analyze.py's output.
    PY report.py SCORE.json IT OUT_DIR [--base BASE_SCORE.json] [--note "text"]"""
import argparse
import json
import pathlib


def pc(v):
    return "-" if v is None else "%.0f%%" % (100 * v)


def cm(v):
    return "-" if v is None else "%+.1f" % (100 * v)


def f1(v):
    return "-" if v is None else "%.2f" % v


def row(name, u, d, runs=True):
    return "| %s | %d | %s (%d/%d) | %.1f / %.1f | %s / %s | %s / %s, %s | %s / %s | %s / %s | %s / %s | %d | %s (%d/%d) | %.1f / %.1f | %s / %s, %s | %s | %s |" % (
        name, u["n_up"], pc(u["toe_fail_share"]), u["toe_fail"], u["n_up_checked"], u["toe_def_mean_cm"], u["toe_def_p90_cm"],
        f1(u["face_per_up"]), f1(u["lip_per_up"]), cm(u["up_peak_p50"]), cm(u["up_peak_p90"]), pc(u["up_peak_over15"]),
        cm(u["toe_at_0.10_p10"]), cm(u["toe_at_0.10_p50"]), cm(u["toe_at_0.05_p10"]), cm(u["toe_at_0.05_p50"]),
        cm(u["toe_at_0.00_p10"]), cm(u["toe_at_0.00_p50"]),
        d["n_down"], pc(d["heel_fail_share"]), d["heel_fail"], d["n_down_checked"], d["heel_def_mean_cm"], d["heel_def_p90_cm"],
        cm(d["dn_peak_p50"]), cm(d["dn_peak_p90"]), pc(d["dn_peak_over15"]),
        ("%d/%d" % (u["success"], u["runs"])) if runs and "runs" in u else "-", str(u["falls"]) if runs and "falls" in u else "-")


def summary(a):
    return ("toe-rule fails %s of step-ups (%d/%d), face %s + lip %s contacts per step-up, heel-rule fails %s of step-downs (%d/%d), "
            "success %d/%d, falls %d" % (pc(a["toe_fail_share"]), a["toe_fail"], a["n_up_checked"], f1(a["face_per_up"]), f1(a["lip_per_up"]),
                                         pc(a["heel_fail_share"]), a["heel_fail"], a["n_down_checked"], a["success"], a["runs"], a["falls"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("score")
    ap.add_argument("it", type=int)
    ap.add_argument("outdir")
    ap.add_argument("--base", default=None)
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    S = json.load(open(a.score))
    p = S["params"]
    G = S["groups"]
    main_k = "clean/single" if "clean/single" in G else sorted(G)[0]
    M = G[main_k]
    al = M["all"]
    passes = dict(toe_rule=al["toe_fail"] == 0, heel_rule=al["heel_fail"] == 0, zero_contacts=al["ups_with_contact"] == 0 and al["dn_edge_contacts"] == 0,
                  all_succeed=al["success"] == al["runs"] and al["falls"] == 0,
                  peak_ceiling=(al["up_peak_over15"] or 0) == 0,
                  landing_heel_3cm=al["up_heel_margin_min"] is not None and al["up_heel_margin_min"] >= 0.03,
                  touchdown_up_under_0_5=al["up_vtd_p90"] is not None and al["up_vtd_p90"] < 0.5,
                  touchdown_down_under_0_8=al["dn_vtd_p90"] is not None and al["dn_vtd_p90"] < 0.8)
    S["pass_marks"] = passes
    S["iteration"] = a.it
    vs = ""
    if a.base and pathlib.Path(a.base).exists():
        Bm = json.load(open(a.base))["groups"].get(main_k)
        if Bm:
            b = Bm["all"]
            vs = " | 32,500 baseline: toe fails %s, face %s/step-up, heel fails %s, success %d/%d" % (
                pc(b["toe_fail_share"]), f1(b["face_per_up"]), pc(b["heel_fail_share"]), b["success"], b["runs"])
    met = sum(passes.values())
    L = ["**%s, planner + cleanup, single 19 cm step (%d runs): %s. Pass marks met %d/%d%s.**" % (
        "{:,}".format(a.it), al["runs"], summary(al), met, len(passes), vs), ""]
    L.append("Toe rule: toe front within %.0f cm of the face, not yet over the top, toe bottom >= top + %.0f cm (lift-off inside the zone: "
             "checked after 1 cm closer). Heel rule: heel rear from 3 cm before to %.0f cm past the far edge, heel bottom >= top + %.0f cm. "
             "Heights in cm over the top; deficits over failing swings only; contacts per step-up (face = below top - 5 mm)." % (
                 100 * p["gate"], 100 * p["clear"], 100 * p["heel_past"], 100 * p["heel_clear"]))
    L.append("")
    L.append("| rows: start from rest (toe to riser) / lift-off bucket (up: toe front to face; down: heel rear to far edge) | up n | toe fail | deficit mean / p90 cm | "
             "face / lip per up | up peak p50 / p90, > +15 | toe @10 cm p10 / p50 | @5 cm | @0 cm | down n | heel fail | deficit mean / p90 cm | "
             "down peak p50 / p90, > +15 | success | falls |")
    L.append("|" + "---|" * 15)
    L.append(row("**all**", al, al))
    for st, g in M["by_start"].items():
        L.append(row("start %s m" % st[1:], g, g))
    for bn in M["by_bucket_up"]:
        L.append(row("lift-off %s m" % bn, M["by_bucket_up"][bn], M["by_bucket_down"][bn], runs=False))
    L.append("")
    # step-down landings past the far edge (user 2026-12-06; another step may go on the slab): cm, heel rear / toe front
    def lnd(g):
        if not g.get("dn_land_n"):
            return None
        f_ = lambda k: "-" if g.get(k) is None else "%.0f" % (100 * g[k])   # noqa: E731
        return "%d | %s / %s / %s / %s | %s / %s / %s / %s | %s" % (g["dn_land_n"], f_("dn_land_heel_p10"), f_("dn_land_heel_p50"), f_("dn_land_heel_p90"),
            f_("dn_land_heel_max"), f_("dn_land_toe_p10"), f_("dn_land_toe_p50"), f_("dn_land_toe_p90"), f_("dn_land_toe_max"),
            "-" if g.get("dn_land_toe_over25_share") is None else "%.0f %%" % (100 * g["dn_land_toe_over25_share"]))
    rows_ = [("**all**", al)] + [("start %s m" % st[1:], g) for st, g in M["by_start"].items()]
    rows_ = [(n_, lnd(g)) for n_, g in rows_ if lnd(g)]
    if rows_:
        L.append("Step-down landings on the floor, distance past the far edge (cm): heel rear and toe front p10 / p50 / p90 / max; share with "
                 "the toe more than 25 cm past (the far side of a 25 cm tread). The 3-step course has no descent yet.")
        L.append("")
        L.append("| landing | n | heel rear p10 / p50 / p90 / max | toe front p10 / p50 / p90 / max | toe > 25 cm |")
        L.append("|---|---|---|---|---|")
        L += ["| %s | %s |" % (n_, r_) for n_, r_ in rows_]
        L.append("")
    # step-ups lifted off inside the toe zone (coordinator 2026-12-06): judged at the face line
    def loin(g):
        if not g.get("lo_in_n"):
            return None
        return "%d | %+.1f / %+.1f | %d/%d" % (g["lo_in_n"], 100 * g["lo_in_face_p10"], 100 * g["lo_in_face_p50"], g["lo_in_fail"], g["lo_in_n"])
    rows_ = [("**all**", al)] + [("start %s m" % st[1:], g) for st, g in M["by_start"].items()]
    rows_ = [(n_, loin(g)) for n_, g in rows_ if loin(g)]
    if rows_:
        L.append("Step-ups lifted off already inside the 10 cm toe zone (the zone rule does not evaluate them): toe height over the top when "
                 "the toe front reaches the face line (cm), and fails = under top + %.0f cm." % (100 * p["clear"]))
        L.append("")
        L.append("| lift-off inside the zone | n | toe over the top at the face p10 / p50 cm | toe-rule fails at the face |")
        L.append("|---|---|---|---|")
        L += ["| %s | %s |" % (n_, r_) for n_, r_ in rows_]
        L.append("")
    # top support before the step-down (slab19C): toe front past the far edge during each foot's last stance on the top
    def tsup(g):
        if not g.get("dn_top_n"):
            return None
        return "%d | %+.0f / %+.0f | %.0f %% | %.0f %%" % (g["dn_top_n"], 100 * g["dn_top_toe_p50"], 100 * g["dn_top_toe_p90"],
                                                     100 * g["dn_top_over_share"], 100 * g["dn_top_over5_share"])
    rows_ = [("**all**", al)] + [("start %s m" % st[1:], g) for st, g in M["by_start"].items()]
    rows_ = [(n_, tsup(g)) for n_, g in rows_ if tsup(g)]
    if rows_:
        L.append("Top support before step-down: toe front past the far edge during each foot's last stance on the top (median of the 0.2 s "
                 "before its lift-off; cm, + = over the edge). Cleanup target: about -4 cm (foothold centre 16 cm inside the edge).")
        L.append("")
        L.append("| top support before step-down | n | toe past the far edge p50 / p90 cm | share over the edge | share > 5 cm over |")
        L.append("|---|---|---|---|---|")
        L += ["| %s | %s |" % (n_, r_) for n_, r_ in rows_]
        L.append("")
    other = []
    for k in sorted(G):
        if k != main_k:
            other.append("%s: %s" % (k.replace("/", ", ").replace("solid", "3-step stairs").replace("raw", "raw planner").replace("clean", "planner + cleanup"),
                                     summary(G[k]["all"])))
    L += ["- " + o for o in other]
    if "clean" in M:
        c = M["clean"]
        L.append("- cleanup layer: %d foot targets, %d moved (mean shift %.1f cm), %d with no supported spot; planner z vs map z %.1f cm." % (
            c["targets"], c["moved"], 100 * c["mean_shift_m"], c["failed"], 100 * c["mean_abs_dz"]))
    L.append("- pass marks (investigation doc section 3): " + ", ".join("%s %s" % (k.replace("_", " "), "yes" if v else "NO") for k, v in passes.items())
             + "; landing heel past the edge min %s cm, touchdown speed p90 up %s / down %s m/s." % (
                 cm(al["up_heel_margin_min"]), f1(al["up_vtd_p90"]), f1(al["dn_vtd_p90"])))
    if a.note:
        L.append("- " + a.note)
    out = pathlib.Path(a.outdir)
    (out / ("score_%d.md" % a.it)).write_text("\n".join(L) + "\n")
    json.dump(S, open(out / ("score_%d.json" % a.it), "w"), indent=1, default=float)
    print(L[0])


if __name__ == "__main__":
    main()
