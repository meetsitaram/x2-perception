"""Gate table of the student stairs plan (section 4) from gate_S.sh's runs -> STUDENT/gate/gates.md and VERDICT (first line PASS / FAIL).

  G0 offline   stair-val edge band of the selected student (best.json): |err| p50 <= 2 cm, p90 <= 5 cm, bias >= -1 cm, edge position
               |shift| p50 <= 1.5 cm, p90 <= 3 cm; plus (reported) the robot-mode plan map on the NIST treads (stairs_v4.py maps section)
  G1           NIST stairs up >= 95 % of the climbs that reach the foot, student fixed + vary + pad (150 trials)
  G2           to the end (headline) >= teacher pair on true maps - 5 points (150 vs 150)
  G3 (ours_v4) failures per section, curbs (4x4s) and wedges (ramps): student <= teacher + 2.  The rest of G3 (slab / block-step
               test, garage stairs route, extended_v5 routes 161 + 144) is not run here: marked pending
  G4           student to the tracker only (fixed, 50): stairs up >= 94 %, to the end within 5 points of the teacher fixed
  G5           tread landings with the toe past the next nose (stairs_toe.py): student share <= teacher share (pooled 3 variants)
    python gate_S.py STUDENT_DIR TEACHER_DIR
"""
from __future__ import annotations

import collections
import glob
import json
import math
import os
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def results(D):
    return [r for f in sorted(glob.glob(D + "/part_*/results.json")) for r in json.load(open(f))]


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def stats(R):
    n = len(R); s = sum(bool(r.get("headline_success")) for r in R)
    att = [r for r in R if r["waypoints"] >= 29]; top = [r for r in att if r["waypoints"] >= 30]
    sec = collections.Counter(r.get("stopped_section") for r in R if not r.get("headline_success"))
    return dict(n=n, end=s, end_pct=100 * s / max(1, n), foot=len(att), top=len(top), up_pct=100 * len(top) / max(1, len(att)), sec=dict(sec))


def main():
    S, TD = pathlib.Path(sys.argv[1]), sys.argv[2]
    O = S / "gate"
    var = ("fixed", "vary", "pad")
    sR = {v: results(str(O / ("S_" + v))) for v in var}; tR = {v: results(TD + "/T_" + v) for v in var}
    stR = results(str(O / "St_fixed"))
    sa, ta = stats(sum(sR.values(), [])), stats(sum(tR.values(), []))
    tf, stf = stats(tR["fixed"]), stats(stR)
    G = {}
    b = json.load(open(S / "best.json"))["best"]
    g0 = dict(edge_p50=b.get("edge_p50"), edge_p90=b.get("edge_p90"), edge_bias=b.get("edge_bias"), pos_p50=b.get("pos_p50"), pos_p90=b.get("pos_p90"), epoch=b.get("epoch"))
    g0["pass"] = (g0["edge_p50"] or 99) <= 2 and (g0["edge_p90"] or 99) <= 5 and (g0["edge_bias"] if g0["edge_bias"] is not None else -99) >= -1 \
        and (g0["pos_p50"] or 99) <= 1.5 and (g0["pos_p90"] or 99) <= 3
    G["G0 offline (stair val, cm)"] = g0
    G["G1 NIST stairs up"] = dict(student="%d/%d (%.0f %%)" % (sa["top"], sa["foot"], sa["up_pct"]), teacher="%d/%d (%.0f %%)" % (ta["top"], ta["foot"], ta["up_pct"]),
                                  bar=">= 95 %", passed=sa["up_pct"] >= 95)
    G["G2 to the end"] = dict(student="%d/%d (%.0f %%)" % (sa["end"], sa["n"], sa["end_pct"]), teacher="%d/%d (%.0f %%)" % (ta["end"], ta["n"], ta["end_pct"]),
                              bar="teacher - 5 points", passed=sa["end_pct"] >= ta["end_pct"] - 5)
    g3 = {k: dict(student=sa["sec"].get(k, 0), teacher=ta["sec"].get(k, 0)) for k in ("4x4s", "ramps")}
    G["G3 ours_v4 sections (failures)"] = dict(g3, all_sections_student=sa["sec"], all_sections_teacher=ta["sec"],
                                                passed=all(v["student"] <= v["teacher"] + 2 for v in g3.values()),
                                                pending="slab / block-step test, garage stairs route, extended_v5 routes 161 + 144 (not run by this gate)")
    G["G4 tracker only (fixed)"] = dict(stairs_up="%d/%d (%.0f %%)" % (stf["top"], stf["foot"], stf["up_pct"]), end="%d/%d (%.0f %%)" % (stf["end"], stf["n"], stf["end_pct"]),
                                        teacher_fixed_end="%d/%d (%.0f %%)" % (tf["end"], tf["n"], tf["end_pct"]),
                                        passed=stf["up_pct"] >= 94 and stf["end_pct"] >= tf["end_pct"] - 5)
    PY = os.environ.get("PY", sys.executable)
    toe = {}
    for tag, dirs in (("student", [str(O / ("S_" + v)) for v in var]), ("teacher", [TD + "/T_" + v for v in var]), ("tracker_only", [str(O / "St_fixed")])):
        jf = O / ("toe_%s.json" % tag)
        subprocess.run([PY, str(HERE / "stairs_toe.py"), "--json", str(jf)] + dirs, capture_output=True, text=True)
        L = json.load(open(jf)) if jf.exists() else []
        n = sum(x["tread_landings"] for x in L); k = sum(x["past"] for x in L)
        toe[tag] = dict(landings=n, past=k, share=round(100 * k / max(1, n), 1))
    G["G5 toe past the next nose (tread landings)"] = dict(toe, passed=toe["student"]["share"] <= toe["teacher"]["share"])
    mp = subprocess.run([PY, str(REPO_TOOLS / "stairs_v4.py")] + [str(O / "S_fixed")], capture_output=True, text=True).stdout
    (O / "stairs_v4.txt").write_text(mp)
    G["G0 robot-mode plan map on the treads (reported)"] = [l.strip() for l in mp.splitlines() if "top bias" in l][:15]
    hard = [k for k, v in G.items() if isinstance(v, dict) and "passed" in v]
    fails = [k for k in hard if not G[k]["passed"]] + ([] if g0["pass"] else ["G0 offline"])
    md = ["# Gates: %s (pair %s)" % (S.name, open(S / "pair_it.txt").read().strip() if (S / "pair_it.txt").exists() else "?"), ""]
    for k, v in G.items():
        md.append("- **%s**: %s" % (k, json.dumps(v)))
    md.append("")
    md.append("VERDICT: %s" % ("PASS (ours_v4 gates; G3 rest pending)" if not fails else "FAIL: " + "; ".join(fails)))
    (O / "gates.md").write_text("\n".join(md) + "\n")
    (O / "VERDICT").write_text(("PASS (ours_v4 gates; G3 rest pending)" if not fails else "FAIL: " + "; ".join(fails)) + "\n"
                               + "G1 stairs up %s | G2 end %s vs teacher %s | G4 track-only up %s end %s | G5 toe past %s %% vs teacher %s %%\n" % (
                                   G["G1 NIST stairs up"]["student"], G["G2 to the end"]["student"], G["G2 to the end"]["teacher"],
                                   G["G4 tracker only (fixed)"]["stairs_up"], G["G4 tracker only (fixed)"]["end"], toe["student"]["share"], toe["teacher"]["share"]))
    print(open(O / "VERDICT").read())


REPO_TOOLS = pathlib.Path(__file__).resolve().parents[3] / "eval/out/nist_v4_app_20261206/tools"

if __name__ == "__main__":
    main()
