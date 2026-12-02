"""Window summary of the buffer-zone metrics in a run's metrics.jsonl (acp/zones.py): per goal family, crossing-weighted means over an
iteration range, plus goal success and stairs guards; the cumulative toe-to-face histogram from zone_state.json.

    python3 tools/zone_summary.py <run_dir> [--from IT] [--to IT]
"""
import argparse
import json
import os
import statistics

ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("--from", dest="lo", type=int, default=0)
ap.add_argument("--to", dest="hi", type=int, default=10**9)
a = ap.parse_args()
rows = [json.loads(l) for l in open(os.path.join(a.run, "metrics.jsonl"))]
rows = [r for r in rows if a.lo <= r["it"] <= a.hi]
fams = sorted({k.split("/", 2)[2] for r in rows for k in r if k.startswith("zone/crossings/")})
print(f"iterations {rows[0]['it']}-{rows[-1]['it']} ({len(rows)}), stage {sorted({r.get('zone/stage') for r in rows})}, iter_s {statistics.mean(r['iter_s'] for r in rows):.2f}")
ge = sum(r.get("goal/episodes", 0) for r in rows)
print(f"goal success {sum(r['goal/success'] * r.get('goal/episodes', 0) for r in rows) / max(ge, 1):.3f} over {ge} episodes")
cols = ("cross", "w05", "w10", "w15", "m_toe", "m_toe_p10", "m_heel", "strike/x", "trip/x", "lift_df", "lift_p50", "lift_p10", "td_p05", "td_p10", "td_p50", "td<5cm", "on_top", "clean", "low", "failed", "still", "succ", "lvl")
print("family".ljust(22) + " ".join(c.rjust(8) for c in cols))


def wmean(key, sfx, wkey):
    num = den = 0.0
    for r in rows:
        v, w = r.get(key + sfx), r.get(wkey + sfx, 0) or 0
        if v is not None and w:
            num += v * w; den += w
    return num / den if den else None


def med(key, sfx):
    v = [r[key + sfx] for r in rows if r.get(key + sfx) is not None]
    return statistics.median(v) if v else None


for f in [""] + fams:
    sfx = "/" + f if f else ""
    cr = sum(r.get("zone/crossings" + sfx, 0) for r in rows)
    vals = [cr, wmean("zone/cross_within_05cm", sfx, "zone/crossings"), wmean("zone/cross_within_10cm", sfx, "zone/crossings"),
            wmean("zone/cross_within_15cm", sfx, "zone/crossings"), wmean("zone/margin_toe_mean", sfx, "zone/crossings"), med("zone/margin_toe_p10", sfx),
            med("zone/margin_heel_mean", sfx), wmean("zone/strikes_per_crossing", sfx, "zone/crossings"), wmean("zone/trips_per_crossing", sfx, "zone/crossings"),
            med("zone/lift_toe_to_face_mean", sfx), med("zone/lift_toe_to_face_p50", sfx),
            med("zone/lift_toe_to_face_p10", sfx), med("zone/touch_toe_to_face_p05", sfx), med("zone/touch_toe_to_face_p10", sfx),
            med("zone/touch_toe_to_face_p50", sfx), med("zone/touch_within_05cm", sfx), wmean("zone/landed_on_top_share", sfx, "zone/landings_after_crossing"),
            wmean("zone/grade_clean", sfx, "zone/crossings"), wmean("zone/grade_low_quality", sfx, "zone/crossings"),
            wmean("zone/grade_failed", sfx, "zone/crossings"), med("zone/still_share", sfx)]
    if f:
        e = sum(r.get("goal/episodes/" + f, 0) for r in rows)
        vals += [sum(r.get("goal/success_rate/" + f, 0) * r.get("goal/episodes/" + f, 0) for r in rows) / e if e else None, med("goal/level/", f)]
    else:
        vals += [None, None]
    print((f or "ALL").ljust(22) + " ".join(("-" if v is None else (f"{v:d}" if isinstance(v, int) else f"{v:.3f}")).rjust(8) for v in vals))
p = os.path.join(a.run, "zone_state.json")
if os.path.exists(p):
    st = json.load(open(p))
    h = st.get("hist")
    if h:
        td = h[0]; n = sum(td); c = 0
        print("cumulative touchdown toe-to-face histogram (cm: share, cumulative):", n, "touchdowns with a face within 40 cm")
        print(" ".join(f"{i}:{td[i] / n:.3f}/{(c := c + td[i]) / n:.2f}" for i in range(16)))
    print("history:", [(x.get("it"), x.get("action")[:80]) for x in st.get("history", [])][-6:])
