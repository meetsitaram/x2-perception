"""smpf (2026-12-02): window numbers of the CURRENT restart segment only (window reports mix in rows of the stopped run past the restart
ckpt). python3 seg_report.py RUN IT_END [IT_FROM]  -> one JSON line: ckpt_report (section 4) + clean_report + Part C sums, computed on
the rows after the last restart (last drop of "it") in metrics.jsonl and walks.jsonl, window [IT_FROM or IT_END-500, IT_END)."""
import json
import os
import subprocess
import sys
import tempfile

run, b = sys.argv[1], int(sys.argv[2])
a = int(sys.argv[3]) if len(sys.argv) > 3 else b - 500
PY = os.path.expanduser("~/acp_env/bin/python")


def seg(path):
    lines, last, start = [], None, 0
    for l in open(path, errors="ignore"):
        try:
            it = json.loads(l).get("it")
        except Exception:
            continue
        if last is not None and it is not None and it < last:
            start = len(lines)
        lines.append(l)
        if it is not None:
            last = it
    return lines[start:]


d = tempfile.mkdtemp(prefix="seg_")
for f in ("metrics.jsonl", "walks.jsonl"):
    open(os.path.join(d, f), "w").writelines(seg(os.path.join(run, f)))
out = {}
r1 = subprocess.run([PY, os.path.join(os.path.dirname(os.path.abspath(__file__)), "ckpt_report.py"), d + "/metrics.jsonl", d + "/walks.jsonl", str(b)], capture_output=True, text=True)
try:
    out.update(json.loads(r1.stdout.strip().splitlines()[-1]))
except Exception:
    out["ckpt_report_err"] = r1.stderr[-300:]
r2 = subprocess.run([PY, os.path.join(os.path.dirname(os.path.abspath(__file__)), "clean_report.py"), d, str(a), str(b)], capture_output=True, text=True)
try:
    out["clean"] = json.loads(r2.stdout.strip().splitlines()[-1])
except Exception:
    out["clean_err"] = r2.stderr[-300:]
ag = ac = tg = tc = an = nr = 0.0
for l in open(d + "/metrics.jsonl"):
    r = json.loads(l)
    if a <= r.get("it", -1) < b and "pq3/alt_graded" in r:
        ag += r["pq3/alt_graded"]; ac += r["pq3/alt_graded"] * r.get("pq3/alt_clean", 0)
        tg += r.get("pq3/top1_graded_at_bad", 0); tc += r.get("pq3/top1_graded_at_bad", 0) * r.get("pq3/top1_clean_at_bad", 0)
        an += r.get("pq3/alt_n", 0); nr += 1
out["alt"] = dict(rows=int(nr), alt_n_per_it=round(an / max(nr, 1), 1), alt_graded=int(ag), alt_clean=round(ac / max(ag, 1), 4),
                  top1_graded_at_bad=int(tg), top1_clean_at_bad=round(tc / max(tg, 1), 4))
subprocess.run(["rm", "-rf", d])
print(json.dumps(out))
