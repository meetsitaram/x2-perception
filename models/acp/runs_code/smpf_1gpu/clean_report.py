"""smpf clean-walk window numbers (2026-12-02): python clean_report.py <run dir> it_from it_to -> one JSON line.
walks.jsonl: 4x4 walks = walks with a face crossing (parts.cross > 0): zero-contact share, low-clearance per crossing = sum(cross_clear) /
sum(cross). metrics.jsonl (episode-weighted over the window): success, fall and other failures (timeout / stall: not arrived, not fallen) per
family of interest, approach stall / in-place rates, giant-step share."""
import json, sys
run, a, b = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
FAMS = ("ext_single_beams", "ext_beam_fields", "stairs_up", "stairs_down", "ext_stairs", "ext_nosed_stairs", "ext_real_stairs")
n = z = cr = cl = 0
for l in open(run + "/walks.jsonl"):
    try:
        r = json.loads(l)
    except Exception:
        continue
    if not (a <= r.get("it", -1) < b):
        continue
    p = r.get("parts", {})
    c = p.get("cross", 0.0) or 0.0
    if c > 0:
        n += 1; z += (p.get("contact", 0.0) or 0.0) == 0; cr += c; cl += p.get("cross_clear", 0.0) or 0.0
out = dict(it_from=a, it_to=b, walks_with_crossings=n, zero_contact_share=round(z / max(n, 1), 4), low_clear_per_crossing=round(cl / max(cr, 1e-9), 4))
acc = {f: [0.0, 0.0, 0.0] for f in FAMS}
sc = {}
for l in open(run + "/metrics.jsonl"):
    try:
        r = json.loads(l)
    except Exception:
        continue
    if not (a < r.get("it", r.get("iteration", -1)) <= b):
        continue
    for f in FAMS:
        e = r.get("goal/episodes/" + f) or 0
        if e:
            acc[f][0] += e; acc[f][1] += e * (r.get("goal/success_rate/" + f) or 0); acc[f][2] += e * (r.get("goal/fall_rate/" + f) or 0)
    for k in ("approach/stall_rate", "approach/in_place_rate", "approach/inplace_rate"):
        if r.get(k) is not None:
            s = sc.setdefault(k, [0.0, 0]); s[0] += r[k]; s[1] += 1
for f, (e, s, fl) in acc.items():
    if e:
        out["fam_" + f] = dict(n=int(e), success=round(s / e, 3), fall=round(fl / e, 3), timeout_stall=round(1 - s / e - fl / e, 3))
for k, (s, c) in sc.items():
    out[k.split("/")[-1]] = round(s / c, 4)
print(json.dumps(out))
