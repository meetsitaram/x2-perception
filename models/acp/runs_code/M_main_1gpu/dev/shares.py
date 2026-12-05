"""M_main_1gpu family / ramp-stand shares from the goal file alone (no Dataset): env.py's pattern and data.py's pool and episode-time rules."""
import json, os, sys, math, collections
goal, famw, rep, tv = sys.argv[1], sys.argv[2], int(sys.argv[3]), 0.3
tiles = json.load(open(goal)); tiles = tiles["tiles"] if isinstance(tiles, dict) else tiles
fams = []
for t in tiles:
    if t["family"] not in fams: fams.append(t["family"])
wts = {f: 1 for f in fams}
for kv in famw.split(","):
    f_, w_ = kv.split(":"); assert f_ in wts, f_; wts[f_] = int(w_)
pat = [fi for r in range(max(wts.values())) for fi, f_ in enumerate(fams) if wts[f_] > r]
ng = 6000; cnt = collections.Counter(fams[pat[k % len(pat)]] for k in range(ng))
print("families in the goal file: %d (order may differ from the Dataset's; shares do not depend on it); pattern turns %d; goal envs %d of 12,000" % (len(fams), len(pat), ng))
st = collections.defaultdict(lambda: [0, 0, 0, 0.0, 0.0]); Ts = collections.defaultdict(list); lv = collections.defaultdict(set); l0 = collections.defaultdict(lambda: [0.0, 0.0])
for t in tiles:
    rt = t["route"]; f = t["family"]
    is_turn = any(abs(a[0] - b[0]) < 1e-3 and abs(a[1] - b[1]) < 1e-3 and b[4] > 0.5 for a, b in zip(rt[:-1], rt[1:]))
    rs = f.startswith("ext_rs_") or (t.get("info") or {}).get("kind") == "ramp_stand"
    w = rep if is_turn else 1
    s = st[f]; s[0] += 1; s[1] += is_turn; s[2] += rs; s[3] += w; s[4] += w * rs; lv[f].add(int(t["level"]))
    if int(t["level"]) == 0: l0[f][0] += w; l0[f][1] += w * rs
    pts = [t["spawn"][:2]] + [w_[:2] for w_ in rt]
    L = sum(math.dist(a, b) for a, b in zip(pts[:-1], pts[1:]))
    if rs: Ts[f].append(max(750, int(50 * (L / tv + 2.0 + sum(1 for w_ in rt if w_[4] > 0.5)))) / 50)
tot = 0.0; tot1 = 0.0
for f in ("ext_app_ours", "ext_app_nist", "ext_rs_slopes", "ext_rs_wedges"):
    s = st[f]; e = 100 * cnt[f] / ng; tot += e * s[4] / s[3]; tot1 += e * s[2] / s[0]
    print("  %-14s w %d = %.2f %% of goal envs | routes %4d, turn-rule routes %4d, ramp-stand %4d | ramp-stand draws in family %.1f %% at TURN_REPEAT %d (%.1f %% at 1; level 0 pool: %.1f %%) | levels %d | episode s min/med/max %s" % (
        f, wts[f], e, s[0], s[1], s[2], 100 * s[4] / s[3], rep, 100 * s[2] / s[0], 100 * l0[f][1] / max(l0[f][0], 1), len(lv[f]),
        (min(Ts[f]), sorted(Ts[f])[len(Ts[f]) // 2], max(Ts[f])) if Ts[f] else None))
oth = [f for f in fams if not f.startswith(("ext_app_", "ext_rs_"))]
print("  the other %d families: %.2f %% each" % (len(oth), 100 * cnt[oth[0]] / ng), "| uneven:", sorted(set(cnt[f] for f in oth)))
print("APPARATUS families: %.1f %% of goal envs (%d envs)" % (100 * (cnt["ext_app_ours"] + cnt["ext_app_nist"]) / ng, cnt["ext_app_ours"] + cnt["ext_app_nist"]))
print("RAMP-STAND: families %.1f %% (%d envs) + ramp-stand routes inside the apparatus families = %.1f %% of goal envs at TURN_REPEAT %d (%.1f %% at 1), pooled over levels" % (
    100 * (cnt["ext_rs_slopes"] + cnt["ext_rs_wedges"]) / ng, cnt["ext_rs_slopes"] + cnt["ext_rs_wedges"], tot, rep, tot1))
