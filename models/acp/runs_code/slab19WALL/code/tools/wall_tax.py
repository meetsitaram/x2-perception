"""Reward-hacking table for the wall term (2026-12-07): per family, the wall cost of walking each goal route at 0.4 m/s on its centreline
(route mean cost/s from wall_cover_check x route time) before and after, against the refusal reference (-631: stand / step in place at
the obstacle foot, reward_table_D) and the clean-crossing reference (+499). Usage: python wall_tax.py <cfg> <cover_dir>"""
import glob, json, math, os, sys
cfg, cov = sys.argv[1:3]
c = json.load(open(cfg)); g = c["goal_tiles"]; f = g["file"] if isinstance(g, dict) else g
f = f if os.path.isabs(f) else os.path.join(c["dir"], f)
T = {t["name"]: t for t in json.load(open(f))["tiles"]}
rows = [r for p in glob.glob(cov + "/*/wall_cover.json") for r in json.load(open(p))]
fam = {}
for r in rows:
    t = T[r["tile"]]; P = [t["spawn"][:2]] + [w[:2] for w in t["route"]]
    L = sum(math.dist(a, b) for a, b in zip(P[:-1], P[1:])); sec = L / 0.4 + 2.0 * sum(1 for w in t["route"] if w[4] > 0.5)
    o, n = r["cost_old"]["mean"] * sec, r["cost_new"]["mean"] * sec
    s_old, s_new = r["cost_old"]["spawn"] * sec, r["cost_new"]["spawn"] * sec      # standing at the spawn the whole episode
    F = fam.setdefault(r["fam"], [])
    F.append((o, n, s_old, s_new, r["tile"]))
print("| family | tiles | route wall cost, walking (sum over the route at 0.4 m/s): median / max before | after | standing at the spawn instead: max after | tiles where walking's wall cost exceeds refusal's 631 - 499 gap (1,130) |")
print("|---|---|---|---|---|---|")
for k, F in sorted(fam.items()):
    o = sorted(x[0] for x in F); n = sorted(x[1] for x in F)
    print("| %s | %d | %.0f / %.0f | %.0f / %.0f | %.0f | %d (worst %s) |" % (k, len(F), o[len(o) // 2], o[-1], n[len(n) // 2], n[-1], max(x[3] for x in F),
          sum(x[1] - x[3] > 1130 for x in F), max(F, key=lambda x: x[1] - x[3])[4]))
