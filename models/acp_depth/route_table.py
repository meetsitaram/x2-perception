"""Route success per section from collect.py / probe_routes_perfect.py logs (one line per walked route: "<course> headline <0|1> ...").

    python route_table.py <terrain dir> <name=log> [<name=log> ...]        # markdown table, sections x runs; only routes every run walked
Each cell: passed / walked, then (clean %, mean stumble penalty): clean = passed with no side hit on a 4x4, wedge or stair (scuffs
allowed); penalty = docs/EVAL.md "Side hits and the stumble penalty", mean over the walked routes (user, 2026-11-27: "with minimal
stumbles - we haven't added an evaluation criteria for that").
The first run is the reference (ACP on perfect maps, probe_routes_perfect.py); a student's run on the same --seed walks the same routes."""
import collections, json, os, re, sys
T = ["single_beams", "beam_fields", "beam_pile", "log_corridors", "blocks", "wedges", "wedge_field", "stairs", "nosed_stairs", "real_stairs",
     "stepping_stones", "loose_debris", "gauntlet", "slopes", "tight_spots", "homes", "street_front"]
D = sys.argv[1]; kind = {}
for t in T:
    for x in json.load(open(os.path.join(D, t + ".json")))["tiles"]:
        for i, r in enumerate(x["routes"]):
            k = str(r.get("kind", "")); kind["tp_%s_%s_r%d" % (t, x["tile_id"], i)] = (t, "curved" if k.startswith("curve") else ("turn in place" if r.get("turns_in_place") else "straight legs"))
runs = []
for a in sys.argv[2:]:
    nm, f = a.split("=", 1); res = {}
    for l in open(f):
        m = re.match(r"(tp_\S+) headline (\d).*?clean +(\d+), penalty ([0-9.]+)", l)
        if m and m.group(1) in kind: res[m.group(1)] = (int(m.group(2)) > 0, int(m.group(3)) > 0, float(m.group(4)))
    runs.append((nm, res))
common = set(runs[0][1]);
for _, r in runs[1:]: common &= set(r)
print("| Section | " + " | ".join(n for n, _ in runs) + " |\n|---|" + "---|" * len(runs))
cell = lambda r, keys: "%d / %d (%d %%, %.2f)" % (sum(r[k][0] for k in keys), len(keys), round(100 * sum(r[k][1] for k in keys) / len(keys)),
                                                 sum(r[k][2] for k in keys) / len(keys))
row = lambda label, keys: "| %s | " % label + " | ".join(cell(r, keys) if keys else "-" for _, r in runs) + " |"
for t in T: print(row(t.replace("_", " "), [k for k in common if kind[k][0] == t]))
for q in ("straight legs", "turn in place", "curved"): print(row("*" + q + "*", [k for k in common if kind[k][1] == q]))
print(row("**all**", list(common)))
