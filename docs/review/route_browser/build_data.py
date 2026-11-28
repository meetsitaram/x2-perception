"""Data for the route browser (docs/review/route_browser/index.html; https://claude.ai/artifact/Dw8w25hnM2DXuvGrXgPzQq).

    python3 build_data.py <extended_v5 dir> [acp goal_tiles_v5.json]     # writes routes.json and sprites/<type>.jpg here

Per tile: a shaded top view (sprites, 320 px a tile, 10 a row) and its routes with motion labels computed from the route's shape
(turn angles between legs) and the walked surface under it (height_top, the floor raster under anything tall). With the ACP
import's goal_tiles_v5.json the new sections' routes are marked selected / not selected for training."""
import json, math, sys, collections, pathlib
import numpy as np
from PIL import Image
HERE = pathlib.Path(__file__).resolve().parent
D = sys.argv[1].rstrip("/") + "/"
TYPES = ["single_beams", "beam_fields", "beam_pile", "log_corridors", "blocks", "wedges", "wedge_field", "stairs", "nosed_stairs", "real_stairs",
         "stepping_stones", "loose_debris", "gauntlet", "slopes", "tight_spots", "homes", "street_front"]
GROUP = dict(single_beams="4x4s and logs", beam_fields="4x4s and logs", beam_pile="4x4s and logs", log_corridors="4x4s and logs", blocks="Blocks",
             wedges="Wedges and ramps", wedge_field="Wedges and ramps", stairs="Stairs", nosed_stairs="Stairs", real_stairs="Stairs",
             stepping_stones="Gaps and drops", loose_debris="Loose debris", gauntlet="Obstacle course", slopes="Slopes and hills", tight_spots="Indoor and tight", homes="Indoor and tight", street_front="Street")
NEW = {"stepping_stones", "nosed_stairs", "wedge_field", "beam_pile", "real_stairs", "loose_debris", "gauntlet", "slopes"}
sel = collections.defaultdict(set)
if len(sys.argv) > 2:
    for g in json.load(open(sys.argv[2]))["tiles"]:
        if g["name"].startswith("ext5_"):
            tid, ri = g["name"][5:].rsplit("_r", 1); sel[tid].add(int(ri))
PX = 320
def shade(ht):
    h = ht.T[::-1]
    gy, gx = np.gradient(h, 0.02)
    hs = np.clip(0.72 + 0.55 * (-gx * 0.6 + gy * 0.6) / np.sqrt(1 + gx * gx + gy * gy), 0.25, 1.15)
    t = np.clip(np.sqrt(np.clip(h, 0, 2.5) / 1.6), 0, 1)[..., None]
    lo, mid, hi = np.array([150, 158, 150.]), np.array([214, 196, 150.]), np.array([150, 96, 60.])
    col = np.where(t < 0.5, lo + (mid - lo) * (t * 2), mid + (hi - mid) * ((t - 0.5) * 2))
    return np.clip(col * hs[..., None], 0, 255).astype(np.uint8)
def wrap(a): return (a + 180) % 360 - 180
tiles = []; stats = collections.Counter()
for typ in TYPES:
    J = json.load(open(D + typ + ".json"))["tiles"]; Z = np.load(D + typ + ".npz")
    cols = 10; rows = math.ceil(len(J) / cols)
    sheet = Image.new("RGB", (cols * PX, rows * PX))
    for n, t in enumerate(J):
        ht, hf = Z["height_top"][t["index"]], Z["height"][t["index"]]
        sheet.paste(Image.fromarray(shade(ht)).resize((PX, PX), Image.LANCZOS), ((n % cols) * PX, (n // cols) * PX))
        def top(x, y):
            a, b = int(np.clip(round((x + 3.99) / 0.02), 0, 399)), int(np.clip(round((y + 3.99) / 0.02), 0, 399))
            return float(hf[a, b] if ht[a, b] - hf[a, b] > 0.45 else ht[a, b])
        R = []
        for k, r in enumerate(t["routes"]):
            pts = [r["start"][:2]] + [w[:2] for w in r["waypoints"]]
            tip = r.get("turns_in_place", [])
            hd = [math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])) for a, b in zip(pts[:-1], pts[1:]) if math.dist(a, b) > 1e-6]
            tr = [abs(wrap(b - a)) for a, b in zip(hd[:-1], hd[1:])]
            S, M = sum(tr), max(tr, default=0.0)
            zs = []
            for a, b in zip(pts[:-1], pts[1:]):
                m = max(1, int(math.dist(a, b) / 0.06))
                zs += [top(a[0] + (b[0] - a[0]) * j / m, a[1] + (b[1] - a[1]) * j / m) for j in range(m)]
            zs.append(top(*pts[-1])); zs = np.array(zs)
            zmed = np.array([np.median(zs[max(0, i - 3):i + 4]) for i in range(len(zs))])
            up, down = float(zmed.max() - zmed[0]), float(zmed.max() - zmed[-1])
            tags = []
            if tip: tags.append("turn in place")
            if S < 20: tags.append("straight")
            elif M < 50 and sum(1 for v in tr if v >= 5) >= 3: tags.append("curve or winding")
            if M >= 150 or (math.dist(pts[0], pts[-1]) < 0.5 and len(pts) > 2): tags.append("about-turn")
            elif M >= 70: tags.append("sharp turn (70 deg+)")
            elif M >= 30 and "curve or winding" not in tags: tags.append("corner turn (30-70 deg)")
            if up >= 0.1 and down >= 0.1: tags.append("up and down")
            elif up >= 0.1: tags.append("climb")
            elif float(zmed[0] - zmed.min()) >= 0.1: tags.append("descent")
            else: tags.append("level ground")
            if float(np.abs(np.diff(zs)).max(initial=0)) >= 0.04 and "level ground" in tags: tags.append("steps over obstacles")
            kind = r.get("kind") or "base"
            if kind.startswith("curve_"):
                tags = [g for g in tags if g not in ("straight", "corner turn (30-70 deg)", "sharp turn (70 deg+)")]
                if "curve or winding" not in tags: tags.insert(0, "curve or winding")
                if kind in ("curve_loop", "curve_spiral"): tags.insert(1, "loop or spiral")
                if kind == "curve_U" and "about-turn" not in tags: tags.insert(1, "about-turn")
                if kind == "curve_weave": tags.insert(1, "weave")
            s = (k in sel[t["tile_id"]]) if (typ in NEW and sel) else None
            pp = []                                                 # the drawn line: turn spots inserted where they lie on a leg
            for q in range(len(pts)):
                pp.append([round(v, 2) for v in pts[q]])
                for u in sorted((u for u in tip if "at" in u and u["after_waypoint"] + 1 == q), key=lambda u: math.dist(u["at"], pts[q])):
                    pp.append([round(v, 2) for v in u["at"]])
            orig = typ not in NEW and not kind.startswith("curve_") and kind != "turn_in_place"   # on the map before 2026-11-26
            R.append(dict(p=pp, k=kind, g=tags, o=orig, len=round(sum(math.dist(a, b) for a, b in zip(pts[:-1], pts[1:])), 1),
                          mt=round(M), ts=round(S), up=round(up, 2), dn=round(float(zmed[0] - zmed.min()), 2), s=s,
                          tip=[dict(at=[round(v, 2) for v in (u.get("at") or pts[u["after_waypoint"] + 1])], f=u["face_deg"]) for u in tip]))
            for g in tags: stats[g] += 1
        re = t.get("realised", {}); s_ = re.get("stairs", {})
        if typ in ("stairs", "nosed_stairs"):
            info = "rise %.0f cm, run %.0f cm, %s steps" % (100 * s_.get("rise", 0), 100 * s_.get("run", 0), s_.get("steps", "?"))
            if typ == "nosed_stairs": info += ", nosing %.1f cm" % (100 * s_.get("nosing", 0))
        elif typ == "real_stairs": info = ", ".join("%s %s" % (k.replace("_", " "), v) for k, v in s_.items() if k != "kind")
        elif typ == "stepping_stones": info = "drop %.2f m, %d stones, smallest top %.0f x %.0f cm" % (re["drop_m"], re["primitive_counts"]["stone"], 100 * re["min_stone_top_m"][0], 100 * re["min_stone_top_m"][1])
        elif typ == "wedge_field": info = "%dx%d wedges to %.0f cm, ramp %.0f cm high, %d trap gaps" % (re["cells"], re["cells"], 100 * max(w["height"] for w in re["wedges"]), 100 * re["hump"]["height"], len(re["trap_gaps"]))
        elif typ == "loose_debris": info = "%d loose pieces, %.0f kg in all (%.1f-%.1f kg each), %d that roll" % (re["pieces"], re["total_mass_kg"], re["lightest_kg"], re["heaviest_kg"], re["rolling"])
        elif typ == "slopes": q = re["slopes"]; info = "%s: %.2f m high, typical slope %.0f deg" % (q["kind"].replace("_", " "), q["max_height"], q["slope_deg_p50"]) + (", up %.0f / down %.0f deg, cross fall %.1f deg" % (q["up_deg"], q["down_deg"], abs(q["cross_fall_deg"])) if "up_deg" in q else ", cross slope %.0f deg" % abs(q["cross_slope_deg"]) if "cross_slope_deg" in q else "")
        elif typ == "beam_pile": info = "%d 4x4s, %d resting on others, top %.0f cm" % (len(re["beams"]), re["lifted"], 100 * re["max_top_m"])
        else: info = "highest point %.2f m" % t.get("top_height_max_m", 0)
        tiles.append(dict(id=t["tile_id"], t=typ, grp=GROUP[typ], lv=t["level"], v=t["variant"], vk=t.get("variant_kind"), i=n, info=info, new=typ in NEW, r=R))
    sheet.save(HERE / "sprites" / (typ + ".jpg"), quality=72, optimize=True)
    print(typ, len(J), sum(len(t["routes"]) for t in J), flush=True)
with open(HERE / "routes.json", "w") as f:
    f.write("[\n" + ",\n".join(json.dumps(t, separators=(",", ":")) for t in tiles) + "\n]\n")
print(dict(stats))
