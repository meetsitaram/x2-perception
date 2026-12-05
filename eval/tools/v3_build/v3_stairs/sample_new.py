"""sample of the NEW training routes (item 6 wb_*, captured stairs, clamped nosed routes on supported tiles) as eval courses:
[type, eval tile id, 0, override{waypoints (tile frame), spawn, tag}], one seed each (coordinator / user 2026-12-04 ~11 pm PT)"""
import json, math, random, collections, sys
sys.path.insert(0, "tools")
G = json.load(open("build/goal_tiles_v5zb_app_rs_v3s_pre2.json"))
REP = json.load(open("build/build_report_v3s.json"))
FAMS = {"ext_wedge_field": "wedge_field", "ext_wedges": "wedges", "ext_single_beams": "single_beams", "ext_beam_fields": "beam_fields"}
X0, TL, YB5 = 40.0, 8.0, 100.04918045759202
ROWS = {("wedge_field", 0): 8, ("wedge_field", 1): 9, ("wedge_field", 2): 10, ("nosed_stairs", "over_and_down"): 5, ("nosed_stairs", "up_to_deck"): 6, ("nosed_stairs", "open_side"): 7}
kinds_n = {t["tile_id"]: t["variant_kind"] for t in json.load(open("terrain_train/nosed_stairs.json"))["tiles"]}
cap_c = {k: v["centre"] for k, v in REP["captured tiles"].items()}
rng = random.Random(20261205)
groups = collections.defaultdict(list)
for t in G["tiles"]:
    f = t["family"]; info = t.get("info") or {}; k = info.get("kind", "")
    if f in FAMS and k.startswith("wb_"):
        groups[(f, k)].append(t)
    elif f == "ext_captured_stairs":
        groups[(f, "near_side" if k.startswith("near") else ("turn" if k.startswith("turn") else k))].append(t)
    elif f == "ext_nosed_stairs" and info.get("support_clamp"):
        groups[(f, "clamped_" + info["support"])].append(t)
N = {"ext_captured_stairs": 10, "ext_nosed_stairs": 10}
courses, meta = [], []
for (f, k), ts in sorted(groups.items()):
    rng.shuffle(ts)
    for t in ts[: N.get(f, 6)]:
        tid = t["info"]["tile_id"]; L = int(t["level"])
        if f in FAMS:
            typ = FAMS[f]; Ls = int(tid.split("_L")[1].split("_")[0]); v = int(tid.rsplit("_v", 1)[1])
            cx = X0 + TL * (Ls % 10) + TL / 2
            cy = YB5 + TL * ROWS[(typ, v)] + TL / 2 if typ == "wedge_field" else TL * math.floor(t["spawn"][1] / TL) + TL / 2
            etid = tid
        elif f == "ext_captured_stairs":
            typ = tid.split("_real")[0]; cx, cy = cap_c[tid]; etid = tid
        else:
            typ = "nosed_stairs_sup"; Ls = int(tid.split("_L")[1].split("_")[0])
            cx, cy = X0 + TL * Ls + TL / 2, YB5 + TL * ROWS[("nosed_stairs", kinds_n[tid])] + TL / 2
            etid = tid.replace("nosed_stairs_", "nosed_stairs_%s_" % ("rail" if t["info"]["support"] == "R" else "wall"))
        R = t["route"]; wps = []
        for j, w in enumerate(R):
            turn = w[4] > 0.5 and j > 0 and math.dist(w[:2], R[j - 1][:2]) < 1e-3
            st = w[4] > 0.5
            wps.append(dict(name="station" if st else None, x=w[0] - cx, y=w[1] - cy, heading_deg=math.degrees(w[3]) if turn else None,
                            hold_s=1.0 if st else 0.0, **({"heading_tol_deg": 20} if turn else {})))
        tag = "nr_%s_%s" % (t["name"].replace("ext5_", "")[:70], f[4:])
        courses.append([typ, etid, 0, dict(waypoints=wps, spawn=[t["spawn"][0] - cx, t["spawn"][1] - cy, math.degrees(t["spawn"][3])], tag=tag)])
        meta.append(dict(tag=tag, family=f, kind=k, name=t["name"]))
json.dump(dict(courses=courses, seed0s=[7000 + 10 * i for i in range(len(courses))]), open("newroutes_plan.json", "w"))
json.dump(meta, open("newroutes_meta.json", "w"), indent=0)
print(len(courses), {"%s|%s" % g: min(len(v), N.get(g[0], 6)) for g, v in sorted(groups.items())})
