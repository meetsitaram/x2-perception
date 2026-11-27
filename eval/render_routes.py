"""Review pictures of the extended map: the X2 standing at a route start on a tile, every route drawn on the terrain.

    MUJOCO_GL=egl PA_TERRAIN_DIR=<extended_v5> python eval/render_routes.py OUT_DIR [--only type,type] [--goal-tiles goal_tiles_v5.json]

Per tile two MuJoCo renders (the eval's own scene: height field, boxes, robot): from straight above and a three-quarter view.
Markers: green ball = start, red ball = end (a 1 s stand), line with arrows = the route in travel direction (one colour per
route), yellow disc with a yellow arrow = turn in place (the arrow is the heading to face). With --goal-tiles (the ACP import's
output) only the routes that go into ACP's training are drawn for the types it lists; otherwise all routes of the tile.
One sheet per type: OUT_DIR/<type>.jpg. Made for the user's review before the ACP launch (2026-11-26)."""
import argparse, json, math, os, pathlib, sys
import numpy as np
import mujoco
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import ladder as L
import x2 as X
from PIL import Image, ImageDraw, ImageFont

COLS = [(0.12, 0.47, 0.90), (0.95, 0.35, 0.10), (0.55, 0.20, 0.80), (0.05, 0.65, 0.60), (0.90, 0.10, 0.45), (0.45, 0.45, 0.10),
        (0.10, 0.30, 0.55), (0.75, 0.50, 0.05), (0.30, 0.65, 0.15), (0.60, 0.10, 0.10), (0.35, 0.35, 0.85), (0.85, 0.25, 0.70)]
OLD = ["single_beams", "beam_fields", "blocks", "wedges", "tight_spots", "log_corridors", "homes", "street_front", "stairs"]
NEW = ["stepping_stones", "nosed_stairs", "wedge_field", "beam_pile", "real_stairs", "loose_debris", "gauntlet", "slopes"]


def geom(scn, typ, size, pos, mat, rgba):
    if scn.ngeom >= scn.maxgeom: return None
    g = scn.geoms[scn.ngeom]; scn.ngeom += 1
    mujoco.mjv_initGeom(g, typ, np.array(size, float), np.array(pos, float), np.array(mat, float).ravel(), np.array(rgba, np.float32))
    return g


def link(scn, typ, width, a, b, rgba):
    g = geom(scn, typ, [0, 0, 0], [0, 0, 0], np.eye(3), rgba)
    if g is not None: mujoco.mjv_connector(g, typ, width, np.array(a, float), np.array(b, float))


def draw_routes(scn, routes, top):
    I = np.eye(3)
    for n, r in enumerate(routes):
        c = COLS[n % len(COLS)]; rgba = (*c, 1.0)
        pts = [r["start"][:2]] + [w[:2] for w in r["waypoints"]]
        turns = sorted(r.get("turns_in_place", []), key=lambda u: u["after_waypoint"])
        lift = 0.05 + 0.012 * (n % 6)                                # routes sharing a line stay apart
        P = []
        for a, b in zip(pts[:-1], pts[1:]):
            m = max(1, int(math.dist(a, b) / 0.12))
            P += [(a[0] + (b[0] - a[0]) * j / m, a[1] + (b[1] - a[1]) * j / m) for j in range(m)]
        P.append(tuple(pts[-1]))
        Z = [top(x, y) + lift for x, y in P]
        for k in range(len(P) - 1):
            link(scn, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.012, (*P[k], Z[k]), (*P[k + 1], Z[k + 1]), rgba)
            if k % 6 == 3:                                           # an arrow head every ~0.7 m
                dx, dy = P[k + 1][0] - P[k][0], P[k + 1][1] - P[k][1]; q = math.hypot(dx, dy) or 1.0
                link(scn, mujoco.mjtGeom.mjGEOM_ARROW, 0.035, (*P[k], Z[k] + 0.01), (P[k][0] + dx / q * 0.22, P[k][1] + dy / q * 0.22, Z[k + 1] + 0.01), rgba)
        geom(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [0.07, 0, 0], (*P[0], Z[0] + 0.03), I, (0.1, 0.8, 0.2, 1))
        geom(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [0.07, 0, 0], (*P[-1], Z[-1] + 0.03), I, (0.9, 0.1, 0.1, 1))
        for u in turns:
            at = u.get("at") or pts[u["after_waypoint"] + 1]
            z = top(*at) + lift + 0.02; f = math.radians(u["face_deg"])
            geom(scn, mujoco.mjtGeom.mjGEOM_CYLINDER, [0.10, 0.008, 0], (*at, z), I, (1.0, 0.85, 0.0, 1))
            link(scn, mujoco.mjtGeom.mjGEOM_ARROW, 0.04, (*at, z + 0.02), (at[0] + 0.32 * math.cos(f), at[1] + 0.32 * math.sin(f), z + 0.02), (1.0, 0.85, 0.0, 1))


def render_tile(ttype, t, z, routes, size=560):
    i = t["index"]; ht = z["height_top"][i]
    hf = z["height"][i]
    def top(x, y):                                             # the walked surface: the top, except under tall things (door headers, walls)
        a_, b_ = int(np.clip(round((x + 3.99) / 0.02), 0, 399)), int(np.clip(round((y + 3.99) / 0.02), 0, 399))
        return float(hf[a_, b_] if ht[a_, b_] - hf[a_, b_] > 0.45 else ht[a_, b_])
    course = L.tile("review", ttype, t["tile_id"], 0)
    x = X.build(course, render_size=(size * 2, size))
    m = x.model; d = mujoco.MjData(m)
    # even light for a review picture: one slanted directional light with shadows (relief reads from above), no glare
    m.vis.headlight.ambient[:] = 0.30; m.vis.headlight.diffuse[:] = 0.0; m.vis.headlight.specular[:] = 0.0
    for k in range(m.nlight):
        m.light_type[k] = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL; m.light_dir[k] = np.array([0.45, 0.35, -0.82]); m.light_diffuse[k] = (0.62 if k == 0 else 0.0)
        m.light_specular[k] = 0.0; m.light_castshadow[k] = 1; m.light_ambient[k] = 0.0
    m.mat_specular[:] = 0.0; m.mat_shininess[:] = 0.0; m.geom_matid[x.terrain_geom] = -1; m.geom_rgba[x.terrain_geom] = [0.72, 0.66, 0.55, 1.0]; m.mat_emission[:] = 0.0
    r0 = routes[0] if routes else t["routes"][0]
    sx, sy, yaw = r0["start"]
    d.qpos[:3] = [sx, sy, 2.5]; d.qpos[3:7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]; d.qpos[x.qadr] = x.plant["default_q"]
    mujoco.mj_forward(m, d)
    feet = [g for g in range(m.ngeom) if m.geom_bodyid[g] in x.foot_ids and m.geom_contype[g]]
    low = min(d.geom_xpos[g][2] - m.geom_size[g][0] for g in feet)
    d.qpos[2] -= low - max(top(sx, sy), float(course.height(sx, sy))) - 0.003
    mujoco.mj_forward(m, d)
    opt = mujoco.MjvOption()
    for g, on in enumerate((0, 1, 1, 0, 1, 1)): opt.geomgroup[g] = on
    ren = mujoco.Renderer(m, size, size, max_geom=20000)
    out = []
    for az, el, dist, look in ((90, -89.9, 10.2, (0, 0, 0.2)), (math.degrees(yaw) + 32, -27, 9.6, (sx * 0.35, sy * 0.35, 0.3))):   # above; from behind the robot along route 0
        cam = mujoco.MjvCamera(); cam.azimuth, cam.elevation, cam.distance = az, el, dist; cam.lookat[:] = look
        ren.update_scene(d, camera=cam, scene_option=opt)
        draw_routes(ren.scene, routes, top)
        out.append(ren.render().copy())
    ren.close()
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--only", default=""); ap.add_argument("--goal-tiles", default="")
    ap.add_argument("--levels", default=""); a = ap.parse_args()
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    D = L.terrain_dir()
    sel = {}
    if a.goal_tiles:
        for g in json.load(open(a.goal_tiles))["tiles"]:
            if g["name"].startswith("ext5_"):
                tid, ri = g["name"][5:].rsplit("_r", 1); sel.setdefault(tid, set()).add(int(ri))
    try: font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 18)
    except Exception: font = ImageFont.load_default()
    for ttype in [s for s in a.only.split(",") if s] or OLD + NEW:
        J = json.load(open(D / (ttype + ".json")))["tiles"]; z = np.load(D / (ttype + ".npz"))
        new = ttype in NEW
        levels = [int(v) for v in a.levels.split(",")] if a.levels else ([0, 4, 9] if new else [0, 3, 6, 9])
        kinds = sorted({str(t.get("variant_kind")) if t.get("variant_kind") else "v%d" % t["variant"] for t in J}) if (new or ttype == "stairs") else ["first"]
        rows = []
        for kd in kinds:
            for lv in levels:
                c = [t for t in J if t["level"] == lv and t["routes"] and (kd == "first" or (str(t.get("variant_kind")) if t.get("variant_kind") else "v%d" % t["variant"]) == kd)]
                if not c: continue
                t = c[0]
                routes = [r for k, r in enumerate(t["routes"]) if (t["tile_id"] not in sel or k in sel[t["tile_id"]])] if sel.get(t["tile_id"]) else t["routes"]
                a_, b_ = render_tile(ttype, t, z, routes)
                im = Image.fromarray(np.concatenate((a_, b_), 1)); dr = ImageDraw.Draw(im)
                nt = sum(len(r.get("turns_in_place", [])) for r in routes)
                txt = "%s   level %d   %d routes drawn%s%s" % (t["tile_id"], lv, len(routes), (" of %d" % len(t["routes"])) if len(routes) != len(t["routes"]) else "",
                                                             ("   %d turns in place" % nt) if nt else "")
                dr.rectangle([0, 0, im.width, 26], fill=(255, 255, 255)); dr.text((6, 3), txt, fill=(0, 0, 0), font=font)
                rows.append(im); print(ttype, t["tile_id"], len(routes), flush=True)
        if not rows: continue
        W = rows[0].width; ncol = 2 if len(rows) > 3 else 1
        nrow = math.ceil(len(rows) / ncol)
        sheet = Image.new("RGB", (W * ncol, rows[0].height * nrow + 34), (255, 255, 255))
        ImageDraw.Draw(sheet).text((8, 6), "%s: left = from above, right = three-quarter view. green = start, red = end, arrows = travel direction, yellow = turn in place (arrow = heading to face)" % ttype, fill=(0, 0, 0), font=font)
        for k, im in enumerate(rows):
            sheet.paste(im, ((k % ncol) * W, 34 + (k // ncol) * im.height))
        sheet.save(out / (ttype + ".jpg"), quality=88)


if __name__ == "__main__":
    main()
