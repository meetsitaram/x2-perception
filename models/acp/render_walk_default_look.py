"""eval/render.py chase view with MuJoCo's default look (docs/TROUBLESHOOTING_SIM.md section 11): blue gradient sky, blue checker
floor 2 cm under the tile's ground, no extra light, no shadows. Patches the scene dressing at run time; eval/ code is unchanged.
    python render_default.py RUN_DIR SEED CAPTION OUT_MP4"""
import glob, os, pathlib, sys
import numpy as np
REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "eval"))
import mujoco
import render as RN
import dress as DR
from PIL import Image

_orig = DR.for_course
keep = set()


def for_course(app):
    f = _orig(app)
    if f is None:
        return None

    def g(spec):
        info = f(spec)
        for t in spec.textures:
            if t.name == "sky":
                t.rgb1, t.rgb2, t.width, t.height = [0.3, 0.5, 0.7], [0, 0, 0], 512, 3072
        for m in spec.materials:
            if m.name == "dress_grid_mat":
                m.reflectance, m.specular = 0.2, 0.3
        zone = set(); keep.clear()                                                       # stair_zone: a marker box around a flight, not a solid
        try:
            import ladder
            ttype, tid = DR._tile_of(app)
            D = ladder.terrain_dir(); J = __import__("json").load(open(D / (ttype + ".json")))
            t = [e for e in (J if isinstance(J, list) else J["tiles"]) if e["tile_id"] == tid][0]
            z = np.load(D / (ttype + ".npz")); labs = [str(s) for s in z["labels"]]; i = int(t["index"])
            zone = {"dress_b%d" % k for k in range(int(z["box_start"][i]), int(z["box_start"][i + 1])) if labs[int(z["box_label"][k])] == "stair_zone"}
            keep.update("dress_b%d" % k for k in range(int(z["box_start"][i]), int(z["box_start"][i + 1])) if (not bool(z["box_in_raster"][k]) or "nosing_strip" in labs[int(z["box_label"][k])]) and labs[int(z["box_label"][k])] != "stair_zone")   # boxes the raster cannot hold (overhanging stair boards): drawn
        except Exception as e:
            print("zone lookup failed", e)
        # What is drawn is the physics: the solid floor plates (phys_flat_*, group 0) are the stairs the robot walks on (the export
        # boxes leave out e.g. the bowed bottom steps). The export's non-wall boxes coincide with the plates (z-fighting streaks):
        # not drawn. Plates at ground level get the checker floor; walls stay as render.py draws them (see-through).
        g0 = min((geo.pos[2] + geo.size[2] for geo in spec.geoms if geo.name.startswith("phys_flat_")), default=0.0)
        for geo in spec.geoms:
            if geo.name in zone or (geo.name.startswith("dress_b") and not geo.name.startswith("dress_w") and geo.name not in keep):
                geo.group = 5                                              # not drawn (render.py shows groups 0-2 only)
            if geo.name.startswith("phys_flat_"):
                if geo.pos[2] + geo.size[2] < g0 + 0.01:
                    geo.material, geo.rgba = "dress_grid_mat", [1, 1, 1, 1]
                else:
                    geo.material, geo.rgba = "", [0.66, 0.63, 0.58, 1]
            if geo.name == "dress_floor":
                geo.pos = [geo.pos[0], geo.pos[1], geo.pos[2] - 0.017]      # 2 cm under the ground: no z-fighting with ground boxes
        for li in list(spec.lights):
            li.castshadow = False                                          # no shadow maps: no speckle
            if li.name in ("sun", "fill"):
                li.diffuse, li.specular, li.ambient = [0, 0, 0], [0, 0, 0], [0, 0, 0]
        spec.visual.headlight.ambient = [0.35, 0.35, 0.35]
        spec.visual.headlight.diffuse = [0.55, 0.55, 0.55]
        spec.visual.headlight.specular = [0.05, 0.05, 0.05]
        return info
    return g


DR.for_course = for_course
run, seed, cap, outp = pathlib.Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4]
os.environ.setdefault("RENDER_WALL_ALPHA", "0.9")   # walls drawn nearly solid so their textures show; those in front of the robot still fade
os.environ.setdefault("RENDER_CHASE_DIST", "4.2")
os.environ.setdefault("RENDER_CHASE_ELEV", "-24")
import ladder as L
import re
body, r = run.name[3:].rsplit("_r", 1)                  # tp_<ttype>_<ttype>_L<l>_v<v>_r<k>
ttype = max((f.stem for f in L.terrain_dir().glob("*.json") if body.startswith(f.stem + "_" + f.stem)), key=len)   # tile ids need not end in _L<l>_v<v>
tile_id = body[len(ttype) + 1:]
app = L.tile(run.name, ttype, tile_id, int(r))
p = RN.render(run, seed, "chase", "acp", stills=4, caption=cap, out_path=outp, app=app)
stem = pathlib.Path(outp).stem
st = sorted(glob.glob(str(pathlib.Path(outp).parent / (stem + "_t*.jpg"))))
ims = [np.asarray(Image.open(s).resize((960, 540))) for s in st[:4]]
sheet = np.concatenate([np.concatenate(ims[0:2], 1), np.concatenate(ims[2:4], 1)], 0)
Image.fromarray(sheet).save(str(pathlib.Path(outp).parent / (stem + "_sheet.jpg")), quality=88)
print(p, len(st), "stills")
