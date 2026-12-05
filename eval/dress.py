"""Scene dressing for renders only (eval monitor, 2026-11-14, user: renders "not the true color of the apparatus or extended map
- too much saturation and single colored").

    x = X.build(app, wall_alpha=0.30, render_size=size, dress=dress.for_course(app))

Adds visual-only geoms (contype 0, conaffinity 0, group 0) before compile; the physics height field and wall boxes stay in the
model unchanged (render.py hides their groups 4 and 5 when a scene is dressed, so the depth rays of the adapters, which use
groups 1, 4 and 5, see exactly what they saw before).
  apparatus 'ours': every visible geom of the apparatus's own MJCF (loco-manip-apparatus sim/scene_x2_env_mobility.xml, the
          source of the eval raster and of cad_walls.json, same frame) with its own material (pine, cedar stain, birch, OSB,
          plywood textures, paint, galvanised steel ...). Not drawn: the robot, the loose manipulation props (totes, crates,
          bulbs, drill: free bodies, not part of the eval physics) (the venue floor is redrawn with its own dark blue checker).
  extended-map tile (ladder:...): every box and mesh of the tile's export (the physics primitives) in a muted colour per
          primitive class (stair treads, stair walls, posts / rails, wedges, beams / logs, blocks, homes furniture, walls).
Floor everywhere: the venue floor of the apparatus MJCF (dark blue checker, as in the user's earlier SuperMimic renders).
Lighting (both, and the flat plane): headlight ambient 0.30 / diffuse 0.32, one sun 0.42 with soft shadows, low specular.
"""
from __future__ import annotations

import json
import math
import os
import pathlib
import re

import mujoco
import numpy as np

APP_SCENE = pathlib.Path(os.environ.get("APPARATUS_SCENE", r"C:\Users\PC\projects\loco-manip-apparatus\sim\scene_x2_env_mobility.xml"))
GRID = dict(rgb1=[0.2, 0.3, 0.4], rgb2=[0.1, 0.2, 0.3], markrgb=[0.8, 0.8, 0.8])   # the venue floor of the apparatus MJCF (user's earlier renders)

# extended map: label (prefix match, first hit wins) -> rgba; muted, realistic material colours
TILE_RGBA = [
    ("ground", None),                                    # neutral grid material
    ("stair_step", [0.66, 0.53, 0.38, 1]),               # oak treads
    ("stair_side:wall", [0.80, 0.78, 0.73, 1]),          # painted stair wall
    ("stair_side:handrail", [0.60, 0.61, 0.62, 1]),      # brushed steel
    ("stair_side:post", [0.40, 0.30, 0.21, 1]),          # walnut posts
    ("ring_sector", [0.66, 0.65, 0.62, 1]),              # concrete amphitheatre seats
    ("wedge", [0.76, 0.64, 0.47, 1]),                    # plywood ramps
    ("rail_fence:post", [0.45, 0.37, 0.28, 1]),          # weathered fence
    ("rail_fence:rail", [0.52, 0.43, 0.32, 1]),
    ("brace_stand:board", [0.79, 0.67, 0.48, 1]),        # pine
    ("brace_stand", [0.58, 0.47, 0.34, 1]),
    ("beam_support", [0.36, 0.28, 0.21, 1]),
    ("beam", [0.55, 0.40, 0.27, 1]),                     # 4x4 / log
    ("corridor_side:wall", [0.76, 0.73, 0.66, 1]),
    ("corridor_side", [0.42, 0.33, 0.25, 1]),
    ("chair", [0.44, 0.31, 0.22, 1]),                    # homes furniture
    ("table", [0.63, 0.49, 0.34, 1]),
    ("door_leaf", [0.58, 0.44, 0.31, 1]),
    ("door_header", [0.86, 0.85, 0.82, 1]),
    ("wall", [0.84, 0.82, 0.77, 1]),                     # painted interior wall
    ("cylinder", [0.48, 0.50, 0.52, 1]),
    ("box", [0.63, 0.50, 0.34, 1]),                      # cardboard
]
BLOCK_RGBA = {"homes": [0.43, 0.47, 0.54, 1], "street_front": [0.60, 0.59, 0.56, 1]}   # sofas / kerbs; elsewhere concrete
BLOCK_DEFAULT = [0.62, 0.61, 0.58, 1]
WALL_WORDS = ("wall", "post", "rail", "fence", "brace", "door", "header", "corridor_side")


def lighting(spec):
    spec.visual.headlight.ambient = [0.25, 0.25, 0.25]       # the apparatus MJCF's headlight, specular down
    spec.visual.headlight.diffuse = [0.38, 0.38, 0.38]
    spec.visual.headlight.specular = [0.02, 0.02, 0.02]
    spec.visual.map.znear = 0.002                        # near clip (fraction of the extent) small enough for the chest camera
    for li in spec.lights:
        if li.name == "sun":
            li.diffuse = [0.42, 0.42, 0.41]
            li.specular = [0.04, 0.04, 0.04]
            li.ambient = [0.0, 0.0, 0.0]
        if li.name == "tracking":                            # the robot MJCF's spot over the robot: it blew out the floor under it
            li.diffuse = [0.18, 0.18, 0.18]
            li.specular = [0.0, 0.0, 0.0]
    spec.worldbody.add_light(name="fill", pos=[12, 8, 10], dir=[-0.4, -0.3, -1], diffuse=[0.22, 0.22, 0.22], specular=[0, 0, 0],
                             castshadow=False, type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)


def _grid_material(spec):
    spec.add_texture(name="dress_grid", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                     mark=mujoco.mjtMark.mjMARK_EDGE, width=300, height=300, **GRID)
    m = spec.add_material(name="dress_grid_mat", texuniform=True, texrepeat=[5, 5], specular=0.05, shininess=0.1, reflectance=0.12)
    m.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "dress_grid"
    return "dress_grid_mat"


def _geom(spec, name, gtype, size, pos, quat, rgba=None, material=None, mesh=None):
    g = spec.worldbody.add_geom(name=name, type=gtype, size=list(size), pos=list(pos), quat=list(quat))
    if mesh is not None:
        g.meshname = mesh
    if material:
        g.material = material
    elif rgba is not None:
        g.rgba = list(rgba)
    g.contype, g.conaffinity, g.group = 0, 0, 0
    g.density = 0.0
    return g


class Info:
    def __init__(self, kind, walls, note):
        self.kind, self.wall_names, self.note = kind, walls, note

    def finish(self, m):
        self.walls = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in self.wall_names}
        self.ids = {g for g in range(m.ngeom) if m.geom(g).name.startswith("dress_")}
        return self


def apparatus(spec, app):
    lighting(spec)
    src = mujoco.MjModel.from_xml_path(str(APP_SCENE))
    ssp = mujoco.MjSpec.from_file(str(APP_SCENE))
    d = mujoco.MjData(src)
    mujoco.mj_forward(src, d)
    walls_ids = {int(b["geom"]) for b in app.boxes if "geom" in b}
    free = {src.jnt_bodyid[j] for j in range(src.njnt) if src.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE}
    root = src.body_rootid[src.geom_bodyid]
    tex = {t.name: t.file for t in ssp.textures if t.file}
    mats = {}
    for mt in ssp.materials:
        if not mt.name.startswith("m_"):
            continue
        t = mt.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB]
        kw = dict(rgba=list(mt.rgba), specular=0.08, shininess=0.15, reflectance=0.0)
        nm = spec.add_material(name="dress_" + mt.name, **kw)
        if t and t in tex:
            spec.add_texture(name="dress_" + t, type=mujoco.mjtTexture.mjTEXTURE_2D, file=tex[t])
            nm.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "dress_" + t
            nm.texuniform, nm.texrepeat = bool(mt.texuniform), list(mt.texrepeat)
        mats[mt.name] = "dress_" + mt.name
    grid = _grid_material(spec)
    walls, n = [], 0
    for g in range(src.ngeom):
        if src.geom_group[g] > 2 or root[g] in free:
            continue
        mid = src.geom_matid[g]
        mname = src.material(mid).name if mid >= 0 else None
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, d.geom_xmat[g])
        if src.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE:          # the venue floor: neutral grid at its height
            _geom(spec, "dress_floor", mujoco.mjtGeom.mjGEOM_PLANE, [30, 30, 0.1], d.geom_xpos[g], [1, 0, 0, 0], material=grid)
            continue
        rgba = src.geom_rgba[g] if mname is None else None
        if rgba is not None and rgba[3] < 0.05:
            continue
        name = ("dress_w_%d" if g in walls_ids else "dress_%d") % g
        mesh = None
        if src.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            k = src.geom_dataid[g]
            va, vn = src.mesh_vertadr[k], src.mesh_vertnum[k]
            fa, fn = src.mesh_faceadr[k], src.mesh_facenum[k]
            mesh = "dress_mesh_%d" % g
            spec.add_mesh(name=mesh, uservert=src.mesh_vert[va:va + vn].ravel().tolist(), userface=src.mesh_face[fa:fa + fn].ravel().tolist())
        _geom(spec, name, src.geom_type[g], src.geom_size[g], d.geom_xpos[g], q, rgba=rgba, material=mats.get(mname), mesh=mesh)
        if g in walls_ids:
            walls.append(name)
        n += 1
    return Info("apparatus", walls, "apparatus drawn from its own MJCF and materials (%d geoms; robot, loose props and the venue floor colour left out; floor = the venue's dark blue checker)" % n)


def _tile_of(course):
    tid = course.route.get("tile")
    m = re.match(r"^(.*)_L\d+_v\d+$", str(tid))
    if m:
        import ladder
        if (ladder.terrain_dir() / (m.group(1) + ".json")).exists():
            return m.group(1), tid
        # 2026-12-05: eval copies whose id is not <type>_L<l>_v<v> (nosed_stairs_rail_L4_v2 in nosed_stairs_sup): the type file holding it
        for f in sorted(ladder.terrain_dir().glob("*.json")):
            try:
                J = json.load(open(f))
            except Exception:
                continue
            if isinstance(J, dict) and any(e.get("tile_id") == tid for e in J.get("tiles", [])):
                return f.stem, tid
        return m.group(1), tid
    try:                                                    # tile ids that do not end in _L<l>_v<v> (garage_stairs_real_size_wall):
        import ladder                                       # the longest type file of the set that the id starts with
        st = [f.stem for f in ladder.terrain_dir().glob("*.npz") if str(tid).startswith(f.stem + "_")]
        return (max(st, key=len), tid) if st else (None, tid)
    except Exception:
        return None, tid


SIM_TEX = pathlib.Path(__file__).resolve().parents[1] / "deploy/hiking/sim/scenes/park_all/textures"
SIM_TEX_SIZE = dict(grass=2.0, concrete=1.0, dirt=1.5, wood=1.0, plaster=2.0, asphalt=2.0, floor=0.6, brick=0.9, stone=1.5, plant=0.8, paving=1.0, metal=1.0)


def _sim_surfaces(spec, ttype, t):
    """(ground material, built material or None) for a training tile, as the user's gamepad sim textures it (deploy/hiking/sim/
    make_scene.py SURFACE / FINE, textures from scenes/park_all/textures; user, 2026-12-04: "not just height, keep the textures as
    well"). None, None if the textures are missing (the blue checker stays)."""
    try:
        import importlib.util
        sp = importlib.util.spec_from_file_location("_mk_scene", SIM_TEX.parents[2] / "make_scene.py")
        src = open(sp.origin).read()
        ns = {}
        for name in ("SURFACE", "FINE"):              # the two tables only, without running the scene builder
            i = src.index(name + " = ["); j = src.index("]\n", src.index("]", i) if name == "SURFACE" else i)
            depth, k = 0, src.index("[", i)
            for k2 in range(k, len(src)):
                depth += src[k2] == "["; depth -= src[k2] == "]"
                if depth == 0:
                    break
            ns[name] = eval(src[k:k2 + 1])
    except Exception:
        return None, None
    course = "tp:" + ttype
    kind = str(t.get("variant_kind") or t.get("kind") or t.get("tile_id", ""))
    fine = next((m for pre, k, m in ns["FINE"] if course.startswith(pre) and (k == "" or k in kind)), None)
    ground = fine[0] if fine else next((m for k_, m in ns["SURFACE"] if course.startswith(k_)), "concrete")
    built = fine[1] if fine and fine[1] != fine[0] else None
    def mat(name):
        if name is None:
            return None
        f = SIM_TEX / (name + ".png")
        if not f.exists():
            return None
        if not any(m.name == "sim_" + name for m in spec.materials):
            spec.add_texture(name="simtex_" + name, type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(f))
            r = 1.0 / SIM_TEX_SIZE.get(name, 1.0)
            spec.add_material(name="sim_" + name, textures=["", "simtex_" + name], texuniform=True, texrepeat=[r, r], specular=0.1, shininess=0.1)
        return "sim_" + name
    return mat(ground), mat(built)


def tile(spec, course):
    import ladder
    lighting(spec)
    ttype, tid = _tile_of(course)
    D = ladder.terrain_dir()
    J = json.load(open(D / (ttype + ".json")))
    t = [e for e in (J if isinstance(J, list) else J["tiles"]) if e["tile_id"] == tid][0]
    z = np.load(D / (ttype + ".npz"), allow_pickle=False)
    i = int(t["index"])
    labels = [str(s) for s in z["labels"]]
    grid = _grid_material(spec)

    mats = None                                                 # the set's own prop colours (terrain-park materials.json, user
    if (D / "materials.json").exists():                         # 2026-11-28: "texture for them as part of the map props itself")
        mats = json.load(open(D / "materials.json"))

    ts = float(t.get("texture_scale", 1.0))                     # robot-scale tiles: the pattern shrinks with the tile
    made = {}

    def entry_of(lab):
        for e in (mats["labels"] if mats is not None else []):
            k = e["label"]
            if lab == k or lab.split(":")[0] == k or lab.startswith(k):
                return e
        return None

    def tex_material(e):
        """materials.json `texture` (terrain-park extended_v5_train/render_example.py): a 2-D image, `size_m` = metres one copy
        covers at real size (x the tile's texture_scale). With texuniform MuJoCo's repeat is 2 / size, and the image lies only
        across a box's own z: flat boxes take the material, upright walls get thin plates on their four vertical faces."""
        key = "%s_%.3f" % (e["label"], ts)
        if key not in made:
            f = D / e["texture"]["file"]
            if not f.exists():
                return None
            sx, sy = e["texture"]["size_m"][0] * ts, e["texture"]["size_m"][1] * ts
            spec.add_texture(name="dress_tex_" + key, type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(f.resolve()))
            m_ = spec.add_material(name="dress_mat_" + key, texuniform=True, texrepeat=[2.0 / sx, 2.0 / sy], specular=0.0, shininess=0.0)
            m_.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "dress_tex_" + key
            made[key] = "dress_mat_" + key
        return made[key]

    def rgba_of(lab):
        if mats is not None:
            if lab.startswith("block"):
                return mats["blocks"].get(ttype, mats["block_default"])
            for e in mats["labels"]:
                k = e["label"]
                if lab == k or lab.split(":")[0] == k or lab.startswith(k):
                    return e["rgba"] if e["rgba"] is not None else mats["default"]
            return mats["default"]
        if lab.startswith("block") or lab == "block":
            return BLOCK_RGBA.get(ttype, BLOCK_DEFAULT)
        for k, c in TILE_RGBA:
            if lab.startswith(k) or (":" in lab and lab.split(":")[0].startswith(k) and c is not None and k == lab.split(":")[0]):
                return c
        return [0.60, 0.58, 0.54, 1]

    walls, n = [], 0
    g0 = float(np.asarray(z["height"][i]).min())
    ground_mat, built_mat = _sim_surfaces(spec, ttype, t)
    _geom(spec, "dress_floor", mujoco.mjtGeom.mjGEOM_PLANE, [40, 40, 0.1], [0, 0, g0 - 0.003], [1, 0, 0, 0], material=ground_mat or grid)
    # the tile's ground shape (hills, slopes, ramps) lives only in the physics height field, not in the export primitives: draw that
    # height field (user, 2026-12-04: "there are no hilly areas here and just a bunch of boxes"); render-only (geom group), physics unchanged
    for g in list(spec.worldbody.geoms):
        if g.name == "terrain" and g.type == mujoco.mjtGeom.mjGEOM_HFIELD:
            src = [h for h in spec.hfields if h.name == g.hfieldname][0]
            u = np.asarray(src.userdata, np.float32).reshape(src.nrow, src.ncol)      # normalised 0..1, rows = y
            top = float(src.size[2]); zg = u * top
            built = None
            # cells under a prop box (wedges, beams, blocks: smooth tilted boxes drawn from the export) take no ground copy: the 2 cm
            # stepped height field otherwise pokes through their faces (user, 2026-12-04: wedges "still flickering")
            under = np.zeros_like(u, bool)
            try:
                gx0, gy0 = float(g.pos[0]) - float(src.size[0]), float(g.pos[1]) - float(src.size[1])
                dx = 2 * float(src.size[0]) / max(src.ncol - 1, 1); dy = 2 * float(src.size[1]) / max(src.nrow - 1, 1)
                CX, CY = np.meshgrid(gx0 + dx * np.arange(src.ncol), gy0 + dy * np.arange(src.nrow))
                for k in range(int(z["box_start"][i]), int(z["box_start"][i + 1])):
                    if labels[int(z["box_label"][k])] == "ground":
                        continue
                    c_, h_ = z["box_center"][k].astype(float), z["box_half"][k].astype(float)
                    Rm = np.zeros(9); mujoco.mju_quat2Mat(Rm, z["box_quat"][k].astype(float)); Rm = Rm.reshape(3, 3)
                    if h_[2] * 2 < 0.004:                      # paper-thin panels: no footprint
                        continue
                    ex = np.abs(Rm[:2, :]) @ h_                 # quick bounding box first
                    m0 = (np.abs(CX - c_[0]) <= ex[0] + dx) & (np.abs(CY - c_[1]) <= ex[1] + dy)
                    if not m0.any():
                        continue
                    px, py = CX[m0] - c_[0], CY[m0] - c_[1]
                    # inside the box's footprint: |projection on each horizontal-ish local axis| <= half (+ half a cell)
                    inside = np.ones(px.shape, bool)
                    for a in range(3):
                        ax = Rm[:2, a]; n = np.hypot(*ax)
                        if n < 0.3:                             # the (near) vertical axis: no horizontal extent
                            continue
                        inside &= np.abs(px * ax[0] + py * ax[1]) <= h_[a] * n + 0.5 * max(dx, dy)
                    under[m0] |= inside
                # meshes (wedges are triangular prisms): cells inside the convex outline of the mesh seen from above
                from matplotlib.path import Path as _P
                for mth in range(int(z["mesh_start"][i]), int(z["mesh_start"][i + 1])):
                    v = z["mesh_vertices"][int(z["mesh_vert_start"][mth]):int(z["mesh_vert_start"][mth + 1])].astype(float)
                    if len(v) < 3 or float(v[:, 2].max() - v[:, 2].min()) < 0.004:
                        continue
                    xy = v[:, :2]; lo, hi = xy.min(0) - max(dx, dy), xy.max(0) + max(dx, dy)
                    m0 = (CX >= lo[0]) & (CX <= hi[0]) & (CY >= lo[1]) & (CY <= hi[1])
                    if not m0.any():
                        continue
                    c0 = xy.mean(0); ang = np.arctan2(xy[:, 1] - c0[1], xy[:, 0] - c0[0])
                    try:
                        from scipy.spatial import ConvexHull
                        hull = xy[ConvexHull(xy).vertices]
                    except Exception:
                        hull = xy[np.argsort(ang)]
                    # grow the outline by half a cell so the stepped field never peeks out at the edges
                    hc = hull.mean(0); d_ = hull - hc; nrm = np.linalg.norm(d_, axis=1, keepdims=True) + 1e-9
                    hull = hull + d_ / nrm * 0.5 * max(dx, dy)
                    under[m0] |= _P(hull).contains_points(np.stack([CX[m0], CY[m0]], 1))
            except Exception as _e:
                print("dress.tile: prop mask failed:", repr(_e)); under[:] = False
            print("dress.tile: ground copy dropped under props on %d of %d cells" % (int(under.sum()), under.size))
            if under.any():
                u = np.where(under, 0.0, u)                     # sink to the tile's floor under props (hidden by the props)
            if built_mat:                                   # two surfaces (the sim's FINE rule): raised >= 3 cm above the floor and not steep
                gy, gx = np.gradient(zg, 2 * src.size[1] / max(src.nrow - 1, 1), 2 * src.size[0] / max(src.ncol - 1, 1))
                built = (zg > np.percentile(zg, 5) + 0.03) & (np.hypot(gx, gy) < np.tan(np.radians(20)))
            for nm, mat, keep in (("terrain_vis", ground_mat or grid, None if built is None else ~built),
                                  ("terrain_vis_b", built_mat, built)):
                if mat is None or (keep is not None and not keep.any()):
                    continue
                uu = u if keep is None else np.where(keep, u, np.maximum(u - 0.06 / top, 0))   # the other surface's cells sink 6 cm
                hv = spec.add_hfield(name=nm, nrow=src.nrow, ncol=src.ncol, size=list(src.size))
                hv.userdata = uu.ravel().tolist()
                # 6 mm under the physics surface (user, 2026-12-04: wedge tops "flicker so much it is hard to see where the steps are
                # going"): the height field also holds the tops of boxes (wedges, beams), so a ground copy at the same height z-fights them
                gv = spec.worldbody.add_geom(name="dress_" + nm, type=mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname=nm,
                                             pos=[float(g.pos[0]), float(g.pos[1]), float(g.pos[2]) - 0.006])
                gv.material, gv.contype, gv.conaffinity, gv.group = mat, 0, 0, 0
    for k in range(int(z["box_start"][i]), int(z["box_start"][i + 1])):
        lab = labels[int(z["box_label"][k])]
        if lab == "stair_zone":    # a marker of where a flight is, never geometry (ladder.tile); drawn, it hid the robot (eval monitor 2026-12-04)
            continue
        wall = any(w in lab for w in WALL_WORDS)
        name = ("dress_w_b%d" if wall else "dress_b%d") % k
        if lab == "ground":      # the sim's ground texture too (eval monitor 2026-12-04: a checker "ground" box z-fought the textured floor)
            _geom(spec, name, mujoco.mjtGeom.mjGEOM_BOX, z["box_half"][k], z["box_center"][k], z["box_quat"][k], material=ground_mat or grid)
        else:
            h_, c_, q_ = z["box_half"][k].astype(float), z["box_center"][k].astype(float), z["box_quat"][k].astype(float)
            e = entry_of(lab); tm = tex_material(e) if e is not None and e.get("texture") else None
            if "box_shape" in z.files and int(z["box_shape"][k]) == 1:      # a cylinder along the box's x (handrails)
                qc = np.zeros(4); mujoco.mju_mulQuat(qc, q_, np.array([math.sqrt(0.5), 0, math.sqrt(0.5), 0]))
                _geom(spec, name, mujoco.mjtGeom.mjGEOM_CYLINDER, [h_[1], h_[0], 0], c_, qc, rgba=rgba_of(lab))
            elif tm and h_[2] <= min(h_[0], h_[1]):                         # flat and textured: the image lies on its top
                g_ = _geom(spec, name, mujoco.mjtGeom.mjGEOM_BOX, h_, c_, q_, material=tm); g_.rgba = [1, 1, 1, 1]
            else:
                _geom(spec, name, mujoco.mjtGeom.mjGEOM_BOX, h_, c_, q_, rgba=rgba_of(lab))
                if tm and bool(z["box_upright"][k]):                        # textured plates on the four vertical faces
                    Rm = np.zeros(9); mujoco.mju_quat2Mat(Rm, q_); Rm = Rm.reshape(3, 3); up = np.array([0.0, 0.0, 1.0])
                    for pi, (axis, sign) in enumerate(((0, 1), (0, -1), (1, 1), (1, -1))):
                        nrm = sign * Rm[:, axis]; xl = np.cross(up, nrm)
                        qp = np.zeros(4); mujoco.mju_mat2Quat(qp, np.stack([xl, up, nrm], 1).reshape(-1))
                        pn = "%s_p%d" % (name, pi)
                        g_ = _geom(spec, pn, mujoco.mjtGeom.mjGEOM_BOX, [h_[1 - axis], h_[2], 0.0005], c_ + nrm * (h_[axis] + 0.0005), qp, material=tm)
                        g_.rgba = [1, 1, 1, 1]
                        if wall:
                            walls.append(pn)
        if wall:
            walls.append(name)
        n += 1
    for mth in range(int(z["mesh_start"][i]), int(z["mesh_start"][i + 1])):
        lab = labels[int(z["mesh_label"][mth])]
        v = z["mesh_vertices"][int(z["mesh_vert_start"][mth]):int(z["mesh_vert_start"][mth + 1])].astype(float)
        f = z["mesh_faces"][int(z["mesh_face_start"][mth]):int(z["mesh_face_start"][mth + 1])].astype(int)
        if len(v) < 4 or len(f) < 1:
            continue
        if f.max() >= len(v):                               # faces stored with global vertex indices
            f = f - int(z["mesh_vert_start"][mth])
        # faces wound inward (terrain-park wedge_field: all 8 faces of every wedge, 2026-12-05): the renderer culls the top, the
        # inside of the bottom face shows at z = 0 and z-fights the ground box (a tan wedge outline flickering with the grass)
        vf = v[f]
        if float(np.einsum("ij,ij->i", vf[:, 0], np.cross(vf[:, 1], vf[:, 2])).sum()) < 0:     # 6 x signed volume < 0: inward
            f = f[:, ::-1].copy()
        mesh = "dress_mesh_%d" % mth
        spec.add_mesh(name=mesh, uservert=v.ravel().tolist(), userface=f.ravel().tolist())
        _geom(spec, "dress_m%d" % mth, mujoco.mjtGeom.mjGEOM_MESH, [1, 1, 1], [0, 0, 0], [1, 0, 0, 0], rgba=rgba_of(lab), mesh=mesh)
        n += 1
    return Info("tile", walls, "extended-map tile %s drawn from its export primitives (%d), colour per primitive class; floor = the venue's dark blue checker" % (tid, n))


def flat(spec):
    lighting(spec)
    for g in spec.geoms:
        if g.name == "terrain":
            g.material = _grid_material(spec)
    return Info("flat", [], "flat plane, neutral grid")


def smooth_slopes(spec, app):
    """Renders only (user, 2026-12-04: "the wedges still look messed up"): on a slope-tops course (ours_v3, ours_s) the ramp faces are
    built from many thin slope-following riser boxes (eval/solid_course.py _slope_tops), which draw as stripes. Inside the course's
    wedge zones this moves those riser boxes to an undrawn geom group and lays a visual-only height field of the design surface
    (app.grid) 3 mm above them. Physics, contacts and the scans are unchanged. Returns None, so the plain render path is kept."""
    import numpy as np
    zones = [z["rect"] for z in app.route.get("zones", []) if z.get("cls") == "wedge"]
    boxes = getattr(app, "solid_boxes", None) or []
    if not zones or not boxes:
        return None
    def inz(x, y):
        return any(r[0] <= x <= r[2] and r[1] <= y <= r[3] for r in zones)
    hide = {"solid_%d" % i for i, b in enumerate(boxes) if b.get("label") == "riser" and inz(b["center"][0], b["center"][1])}
    for g in spec.worldbody.geoms:
        if g.name in hide:
            g.group = 3                                        # robot collision group: not drawn by the chase render or the depth inset
    xs, ys = app.x0 + app.res * np.arange(app.nx), app.y0 + app.res * np.arange(app.ny)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    mask = np.zeros_like(X, bool)
    for r in zones:
        mask |= (X >= r[0]) & (X <= r[2]) & (Y >= r[1]) & (Y <= r[3])
    z = np.where(mask, np.asarray(app.grid, float) + 0.003, float(app.grid.min()) - 0.05)
    zmin, top = float(z.min()), max(float(z.max() - z.min()), 1e-3)
    hf = spec.add_hfield(name="ramp_vis", nrow=app.ny, ncol=app.nx, size=[(app.nx - 1) * app.res / 2, (app.ny - 1) * app.res / 2, top, 0.05])
    hf.userdata = ((z - zmin) / top).T.astype(np.float32).ravel().tolist()
    g = spec.worldbody.add_geom(name="ramp_vis", type=mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname="ramp_vis", material="deck",
                                pos=[app.x0 + (app.nx - 1) * app.res / 2, app.y0 + (app.ny - 1) * app.res / 2, zmin])
    g.contype, g.conaffinity, g.group = 0, 0, 4               # drawn with the terrain (GROUP_TERRAIN), no contact
    print("dress.smooth_slopes: %d riser boxes hidden in %d wedge zone(s)" % (len(hide), len(zones)))
    return None


def for_course(app):
    """The dressing callable for a course (None: nothing known to draw, keep the plain render)."""
    if app is None:
        return flat
    if getattr(app, "slope_tops", False) and os.environ.get("RENDER_SMOOTH_SLOPES", "1") != "0":
        return lambda spec: smooth_slopes(spec, app)
    if getattr(app, "name", "") == "ours" and APP_SCENE.exists():
        return lambda spec: apparatus(spec, app)
    if isinstance(getattr(app, "route", None), dict) and _tile_of(app)[0]:
        return lambda spec: tile(spec, app)
    return None
