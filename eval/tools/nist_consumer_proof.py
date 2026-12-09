"""Proof that a consumer loads NIST r3 (eval/nist_canonical.py, 2026-12-06): a 1 cm vertical ray profile along a wedge row of the
consumer's own compiled MuJoCo model, compared with the CAD design raster and with the eval course ours_v4, plus one close render.
CPU only (software EGL, Mesa llvmpipe: the 5090 is never used). Holds no geometry: the wedge row comes from the local r3 manifest.

  $PY eval/tools/nist_consumer_proof.py OUTDIR eval                       # Apparatus("ours_v4") through eval/x2.build (eval, renders)
  $PY eval/tools/nist_consumer_proof.py OUTDIR scene SCENE_DIR            # a built sim scene (make_scene.py), its apparatus:ours_v4 tile
  env: NIST_R3_MANIFEST (default ~/acp_local/nist_r3/r3/nist_fix_manifest_r3.json), PA_APPARATUS_DIR (eval data), PROOF_TAG
Writes OUTDIR/<tag>_profile.json (md5s, counts), <tag>_profile.npz, <tag>_close.png.
"""
import json
import os
import pathlib
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("__EGL_VENDOR_LIBRARY_FILENAMES", "/usr/share/glvnd/egl_vendor.d/50_mesa.json")
os.environ.setdefault("MUJOCO_EGL_DEVICE_ID", "2")
os.environ.setdefault("EGL_PLATFORM", "surfaceless")
import numpy as np  # noqa: E402
import mujoco  # noqa: E402

EV = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EV))
import nist_canonical as NC  # noqa: E402
from apparatus import Apparatus  # noqa: E402

OUT = pathlib.Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
MODE = sys.argv[2]
TAG = os.environ.get("PROOF_TAG", MODE if MODE == "eval" else pathlib.Path(sys.argv[3]).name)
MAN = json.load(open(os.path.expanduser(os.environ.get("NIST_R3_MANIFEST", "~/acp_local/nist_r3/r3/nist_fix_manifest_r3.json"))))
os.environ.setdefault("PA_APPARATUS_DIR", str(EV / "data" / "apparatus"))
APP = Apparatus(NC.EVAL_COURSE)


def wedge_row():
    w = MAN["wedges"]
    y = w[0]["centre"][1]
    xs = [v["centre"][0] for v in w if abs(v["centre"][1] - y) < 0.05]
    return np.arange(min(xs) - 0.35, max(xs) + 0.35, 0.01), float(y)


def bilin(g, x0, y0, res, X, Y):
    fx, fy = (X - x0) / res, (Y - y0) / res
    i, j = np.clip(np.floor(fx).astype(int), 0, g.shape[0] - 2), np.clip(np.floor(fy).astype(int), 0, g.shape[1] - 2)
    tx, ty = fx - i, fy - j
    return (g[i, j] * (1 - tx) * (1 - ty) + g[i + 1, j] * tx * (1 - ty) + g[i, j + 1] * (1 - tx) * ty + g[i + 1, j + 1] * tx * ty)


def profile(m, d, shift, X, y):
    """first colliding, non-robot geom under each point (course frame z)"""
    gid = np.zeros(1, np.int32)
    robot = {g for g in range(m.ngeom) if m.body_rootid[m.geom_bodyid[g]] != 0}
    z = np.full(len(X), np.nan)
    for k, x in enumerate(X):
        top = 3.0
        for _ in range(20):
            p = np.array([x + shift[0], y + shift[1], top + shift[2]], float)
            dist = mujoco.mj_ray(m, d, p, np.array([0, 0, -1.0]), None, 1, -1, gid)
            if dist < 0:
                break
            g = int(gid[0])
            if g in robot or (m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0):
                top = top - dist - 1e-4
                continue
            z[k] = top - dist
            break
    return z


def close_render(m, d, shift, look_xy, path, label):
    from PIL import Image, ImageDraw
    w, h = 1280, 800
    m.vis.global_.offwidth, m.vis.global_.offheight = max(m.vis.global_.offwidth, w), max(m.vis.global_.offheight, h)
    m.vis.global_.fovy = 45
    r = mujoco.Renderer(m, h, w)
    cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [look_xy[0] + shift[0], look_xy[1] + shift[1], 0.10 + shift[2]]
    cam.distance, cam.azimuth, cam.elevation = 2.6, 60.0, -55.0
    opt = mujoco.MjvOption()
    for g in range(6):
        opt.geomgroup[g] = 1
    r.update_scene(d, camera=cam, scene_option=opt)
    im = Image.fromarray(r.render())
    dr = ImageDraw.Draw(im)
    dr.rectangle([0, 0, w, 26], fill=(255, 255, 255)); dr.text((8, 7), label, fill=(0, 0, 0))
    im.save(path)


def main():
    X, y = wedge_row()
    md5 = {}
    if MODE == "eval":
        import x2 as X2
        x = X2.build(APP, render_size=(1280, 800), wall_alpha=0.35)
        m = x.model if hasattr(x, "model") else x.m
        shift = np.zeros(3)
        md5 = {"ours_v4 data": "checked (nist_canonical.check_data_dir)", "files": dict(NC.OURS_V4_MD5)}
        label = "MuJoCo | eval/x2.build(Apparatus('ours_v4')) | NIST r3 | wedge row y=%.2f" % y
    else:
        sd = pathlib.Path(sys.argv[3])
        NC.check_scene(sd)
        sj = json.load(open(sd / "scene.json"))
        shift = np.array([t["shift"] for t in sj["tiles"] if t["course"] == NC.SIM_TILE][0], float)
        m = mujoco.MjModel.from_xml_path(str(sd / "scene.xml"))
        md5 = sj.get("nist_canonical")
        label = "MuJoCo | sim scene %s (make_scene.py) | tile %s | NIST r3 | wedge row y=%.2f" % (sd.name, NC.SIM_TILE, y)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    z = profile(m, d, shift, X, y)
    des = bilin(APP.design_grid, APP.x0, APP.y0, APP.res, X, np.full_like(X, y))
    ref = profile(*_eval_ref(), X, y) if MODE != "eval" else z
    dd = z - des
    # ramp faces (the teeth check): design slope 5..40 deg on both sides of the point, 2 cm in from any edge
    sl = np.degrees(np.arctan(np.abs(np.gradient(des, X))))
    on = (sl > 5) & (sl < 40)
    ramp = on & np.r_[False, False, on[:-2]] & np.r_[on[2:], False, False]
    res = dict(consumer=TAG, mode=MODE, canonical=NC.CANONICAL, md5=md5, row_y=y, x=[float(X[0]), float(X[-1])], points=int(len(X)),
               valid=int(np.isfinite(z).sum()), over_design_2cm=int((dd > 0.02).sum()), over_design_3cm=int((dd > 0.03).sum()),
               under_design_2cm=int((dd < -0.02).sum()), max_over_design_cm=round(float(np.nanmax(dd)) * 100, 2),
               ramp_points=int(ramp.sum()), ramp_over_design_2cm=int((dd[ramp] > 0.02).sum()), ramp_under_design_2cm=int((dd[ramp] < -0.02).sum()),
               ramp_max_abs_design_cm=round(float(np.nanmax(np.abs(dd[ramp]))) * 100, 2) if ramp.any() else None,
               max_abs_vs_eval_ours_v4_cm=round(float(np.nanmax(np.abs(z - ref))) * 100, 3))
    np.savez(OUT / ("%s_profile.npz" % TAG), x=X, y=y, z=z, design=des, ref=ref)
    close_render(m, d, shift, (float(X[len(X) // 3]), y + 0.6), OUT / ("%s_close.png" % TAG), label)
    json.dump(res, open(OUT / ("%s_profile.json" % TAG), "w"), indent=1)
    print(json.dumps(res))


_REF = {}


def _eval_ref():
    if not _REF:
        import x2 as X2
        x = X2.build(APP, render_size=(320, 240))
        m = x.model if hasattr(x, "model") else x.m
        d = mujoco.MjData(m); mujoco.mj_forward(m, d)
        _REF["v"] = (m, d, np.zeros(3))
    return _REF["v"]


if __name__ == "__main__":
    main()
