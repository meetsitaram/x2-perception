"""Per-frame overlays for eval/render.py (eval monitor, 2026-11-14), in the style of the user's earlier SuperMimic / ACP renders
(gwbc-v6 scripts/acp/eval/render_full_plan.py, ported here; that repo is not changed).

ACPOverlay(extra)    extra = <seed>.extra.npz written by the capture run (the live trial, not a recomputation):
    height map    the planner's own 17 x 11 scan (1.6 x 1.0 m, 0.1 m) as tiles at the scanned heights, coloured by height
                  relative to the stance foot (green level, orange high, blue below)
    policy scan   the tracker's 9 x 7 scan (0.1 m) as small black dots at the scanned heights
    side obstacle walls / posts / rails within 1.5 m as low red blocks (capped at 0.18 m, so they never hide the robot), the
                  0.10 m margin around them pink
    contacts      the planner's next foot landing (occupancy > 0.5) as a ring, left blue / right orange; the physics stance
                  (foot load > 20 N in the simulator) as a square under that foot
DepthOverlay(extra, track)   Hiking / SSR, bottom-right inset:
    a RealSense-style depth image (424 x 240, D435-like 87 x 58 deg field of view) from the chest camera at the mount pose the
    adapter uses (body, position and rotation from the hand-over card), rendered by MuJoCo from the drawn scene including the
    robot's own links; colour map near warm / far cool, 0.3 - 3.5 m, black = no return; a metres scale bar. Beside it, small,
    the policy's actual input frame (the exact array the adapter fed the policy at that step, normalised, upscaled).
"""
from __future__ import annotations

import math
import os

import mujoco
import numpy as np

BOX, CYL, SPH = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_SPHERE
FOOT = (np.array([0.2, 0.55, 1.0, 1.0], np.float32), np.array([1.0, 0.5, 0.1, 1.0], np.float32))
OBST_R, OBST_RES, OBST_CAP, MARGIN, TALL = 1.5, 0.06, 0.18, 0.10, 0.25


def _add(scn, kind, size, pos, rgba, mat=None):
    if scn.ngeom >= scn.maxgeom:
        return
    mujoco.mjv_initGeom(scn.geoms[scn.ngeom], kind, np.asarray(size, float), np.asarray(pos, float),
                        (np.eye(3) if mat is None else mat).ravel(), np.asarray(rgba, np.float32))
    scn.ngeom += 1


def _turbo(x):
    """Google's Turbo colour map (polynomial fit, x in 0..1): dark blue -> cyan -> green -> yellow -> red -> dark red."""
    x = min(max(float(x), 0.0), 1.0)
    r = 0.13572138 + x * (4.61539260 + x * (-42.66032258 + x * (132.13108234 + x * (-152.94239396 + x * 59.28637943))))
    g = 0.09140261 + x * (2.19418839 + x * (4.84296658 + x * (-14.18503333 + x * (4.27729857 + x * 2.82956604))))
    b = 0.10667330 + x * (12.64194608 + x * (-60.58204836 + x * (110.36276771 + x * (-89.90310912 + x * 27.34824973))))
    return np.clip([r, g, b], 0.0, 1.0)


def height_rgba(h, a=0.6):
    """Height-map tile colour by height above the stance foot, Turbo scale (user, 2026-11-27, on the real-depth height plot: "i like
    this color coding style ... instead of the green yellow tints"): -0.05 m and below dark blue, level ground blue, 0.08 m cyan,
    0.15 m yellow-green, 0.22 m orange, 0.30 m and above dark red."""
    return np.array([*_turbo((h + 0.05) / 0.35), a], np.float32)


def _quat_mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def obstacle_classes(app):
    """(nx, ny) int8 on the course raster: 2 = a tall box (top more than 0.25 m over the walk raster) stands there, 1 = within
    the 0.10 m margin of one, 0 = free. From the course's wall boxes (the physics geometry outside the walk raster)."""
    from scipy import ndimage
    cls = np.zeros((app.nx, app.ny), np.int8)
    xs, ys = app.x0 + app.res * np.arange(app.nx), app.y0 + app.res * np.arange(app.ny)
    for b in app.boxes:
        R = _quat_mat(b["quat"])
        h = np.asarray(b["half"], float)
        c = np.asarray(b["center"], float)
        e = np.abs(R) @ h
        i0, i1 = np.searchsorted(xs, c[0] - e[0]), np.searchsorted(xs, c[0] + e[0])
        j0, j1 = np.searchsorted(ys, c[1] - e[1]), np.searchsorted(ys, c[1] + e[1])
        if i1 <= i0 or j1 <= j0:
            continue
        X, Y = np.meshgrid(xs[i0:i1], ys[j0:j1], indexing="ij")
        loc = (np.stack((X - c[0], Y - c[1], np.zeros_like(X)), -1) @ R)       # into the box frame (z = 0 plane)
        inside = (np.abs(loc[..., 0]) <= h[0] + 1e-3) & (np.abs(loc[..., 1]) <= h[1] + 1e-3) if abs(R[2, 2]) > 0.9 else np.ones_like(X, bool)
        top = c[2] + e[2]
        tall = top - app.grid[i0:i1, j0:j1] > TALL
        cls[i0:i1, j0:j1][inside & tall] = 2
    r = int(math.ceil(MARGIN / app.res))
    disk = np.hypot(*np.mgrid[-r:r + 1, -r:r + 1]) * app.res <= MARGIN + 1e-9
    near = ndimage.binary_dilation(cls == 2, structure=disk)
    cls[(cls == 0) & near] = 1
    return cls


GREY = np.array([0.30, 0.32, 0.38, 0.85], np.float32)      # a remembered height-map cell (outside the depth camera's view); dark slate,
#                                                            mostly opaque, so it stands out on light floors (user, 2026-11-27: "a bit of contrast would help")


class ACPOverlay:
    legend_text = ("height map: planner's 17 x 11 scan as tiles (green level, orange high, blue below the stance foot) | black dots: "
                   "tracker's 9 x 7 scan | red: side obstacle, pink: 0.10 m margin | ring: planner's next foot landing, square: "
                   "physics stance (load > 20 N); blue left, orange right")

    def __init__(self, extra_path):
        self.e = dict(np.load(extra_path))
        self.cls = None
        self.seen = None        # optional: points (n, 3) -> bool (n,), True where the depth camera sees the point in this frame

    def _i(self, t):
        return int(np.clip(np.searchsorted(self.e["t"], t - 0.021), 0, len(self.e["t"]) - 1))

    # student-only mode (user, 2026-12-06: "we should also mark something as red, only if the student can see it as part of the
    # height map including its memory from behind the cells. and show nothing else"; then "color code the heights like before ...
    # only the too high to walk on - considered as no-go - should be that red" and "when too high that is a no-go, make the whole
    # wall or piece completely red"): every cell of the maps the student gave ACP in this frame (planner 17 x 11 as tiles, tracker
    # 9 x 7 as dots, remembered cells included), coloured by its height above the student's own height under the stance foot on a
    # scale that stops at orange; cells more than NOGO (0.45 m, ACP's zones.py RISE_MAX: the highest rise its step terms treat as a
    # step) above it are no-go, drawn as solid red columns from that ground up to the student's height. Plus the planner's landing
    # discs and the stance squares on the student's map. Nothing from the simulator's geometry.
    student_only = False
    NOGO = 0.45
    OBST_RISE = 0.04

    @staticmethod
    def _walk_rgba(dh, a=0.75):
        return np.array([*_turbo(0.78 * float(np.clip((dh + 0.05) / 0.50, 0.0, 1.0))), a], np.float32)   # blue .. orange, never red

    def _scene_student(self, scn, x, d, t, z, k):
        e, i = self.e, self._i(t)
        P = np.r_[np.c_[e["plan_xy"][i], e["plan_h"][i]], np.c_[e["scan_xy"][i], e["scan_h"][i]]]
        load = z["load"][k]
        feet = [d.xpos[b] for b in x.foot_ids]
        st = int(np.argmax(load))

        def map_h(px, py):                                   # the student's height nearest a point (planner + tracker cells)
            j = int(np.argmin((P[:, 0] - px) ** 2 + (P[:, 1] - py) ** 2))
            return float(P[j, 2])
        ref = map_h(feet[st][0], feet[st][1])
        n = len(e["plan_xy"][i])
        # what to draw (user, 2026-12-06, replacing "seen within the memory window": "May be hide behind cells that don't have any
        # height to be considered as an obstacle. I like the previous version where you were showing triangle of tiles visible"):
        # cells the depth camera sees in this frame (self.seen: its view and depth image) all, in the student's height colours;
        # every other cell (memory, behind or beside) only if the student gives it an obstacle height (> OBST_RISE above the
        # stance ground; red column if no-go)
        cur = self.seen(P) if self.seen is not None else np.ones(len(P), bool)
        self._P_last, self._ref_last = P, ref
        for j, (x_, y_, h) in enumerate(P):
            if not cur[j] and h - ref <= self.OBST_RISE:
                continue
            dh = h - ref
            if dh > self.NOGO:                               # no-go: a solid red column, ground to the student's height
                hs = 0.045 if j < n else 0.04
                _add(scn, BOX, [hs, hs, dh / 2], [x_, y_, ref + dh / 2], [0.90, 0.05, 0.05, 0.92])
            elif j < n:
                _add(scn, BOX, [0.045, 0.045, 0.003], [x_, y_, h + 0.006], self._walk_rgba(dh))
            else:
                _add(scn, SPH, [0.013, 0, 0], [x_, y_, h + 0.014], self._walk_rgba(dh, 1.0))
        for f in range(2):
            if e["occ"][i][f] > 0.5:
                px, py, pz = e["tgt_w"][i][f]
                _add(scn, CYL, [0.075, 0.003, 0], [px, py, pz + 0.020], [0.0, 0.0, 0.0, 1.0])
                _add(scn, CYL, [0.062, 0.003, 0], [px, py, pz + 0.026], FOOT[f])
            if load[f] > 20.0:
                q = feet[f]
                _add(scn, BOX, [0.025, 0.025, 0.012], [q[0], q[1], map_h(q[0], q[1]) + 0.03], FOOT[f] * np.array([0.5, 0.5, 0.5, 1], np.float32))

    def scene(self, scn, x, d, app, t, z, k):
        if self.student_only:
            return self._scene_student(scn, x, d, t, z, k)
        if self.cls is None:
            self.cls = obstacle_classes(app)
        e, i = self.e, self._i(t)
        load = z["load"][k]
        feet = [d.xpos[b] for b in x.foot_ids]
        st = int(np.argmax(load))
        ref_z = float(app.height(feet[st][0], feet[st][1]))
        p = d.qpos[:3]
        # side obstacles (low blocks, capped)
        g = np.arange(-OBST_R, OBST_R + 1e-9, OBST_RES)
        gx, gy = np.meshgrid(p[0] + g, p[1] + g, indexing="ij")
        xy = np.c_[gx.ravel(), gy.ravel()]
        xy = xy[np.hypot(xy[:, 0] - p[0], xy[:, 1] - p[1]) <= OBST_R]
        ii, jj = app.cell(xy[:, 0], xy[:, 1])
        inside = (xy[:, 0] >= app.x0) & (xy[:, 0] <= app.x0 + app.res * (app.nx - 1)) & (xy[:, 1] >= app.y0) & (xy[:, 1] <= app.y0 + app.res * (app.ny - 1))
        c = np.where(inside, self.cls[ii, jj], 0)
        for (x_, y_), cc in zip(xy, c):
            if cc == 2:
                _add(scn, BOX, [OBST_RES * 0.45] * 2 + [OBST_CAP / 2], [x_, y_, ref_z + OBST_CAP / 2], [0.95, 0.1, 0.1, 0.45])
            elif cc == 1:
                _add(scn, BOX, [OBST_RES * 0.45] * 2 + [0.003], [x_, y_, ref_z + 0.008], [0.9, 0.2, 0.9, 0.35])
        # the planner's map: tiles at the scanned heights. With a depth camera in the loop (student runs), cells the camera does not
        # see in this frame are the student's memory of earlier frames: drawn grey (user, 2026-11-27: "Seen versus remembered -
        # make remembered cells greyed out"). No comparison with the true terrain is drawn (privileged, not on the robot).
        P = np.c_[e["plan_xy"][i], e["plan_h"][i]]
        vis = self.seen(P) if self.seen is not None else np.ones(len(P), bool)
        for (x_, y_, h), v in zip(P, vis):
            _add(scn, BOX, [0.045, 0.045, 0.003], [x_, y_, h + 0.006], height_rgba(h - ref_z) if v else GREY)
        # the tracker's scan: dots (grey where remembered)
        S = np.c_[e["scan_xy"][i], e["scan_h"][i]]
        vis = self.seen(S) if self.seen is not None else np.ones(len(S), bool)
        for (x_, y_, h), v in zip(S, vis):
            _add(scn, SPH, [0.011, 0, 0], [x_, y_, h + 0.012], [0.08, 0.08, 0.1, 1] if v else [0.75, 0.76, 0.8, 0.9])
        # contacts: planned next landing (ring) and physics stance (square)
        for f in range(2):
            if e["occ"][i][f] > 0.5:                              # the planned landing: a filled disc with a black border (user,
                px, py, pz = e["tgt_w"][i][f]                     # 2026-11-27: "full circles instead of those circular line of small dots")
                _add(scn, CYL, [0.075, 0.003, 0], [px, py, pz + 0.020], [0.0, 0.0, 0.0, 1.0])     # black border (opaque, under)
                _add(scn, CYL, [0.062, 0.003, 0], [px, py, pz + 0.026], FOOT[f])
            if load[f] > 20.0:
                q = feet[f]
                _add(scn, BOX, [0.025, 0.025, 0.012], [q[0], q[1], float(app.height(q[0], q[1])) + 0.03], FOOT[f] * np.array([0.5, 0.5, 0.5, 1], np.float32))

    def image(self, im, dr, t, top, bottom, font):
        pass


def depth_height_rgb(dep, near=0.3, far_valid=6.0, hfov=87.0, vfov=58.0, rng=np.random.default_rng(0)):
    """A depth image (z, metres) -> RGB uint8 coloured by height above the floor plane fitted in it (RANSAC on the upper part of
    the view), Turbo from -0.03 m (dark blue) through the floor (blue) to 0.30 m (dark red); no return black (user, 2026-11-27:
    the depth inset in the same style as the real-depth height plots). None if no floor is found."""
    H, W = dep.shape
    fx, fy = W / 2 / np.tan(np.radians(hfov / 2)), H / 2 / np.tan(np.radians(vfov / 2))
    u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    P = np.stack([dep, -(u - W / 2) / fx * dep, -(v - H / 2) / fy * dep], -1)
    ok = (dep > near) & (dep < 3.5) & (v < 0.65 * H)
    cand = P[ok][:: max(1, int(ok.sum() // 3000))]
    if len(cand) < 50:
        return None
    best, bn = 0, None
    for _ in range(60):
        a, b, c = cand[rng.choice(len(cand), 3, replace=False)]
        n = np.cross(b - a, c - a); L = np.linalg.norm(n)
        if L < 1e-9: continue
        n = n / L; d0 = -n @ a
        k = int((np.abs(cand @ n + d0) < 0.02).sum())
        if k > best: best, bn = k, (n, d0)
    if bn is None or best < 0.3 * len(cand):
        return None
    n, d0 = bn
    if d0 < 0: n, d0 = -n, -d0
    rgb = (_turbo_arr((P @ n + d0 + 0.03) / 0.33) * 255).astype(np.uint8)
    rgb[(dep < near) | (dep > far_valid)] = 0
    return rgb


def _turbo_arr(x):
    x = np.clip(x, 0.0, 1.0)
    r = 0.13572138 + x * (4.61539260 + x * (-42.66032258 + x * (132.13108234 + x * (-152.94239396 + x * 59.28637943))))
    g = 0.09140261 + x * (2.19418839 + x * (4.84296658 + x * (-14.18503333 + x * (4.27729857 + x * 2.82956604))))
    b = 0.10667330 + x * (12.64194608 + x * (-60.58204836 + x * (110.36276771 + x * (-89.90310912 + x * 27.34824973))))
    return np.clip(np.stack([r, g, b], -1), 0.0, 1.0)


def _cmap(u):
    """u in [0, 1] (0 near) -> RGB, near warm (red / yellow) to far cool (cyan / blue), a jet reversed."""
    u = np.clip(u, 0, 1)
    v = 1.0 - u
    r = np.clip(1.5 - np.abs(4 * v - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * v - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * v - 1), 0, 1)
    return (np.stack((r, g, b), -1) * 255).astype(np.uint8)


class DepthOverlay:
    NEAR, FAR, RW, RH, FOVY = 0.3, 3.5, 424, 240, 58.0

    def __init__(self, extra_path, track):
        self.e = dict(np.load(extra_path, allow_pickle=True))
        self.track = track
        R = self.e["cam_R"]                                    # camera frame (x forward, y left, z up) in the mount body
        xa, ya = R @ np.array([0.0, -1.0, 0.0]), R @ np.array([0.0, 0.0, 1.0])      # MuJoCo: x right, y up, looks along -z
        self.cameras = [dict(name="realsense_sim", body=str(self.e["cam_body"]), pos=[float(v) for v in self.e["cam_pos"]],
                             xyaxes=[float(v) for v in np.r_[xa, ya]], fovy=self.FOVY)]
        self.ren = None
        self.legend_text = None

    def scene(self, scn, x, d, app, t, z, k):
        if self.ren is None:
            m = x.model
            self.m, self.cid = m, mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "realsense_sim")
            self.ren = mujoco.Renderer(m, self.RH, self.RW, max_geom=20000)
            self.ren.enable_depth_rendering()
            self.opt = mujoco.MjvOption()
            self.opt.geomgroup[:] = 0
            self.opt.geomgroup[1] = self.opt.geomgroup[2] = 1
            if getattr(x, "dress", None) is not None:
                self.opt.geomgroup[0] = 1
            else:
                self.opt.geomgroup[4] = self.opt.geomgroup[5] = 1
        self.ren.update_scene(d, camera=self.cid, scene_option=self.opt)
        self.depth = self.ren.render().copy()
        # true height (user, 2026-12-04: "the depth view keeps flickering"): each pixel's world height from the simulator's camera pose,
        # minus the course height under the robot, instead of a floor plane fitted per frame (which jumped between ramp, floor and treads)
        self.hrel = None
        if app is not None and os.environ.get("RENDER_DEPTH_TRUE_HEIGHT", "1") != "0":
            H, W = self.depth.shape
            ty = np.tan(np.radians(self.FOVY / 2)); tx = ty * W / H
            u = (np.arange(W) + 0.5 - W / 2) / (W / 2); v = (np.arange(H) + 0.5 - H / 2) / (H / 2)
            U, V = np.meshgrid(u, v)
            P = np.stack([U * tx * self.depth, -V * ty * self.depth, -self.depth], -1)
            zw = (P @ d.cam_xmat[self.cid].reshape(3, 3).T)[..., 2] + d.cam_xpos[self.cid][2]
            try:
                zref = float(app.height(float(d.qpos[0]), float(d.qpos[1])))
            except Exception:
                zref = 0.0
            self.hrel = zw - zref

    def image(self, im, dr, t, top, bottom, font):
        """Right-hand column, bottom up: the RealSense-style image with its scale bar, above it the policy's input, small."""
        from PIL import Image
        dep = self.depth
        valid = (dep >= self.NEAR) & (dep <= 6.0)
        if os.environ.get("RENDER_DEPTH_STYLE", "height") != "height":
            rgb = None
        elif getattr(self, "hrel", None) is not None:              # true height under the robot (see scene)
            rgb = (_turbo_arr((self.hrel + 0.03) / 0.33) * 255).astype(np.uint8)
            rgb[(dep < self.NEAR) | (dep > 6.0)] = 0
        else:
            rgb = depth_height_rgb(dep, self.NEAR)
        hstyle = rgb is not None                                # height above the floor (Turbo), else the old distance colours
        if not hstyle:
            rgb = _cmap((dep - self.NEAR) / (self.FAR - self.NEAR))
            rgb[~valid] = 0
        W, H = im.size
        sw = int(round(W * 0.31))
        sh = int(round(sw * self.RH / self.RW))
        x0 = W - sw - 8
        y0 = bottom - 8 - 30 - sh                               # image top; the scale bar below it
        big = Image.fromarray(rgb).resize((sw, sh), Image.BILINEAR)
        i = int(np.clip(np.searchsorted(self.e["t"], t - 0.021), 0, len(self.e["t"]) - 1))
        pin = np.asarray(self.e["depth"][i], float)
        if getattr(self, "minimal", False):                    # RENDER_MINIMAL (render.py): the depth view, a tiny label, the bar
            y0 = bottom - 8 - 22 - sh
            dr.rectangle((x0 - 4, y0 - 18, W - 4, bottom - 4), fill=(15, 18, 24))
            dr.text((x0, y0 - 17), os.environ.get("RENDER_DEPTH_LABEL", "depth: height above floor") if hstyle else "depth", fill=(230, 230, 230), font=font)
            im.paste(big, (x0, y0))
            if hstyle:
                ramp = (_turbo_arr(np.linspace(0, 1, sw)) * 255).astype(np.uint8)[None].repeat(6, 0)
                im.paste(Image.fromarray(ramp), (x0, y0 + sh + 2))
                for cm in (0, 10, 20, 30):
                    xx = x0 + int((cm / 100 + 0.03) / 0.33 * (sw - 1))
                    dr.text((xx - 10, y0 + sh + 8), "%d cm" % cm, fill=(230, 230, 230), font=font)
                return
            ramp = _cmap(np.linspace(0, 1, sw))[None].repeat(6, 0)
            im.paste(Image.fromarray(ramp), (x0, y0 + sh + 2))
            for mtr in (0.5, 1, 2, 3):
                xx = x0 + int((mtr - self.NEAR) / (self.FAR - self.NEAR) * (sw - 1))
                dr.text((xx - 8, y0 + sh + 8), "%g m" % mtr, fill=(230, 230, 230), font=font)
            return
        tw = int(round(sw * 0.30))
        th = int(round(tw * pin.shape[0] / pin.shape[1]))
        ty = y0 - 40 - th - 8
        dr.rectangle((x0 - 6, ty - 6, W - 2, bottom - 2), fill=(15, 18, 24))
        # the policy's input (exact array fed at this step), white near
        g = (255 * (1.0 - np.clip(pin, 0, 1))).astype(np.uint8)
        im.paste(Image.fromarray(g).resize((tw, th), Image.NEAREST).convert("RGB"), (x0, ty))
        dr.text((x0 + tw + 8, ty), "policy input", fill=(240, 240, 240), font=font)
        dr.text((x0 + tw + 8, ty + 18), "%d x %d px, as fed" % (pin.shape[1], pin.shape[0]), fill=(200, 210, 220), font=font)
        dr.text((x0 + tw + 8, ty + 36), "white near, black far", fill=(200, 210, 220), font=font)
        # the RealSense-style view
        dr.text((x0, y0 - 38), "simulated RealSense depth, %s, 87x58 deg" % os.environ.get("ACPD_CAM_MOUNT", "chest"), fill=(240, 240, 240), font=font)
        dr.text((x0, y0 - 20), "black: no return (< 0.3 m or > 6 m)", fill=(200, 210, 220), font=font)
        im.paste(big, (x0, y0))
        ramp = _cmap(np.linspace(0, 1, sw))[None].repeat(8, 0)
        im.paste(Image.fromarray(ramp), (x0, y0 + sh + 3))
        for mtr in (0.5, 1, 2, 3):
            u = (mtr - self.NEAR) / (self.FAR - self.NEAR)
            xx = x0 + int(u * (sw - 1))
            dr.line((xx, y0 + sh + 1, xx, y0 + sh + 12), fill=(255, 255, 255))
            dr.text((xx - 8, y0 + sh + 12), "%g m" % mtr, fill=(230, 230, 230), font=font)
