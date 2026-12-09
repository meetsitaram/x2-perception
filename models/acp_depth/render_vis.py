"""Videos of ACP driven by the depth student, with the chest depth camera inset bottom right (eval/render.py + the depth
overlay of eval/overlays.py, with ACP's chest camera: the bracket pose at the training centre, 61.6 + 4 deg down, roll -1.5).

    python3 models/acp_depth/render_vis.py RUN_DIR SEED OUT.mp4 "caption" [--extra EP.npz] [--t0 S --t1 S]

--extra: the run's ACPD_EXTRA file for that episode: ACP's overlay (eval/overlays.py ACPOverlay) drawn from the maps ACP was
given, i.e. the student's estimate in a student run: planner tiles, tracker dots, planned landing rings, stance squares.
Apparatus: drawn from the eval's physics, or dressed from APPARATUS_SCENE only when that is the eval's own source scene.
"""
import os
import math
import pathlib
import sys

import numpy as np

# No apparatus dressing by default: one map per render (user, 2026-11-17: "don't have both overlapped together"). terrain-park's
# CAD export is a stale CAD revision (docs/FINDINGS.md B-app1) and drew a second pair of 4x4s over the eval's; without
# APPARATUS_SCENE the apparatus is drawn from the eval's own physics. APPARATUS_SCENE may name a scene that IS the eval's
# geometry (loco-manip-apparatus sim/scene_x2_env_mobility.xml, the source of its raster and walls).
REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "eval"))
import overlays  # noqa: E402
import render  # noqa: E402

# The camera of the run being rendered (ACPD_CAM_MOUNT chest / pelvis / waist, from the adapter): body, position, tilt and the
# training centre offsets. Until 2026-11-27 the chest pose was hard-coded here, so a waist-cam render showed a chest view.
sys.path.insert(0, str(REPO / "eval" / "adapters"))
from acp_depth import CAM_BODY, CAM_POS, CAM_DOWN, CAM_CENTRE, CAM_MOUNT  # noqa: E402
PITCH = CAM_DOWN + float(os.environ.get("ACPD_CAM_PITCH", CAM_CENTRE[0]))
ROLL = float(os.environ.get("ACPD_CAM_ROLL", CAM_CENTRE[1]))


def cam_R():
    p, r = math.radians(PITCH), math.radians(ROLL)
    Ry = np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]])
    Rx = np.array([[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]])
    return Ry @ Rx                                    # camera frame (x forward, y left, z up) in CAM_BODY


class Both:
    """ACP's overlay in the scene + the depth inset in the image."""

    def __init__(self, extra):
        self.inset = ChestDepthInset()
        self.acp = overlays.ACPOverlay(extra) if extra else None
        self.cameras = self.inset.cameras
        self.legend_text = (overlays.ACPOverlay.legend_text + " | grey: remembered, outside the depth camera's view now | orange: the depth camera's field of view (edges from the lens, outline on the ground)") if extra else None
        if self.acp is not None:
            self.acp.seen = self.seen
        # student runs: student-only overlay by default (user, 2026-12-06); ACP_OVERLAY=full restores the 2026-11-27 overlay
        self.student_only = self.acp is not None and os.environ.get("ACP_OVERLAY", "student") != "full"
        if self.student_only:
            self.acp.student_only = True
            self.legend_text = ("student's own heights: every cell the depth camera sees now (inside the orange outline), elsewhere only "
                                "cells over 4 cm | blue level to orange +0.45 m above its stance ground | solid red: no-go, over 0.45 m "
                                "(ACP's RISE_MAX) | discs: planned landings, squares: stance | inset: waist depth camera")

    # The fine student's memory (models/acp_depth/fine_student.py): the U-Net reads the current bird's-eye grid and the grids of
    # 4 / 8 / 12 camera frames before (25 Hz: 0.16 / 0.32 / 0.48 s), each built from that frame's depth only; the camera frame
    # itself is ACPD_CAM_DELAY_MS old (60-120 ms in robot mode). A cell has evidence when it is inside the waist camera's view
    # (87 x 58 deg, within 4 m, field of view only, no occlusion test) at one of those frames, for delays 60 / 90 / 120 ms.
    MEM_LAGS_S = (0.0, 0.16, 0.32, 0.48)
    DELAYS_S = (0.06, 0.09, 0.12)

    def evidence(self, P, t):
        import mujoco
        ins = self.inset
        z, m = getattr(self, "z_now", None), getattr(ins, "m", None)
        if z is None or m is None:
            return np.ones(len(P), bool)
        if getattr(self, "_ev_d", None) is None:
            self._ev_d = mujoco.MjData(m)
        key = round(float(t), 4)
        if getattr(self, "_ev_key", None) != key:            # camera poses of this frame's memory, computed once per frame
            poses = []
            for dl in self.DELAYS_S:
                for lg in self.MEM_LAGS_S:
                    k = int(np.clip(np.searchsorted(z["t"], t - dl - lg), 0, len(z["t"]) - 1))
                    dd = self._ev_d
                    nq = min(m.nq, z["qpos"].shape[1])
                    dd.qpos[:nq] = z["qpos"][k][:nq]
                    mujoco.mj_kinematics(m, dd)
                    mujoco.mj_camlight(m, dd)
                    poses.append((dd.cam_xpos[ins.cid].copy(), dd.cam_xmat[ins.cid].reshape(3, 3).copy()))
            self._ev_key, self._ev_poses = key, poses
        th, tw = math.tan(math.radians(29.0)), math.tan(math.radians(43.5))
        out = np.zeros(len(P), bool)
        for c, R in self._ev_poses:
            v = (np.asarray(P, float) - c) @ R                  # camera frame: x right, y up, -z forward
            zc = -v[:, 2]
            ok = (zc > 0.05) & (np.abs(v[:, 0]) < tw * zc) & (np.abs(v[:, 1]) < th * zc) & (np.linalg.norm(v, axis=1) < 4.0)
            out |= ok
        return out

    def seen(self, P):
        """True where the depth camera sees the point in this frame: inside its field of view and not behind what the depth image
        shows there (5 cm tolerance). Uses the inset's own render of this frame (the camera the student uses)."""
        ins = self.inset
        if getattr(ins, "depth", None) is None or not hasattr(ins, "d_now"):
            return np.ones(len(P), bool)
        d, cid = ins.d_now, ins.cid
        v = (np.asarray(P, float) - d.cam_xpos[cid]) @ d.cam_xmat[cid].reshape(3, 3)       # camera frame: x right, y up, -z forward
        zc = -v[:, 2]
        th = math.tan(math.radians(ins.FOVY / 2)); tw = th * ins.RW / ins.RH
        u = np.where(zc > 0.05, v[:, 0] / np.maximum(zc, 1e-6), 9.0); w = np.where(zc > 0.05, v[:, 1] / np.maximum(zc, 1e-6), 9.0)
        inside = (np.abs(u) < tw) & (np.abs(w) < th)
        col = np.clip(((u / tw + 1) / 2 * ins.RW).astype(int), 0, ins.RW - 1); row = np.clip(((1 - w / th) / 2 * ins.RH).astype(int), 0, ins.RH - 1)
        dep = ins.depth[row, col]
        return inside & (zc <= dep + 0.05)

    def footprint(self, scn, d, app, ground=None):
        """The depth camera's field of view where it meets the ground: a trapezoid (narrow near the robot, wide far away), as a
        thin orange outline 1 cm above the terrain (user, 2026-11-27: "trapezoid -- that's what I was expecting to get out of
        the render"). Each edge of the image is followed as a fan of rays, each ending where it first hits the terrain (the
        raster, 2 cm steps, up to 3 m); rays that hit nothing within 3 m end at 3 m."""
        import mujoco
        ins = self.inset
        gh = ground if ground is not None else app.height     # student mode: the student's own map, never the true terrain
        o = d.cam_xpos[ins.cid].copy(); Rm = d.cam_xmat[ins.cid].reshape(3, 3)
        th = math.tan(math.radians(ins.FOVY / 2)); tw = th * ins.RW / ins.RH
        edge = [(-1 + 2 * u, -1) for u in np.linspace(0, 1, 13)] + [(1, -1 + 2 * u) for u in np.linspace(0, 1, 9)][1:] + \
               [(1 - 2 * u, 1) for u in np.linspace(0, 1, 13)][1:] + [(-1, 1 - 2 * u) for u in np.linspace(0, 1, 9)][1:]
        pts = []
        for sx, sy in edge:
            v = Rm @ np.array([sx * tw, sy * th, -1.0]); v /= np.linalg.norm(v)
            hit = None
            for s_ in np.arange(0.1, 3.0, 0.02):
                q = o + v * s_
                if q[2] <= float(gh(q[0], q[1])) + 0.005:
                    hit = q; break
            hit = hit if hit is not None else o + v * 3.0
            pts.append(np.array([hit[0], hit[1], max(float(gh(hit[0], hit[1])), hit[2]) + 0.012]))
        segs = [(a_, b_, 0.008) for a_, b_ in zip(pts, pts[1:] + pts[:1])]
        segs += [(o, pts[c], 0.004) for c in (0, 12, 20, 32)]     # the field of view's four edges from the lens to the ground corners
        for a_, b_, w in segs:                                    # (user, 2026-11-27: "include the field of view lines in the render")
            if scn.ngeom >= scn.maxgeom:
                break
            g = scn.geoms[scn.ngeom]; scn.ngeom += 1
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).ravel(), np.array([1.0, 0.42, 0.0, 1.0], np.float32))   # orange (user, 2026-11-27: yellow was hard to see)
            mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, w, np.asarray(a_, float), np.asarray(b_, float))

    def scene(self, scn, x, d, app, t, z, k):
        self.inset.scene(scn, x, d, app, t, z, k)                  # first: this frame's depth image, for the seen / remembered test
        self.inset.d_now = d
        self.z_now = z
        if self.acp is not None:
            self.acp.scene(scn, x, d, app, t, z, k)
            if not self.student_only:
                self.footprint(scn, d, app)
            elif getattr(self.acp, "_P_last", None) is not None:    # the view outline on the student's own map heights
                P, ref = self.acp._P_last, self.acp._ref_last

                def gh(px, py):
                    dd = (P[:, 0] - px) ** 2 + (P[:, 1] - py) ** 2
                    j = int(np.argmin(dd))
                    return float(P[j, 2]) if dd[j] < 0.0081 else ref
                self.footprint(scn, d, app, ground=gh)

    def image(self, im, dr, t, top, bottom, font):
        self.inset.minimal = getattr(self, "minimal", True)
        self.inset.image(im, dr, t, top, bottom, font)


class ChestDepthInset(overlays.DepthOverlay):
    """The inset shows what the student saw: the physics geometry the camera is ray-cast against (robot groups 1-2,
    terrain 4, walls 5), never the render-only dressing (group 0), which can differ from the physics (the robot can walk
    through a drawn-only board, and the camera inside it went black)."""

    def scene(self, scn, x, d, app, t, z, k):
        if self.ren is None:
            import mujoco
            m = x.model
            self.m, self.cid = m, mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "realsense_sim")
            self.ren = mujoco.Renderer(m, self.RH, self.RW, max_geom=20000)
            self.ren.enable_depth_rendering()
            self.opt = mujoco.MjvOption()
            self.opt.geomgroup[:] = 0
            for g in (1, 2, 4, 5):
                self.opt.geomgroup[g] = 1
        self.ren.update_scene(d, camera=self.cid, scene_option=self.opt)
        self.depth = self.ren.render().copy()

    def __init__(self):
        self.e = dict(cam_R=cam_R(), cam_body=CAM_BODY, cam_pos=np.array(CAM_POS, float),
                      t=np.zeros(1), depth=np.zeros((1, 45, 80)))
        self.track = "acp_depth"
        R = self.e["cam_R"]
        xa, ya = R @ np.array([0.0, -1.0, 0.0]), R @ np.array([0.0, 0.0, 1.0])
        self.cameras = [dict(name="realsense_sim", body=CAM_BODY, pos=[float(v) for v in CAM_POS],
                             xyaxes=[float(v) for v in np.r_[xa, ya]], fovy=self.FOVY)]
        self.ren = None
        self.legend_text = None
        self.minimal = True


if __name__ == "__main__":
    run, seed, out, cap = pathlib.Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4]
    a = sys.argv[5:]
    t0 = float(a[a.index("--t0") + 1]) if "--t0" in a else None
    t1 = float(a[a.index("--t1") + 1]) if "--t1" in a else None
    extra = a[a.index("--extra") + 1] if "--extra" in a else None
    p = render.render(run, seed, "chase", "acp_depth", t0=t0, t1=t1, caption=cap, out_path=out, overlay=Both(extra))
    print("->", out)
