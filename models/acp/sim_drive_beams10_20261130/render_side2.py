"""Offline side renders of the beams10 drive from the recorded qpos (2026-11-30). Per 4x4: a FIXED camera on the robot's right
looking along the beam's long axis (beam square cross-section in the frame centre), 1280 x 720, 1/4 speed, from 1.0 s before the
first foot's crossing swing until 0.3 s after the second foot's; the 4x4s are drawn semi-transparent and shortened to +-0.45 m
(drawing only, the recorded physics is unchanged) so a toe at the face stays visible; a red dot on a foot's toe while that foot
touches a 4x4 face (recorded contact flags). Writes side_renders/beam_<k>.mp4 and beam_<k>_strip.png (6 frames).
    MUJOCO_GL=egl python render_side2.py REC_DIR OUT_DIR "LABEL"
Also writes course.mp4: a camera on the robot's right following the pelvis over all 10 beams (1/2 speed)."""
import sys
import glob
import importlib.util
import os

import cv2
import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
XML = os.path.join(HERE, "..", "..", "..", "deploy", "hiking", "sim", "scenes", "beams10", "scene.xml")
spec = importlib.util.spec_from_file_location("sp", os.path.join(HERE, "..", "swing_plots_20261130", "swing_plot.py"))
sp = importlib.util.module_from_spec(spec); spec.loader.exec_module(sp)
BEAMS = [1.0 + 1.5 * k for k in range(10)]
W, H, FPS, SLOW = 1280, 720, 30, 4
REC, OUT, LABEL = sys.argv[1], sys.argv[2], (sys.argv[3] if len(sys.argv) > 3 else "")


def main():
    os.makedirs(OUT, exist_ok=True)
    Z = [np.load(f) for f in sorted(glob.glob(os.path.join(REC, "sim_record_*.npz")))]
    t = np.concatenate([z["t"] for z in Z]); q = np.concatenate([z["qpos"] for z in Z]); face = np.concatenate([z["c_face"] for z in Z])
    o = np.argsort(t, kind="stable"); t, q, face = t[o], q[o], face[o]
    m = mujoco.MjModel.from_xml_path(XML); d = mujoco.MjData(m)
    m.vis.global_.offwidth, m.vis.global_.offheight = W, H
    for g in range(m.ngeom):
        if (m.geom(g).name or "").startswith("beam_solid_"):
            m.geom_size[g][1] = 0.45; m.geom_rgba[g] = [0.55, 0.33, 0.15, 0.45]; m.geom_matid[g] = -1
    feet = [m.body(n).id for n in ("left_ankle_roll_link", "right_ankle_roll_link")]
    sph = [[g for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE] for b in feet]
    toe_g = [max(s, key=lambda g: m.geom_pos[g][0] - 10 * abs(m.geom_pos[g][1])) for s in sph]
    heel_g = [min(s, key=lambda g: m.geom_pos[g][0] + 10 * abs(m.geom_pos[g][1])) for s in sph]
    idx = np.arange(0, len(t), 2)
    toe = np.zeros((len(idx), 2, 3)); heel = np.zeros((len(idx), 2, 3))
    for n, i in enumerate(idx):
        d.qpos[:] = q[i]; mujoco.mj_kinematics(m, d)
        for f in (0, 1):
            toe[n, f] = d.geom_xpos[toe_g[f]] - [0, 0, m.geom_size[toe_g[f]][0]]; heel[n, f] = d.geom_xpos[heel_g[f]] - [0, 0, m.geom_size[heel_g[f]][0]]
    tt = t[idx]
    ren = mujoco.Renderer(m, H, W)
    opt = mujoco.MjvOption(); opt.geomgroup[4] = opt.geomgroup[5] = 1
    cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.azimuth, cam.elevation, cam.distance = 90.0, 0.0, 1.0          # looking along +y from y = -1 (the robot's right, walking +x)
    for k, bx in enumerate(BEAMS):
        tb, hb = toe.copy(), heel.copy(); tb[..., 0] -= bx; hb[..., 0] -= bx
        cr = sorted([(f, c) for f in (0, 1) for c in [sp.crossing(tt, tb, hb, f)] if c], key=lambda fc: tt[fc[1][0]])
        if len(cr) < 2:
            print("beam %d: %d crossings, skipped" % (k + 1, len(cr))); continue
        t0, t1 = tt[cr[0][1][0]] - 1.0, tt[cr[1][1][1]] + 0.3
        cam.lookat[:] = [bx, 0.0, 0.08]
        vw = cv2.VideoWriter(os.path.join(OUT, "beam_%d.mp4" % (k + 1)), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
        marks = [tt[cr[r][1][0]] + s * (tt[cr[r][1][1]] - tt[cr[r][1][0]]) for r in (0, 1) for s in (0.0, 0.4, 0.8)]
        strip = {}
        ts = np.arange(t0, t1, 1.0 / (FPS * SLOW))
        for tf in list(ts) + marks:
            i = int(np.clip(np.searchsorted(t, tf), 0, len(t) - 1))
            d.qpos[:] = q[i]; mujoco.mj_forward(m, d)
            ren.update_scene(d, camera=cam, scene_option=opt)
            for f in (0, 1):
                if face[max(i - 5, 0):i + 5, f].any():        # touching a 4x4 face in this frame's +-5 ms
                    sc = ren.scene
                    if sc.ngeom < sc.maxgeom:
                        p = d.geom_xpos[toe_g[f]].copy(); p[1] -= 0.08
                        mujoco.mjv_initGeom(sc.geoms[sc.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.015, 0, 0]), p,
                                            np.eye(3).ravel(), np.array([1, 0, 0, 1], np.float32)); sc.ngeom += 1
            img = cv2.cvtColor(ren.render(), cv2.COLOR_RGB2BGR)
            cv2.putText(img, "4x4 #%d  t %.2f s  1/4 speed  robot's right side; red dot = foot touching the 4x4 face" % (k + 1, t[i]),
                        (16, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            cv2.putText(img, "1st foot %s  2nd foot %s  (%s)" % ("LR"[cr[0][0]], "LR"[cr[1][0]], LABEL),
                        (16, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            if tf in marks:
                strip[tf] = img
            else:
                vw.write(img)
        vw.release()
        row = [cv2.resize(strip[tf], (W // 3, H // 3)) for tf in marks]
        cv2.imwrite(os.path.join(OUT, "beam_%d_strip.png" % (k + 1)), np.vstack([np.hstack(row[:3]), np.hstack(row[3:])]))
        print("beam %d: %.2f-%.2f s, frames %d" % (k + 1, t0, t1, len(ts)), flush=True)

    # the whole course: camera on the robot's right, following the pelvis, 1/2 speed
    cam2 = mujoco.MjvCamera(); cam2.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam2.azimuth, cam2.elevation, cam2.distance = 90.0, -8.0, 2.6
    vw = cv2.VideoWriter(os.path.join(OUT, "course.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    xs = q[:, 0]; on = np.where((xs > BEAMS[0] - 1.2) & (xs < BEAMS[-1] + 0.8))[0]
    for tf in np.arange(t[on[0]], t[on[-1]], 1.0 / (FPS * 2)):
        i = int(np.clip(np.searchsorted(t, tf), 0, len(t) - 1))
        d.qpos[:] = q[i]; mujoco.mj_forward(m, d)
        cam2.lookat[:] = [q[i, 0], 0.0, 0.35]
        ren.update_scene(d, camera=cam2, scene_option=opt)
        img = cv2.cvtColor(ren.render(), cv2.COLOR_RGB2BGR)
        cv2.putText(img, "%s   t %.1f s   1/2 speed   robot's right side" % (LABEL, t[i]), (16, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        vw.write(img)
    vw.release(); print("course.mp4 done", flush=True)


if __name__ == "__main__":
    main()
