"""Check plot_approach.py against renders (2026-11-30): for beams 1 and 4, at (a) the first beam-face contact and (b) each foot's
landing beyond the beam, the rendered side view (camera along the beam axis, as render_side.py) beside the plot's foot outline and
fixed points at the same instant, same scale. Also the deepest beam overlap with the collision spheres drawn, and penetration
statistics (beam contacts vs floor contacts).
    python check_approach.py SCENE_XML REC_DIR OUT_DIR"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from scipy.spatial import ConvexHull

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_approach as pa  # noqa: E402

W, H = 960, 540


def main():
    xml, rd, od = sys.argv[1:4]
    t, q, floor, cface, ctop = pa.load(rd)
    keep = np.where((q[:, 0] > -0.5) & (q[:, 0] < pa.BEAMS[-1] + 1.5))[0]; keep = np.arange(keep[0], keep[-1] + 1)
    t, q, floor = t[keep], q[keep], pa.debounce(floor[keep])
    m = mujoco.MjModel.from_xml_path(xml); d = mujoco.MjData(m)
    tip, heel, low, verts, cons = pa.replay(m, t, q)
    wins = pa.windows(t, floor, tip, heel)
    # penetration statistics: beam contacts (from replay) and floor contacts
    beam = {g for g in range(m.ngeom) if (m.geom(g).name or "").startswith("beam_solid_")}
    feet = [m.body(n).id for n in ("left_ankle_roll_link", "right_ankle_roll_link")]
    fl_pen = []
    for i in range(0, len(t), 25):
        d.qpos[:] = q[i]; mujoco.mj_fwdPosition(m, d)
        for j in range(d.ncon):
            c = d.contact[j]; a, b = int(c.geom1), int(c.geom2)
            if (m.geom_bodyid[a] in feet or m.geom_bodyid[b] in feet) and a not in beam and b not in beam:
                fl_pen.append(-c.dist * 1000)
    bpen = np.array([-c[5] * 1000 for c in cons]) if cons else np.zeros(1)
    print("penetration mm: beam contacts p50 %.1f p90 %.1f max %.1f (%d samples); floor contacts p50 %.1f p90 %.1f max %.1f" % (
        np.percentile(bpen, 50), np.percentile(bpen, 90), bpen.max(), len(bpen), np.percentile(fl_pen, 50), np.percentile(fl_pen, 90),
        max(fl_pen)))
    m.vis.global_.offwidth, m.vis.global_.offheight = max(W, m.vis.global_.offwidth), max(H, m.vis.global_.offheight)
    ren = mujoco.Renderer(m, H, W)
    opt = mujoco.MjvOption(); opt.geomgroup[4] = opt.geomgroup[5] = 1
    opt3 = mujoco.MjvOption(); opt3.geomgroup[3] = 1; opt3.geomgroup[4] = opt3.geomgroup[5] = 1
    cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.azimuth, cam.elevation, cam.distance = 90.0, 0.0, 4.0          # from beyond the beam's end (it is 2.4 m long)
    m.vis.global_.orthographic = 1; m.vis.global_.fovy = 0.80              # orthographic: true scale, 0.80 m of height in the frame
    rows = []
    for k in (0, 3):
        bx = pa.BEAMS[k]; n0, n1 = wins[k]; far_x = bx + pa.HW
        cf = [c for c in cons if n0 <= c[0] < n1 and abs(c[3] - bx) < 0.3]
        inst = []
        if cf:
            inst.append(("first face contact", min(c[0] for c in cf if c[2] == "face")))
        for f in (0, 1):
            land = [n for n in range(n0, n1) if floor[n, f] and not floor[n - 1, f] and heel[n, f, 0] > far_x - 0.25 and tip[n, f, 0] > bx]
            if land:
                inst.append(("%s foot lands beyond" % ("left" if f == 0 else "right"), land[0]))
        deep = max(cf, key=lambda c: -c[5]) if cf else None
        if deep:
            inst.append(("deepest overlap %.1f mm (collision spheres shown)" % (-deep[5] * 1000), deep[0]))
        for lab, n in inst:
            rows.append((k, bx, lab, n))
    fig, axs = plt.subplots(len(rows), 2, figsize=(18, 4.2 * len(rows)))
    for r, (k, bx, lab, n) in enumerate(rows):
        d.qpos[:] = q[n]; mujoco.mj_forward(m, d)
        cam.lookat[:] = [bx, float(q[n, 1]), 0.12]
        ren.update_scene(d, camera=cam, scene_option=opt3 if lab.startswith("deepest") else opt)
        img = ren.render()
        # camera: vertical FOV of the model's free camera; horizontal extent at distance 1 m
        hh = m.vis.global_.fovy / 2; hw = hh * W / H
        axs[r, 0].imshow(img, extent=[-hw, hw, 0.12 - hh, 0.12 + hh])
        axs[r, 0].set_title("render, 4x4 #%d, t %.3f s: %s (orthographic camera along the beam axis)" % (k + 1, t[n], lab), fontsize=9)
        ax = axs[r, 1]
        for f, col in ((0, "C0"), (1, "C1")):
            v = verts[f][n]; h = ConvexHull(v); p = v[np.append(h.vertices, h.vertices[0])]
            ax.plot(p[:, 0] - bx, p[:, 1], color=col, lw=1.5, label="%s foot outline" % ("left" if f == 0 else "right"))
            ax.plot(tip[n, f, 0] - bx, tip[n, f, 1], "o", color=col, ms=6); ax.plot(heel[n, f, 0] - bx, heel[n, f, 1], "s", color=col, ms=5)
        for c in cons:
            if c[0] == n and abs(c[3] - bx) < 0.3:
                ax.plot(c[3] - bx, c[4], "x" if c[2] == "face" else "s", color="red" if c[2] == "face" else "green", ms=9, mew=2)
        ax.add_patch(plt.Rectangle((-pa.HW, 0), 2 * pa.HW, pa.TOP, color="saddlebrown", alpha=0.75)); ax.axhline(0, color="k", lw=0.6)
        ax.set_xlim(-hw, hw); ax.set_ylim(0.12 - hh, 0.12 + hh); ax.set_aspect("equal"); ax.grid(alpha=0.3)
        ax.set_title("plot at the same instant (outline = visual mesh silhouette; dot = toe front point, square = heel back point)", fontsize=9)
        if r == 0:
            ax.legend(fontsize=8)
        axs[r, 0].set_xlim(-hw, hw); axs[r, 0].set_ylim(0.12 - hh, 0.12 + hh)
    fig.tight_layout(); fig.savefig(os.path.join(od, "check_beam1_beam4.png"), dpi=80)
    print("rows", [(k + 1, lab, round(float(t[n]), 3)) for k, bx, lab, n in rows])


if __name__ == "__main__":
    main()
