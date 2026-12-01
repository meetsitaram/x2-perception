"""Swing plots of the beams10 sim drive (2026-11-30): toe tip of both feet by forward kinematics of the scene model from the
recorded qpos (bridge_run.py SIM_RECORD chunks), one panel per 4x4 (x = 1.0 + 1.5 k), beam centred; the foot that crosses first
solid blue, the second dashed orange, dot = lift-off, red X = a 4x4 face contact by that foot (toe position at that instant).
    python plot_beams10.py SCENE_XML REC_DIR OUT_DIR"""
import glob
import importlib.util
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("sp", os.path.join(HERE, "..", "swing_plots_20261130", "swing_plot.py"))
sp = importlib.util.module_from_spec(spec); spec.loader.exec_module(sp)
HW, TOP = sp.HW, sp.TOP
BEAMS = [1.0 + 1.5 * k for k in range(10)]


def main():
    xml, rd, od = sys.argv[1:4]
    fs = sorted(glob.glob(os.path.join(rd, "sim_record_*.npz")))
    Z = [np.load(f) for f in fs]
    t = np.concatenate([z["t"] for z in Z]); q = np.concatenate([z["qpos"] for z in Z]); face = np.concatenate([z["c_face"] for z in Z])
    o = np.argsort(t, kind="stable"); t, q, face = t[o], q[o], face[o]
    m = mujoco.MjModel.from_xml_path(xml); d = mujoco.MjData(m)
    feet = [m.body(n).id for n in ("left_ankle_roll_link", "right_ankle_roll_link")]
    sph = [[g for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE] for b in feet]
    toe_g = [max(s, key=lambda g: m.geom_pos[g][0] - 10 * abs(m.geom_pos[g][1])) for s in sph]
    heel_g = [min(s, key=lambda g: m.geom_pos[g][0] + 10 * abs(m.geom_pos[g][1])) for s in sph]
    step = 2                                                   # 500 Hz is plenty for the curves
    idx = np.arange(0, len(t), step)
    toe = np.zeros((len(idx), 2, 3)); heel = np.zeros((len(idx), 2, 3))
    for n, i in enumerate(idx):
        d.qpos[:] = q[i]; mujoco.mj_kinematics(m, d)
        for f in (0, 1):
            toe[n, f] = d.geom_xpos[toe_g[f]] - [0, 0, m.geom_size[toe_g[f]][0]]
            heel[n, f] = d.geom_xpos[heel_g[f]] - [0, 0, m.geom_size[heel_g[f]][0]]
    tt, fc = t[idx], face[idx]
    fig, axs = plt.subplots(2, 5, figsize=(26, 9), sharex=True, sharey=True)
    rows = []
    for k, bx in enumerate(BEAMS):
        ax = axs.flat[k]
        tb, hb = toe.copy(), heel.copy(); tb[..., 0] -= bx; hb[..., 0] -= bx
        cr = [(f, sp.crossing(tt, tb, hb, f)) for f in (0, 1)]
        cr = sorted([(f, c) for f, c in cr if c], key=lambda fc_: tt[fc_[1][0]])
        desc = []
        for rank, (f, (a, b)) in enumerate(cr):
            xr, zz = tb[a:b + 1, f, 0], tb[a:b + 1, f, 2]
            col, ls = ("C0", "-") if rank == 0 else ("C1", "--")
            ax.plot(xr, zz, ls, color=col, lw=1.6); ax.plot(xr[0], zz[0], "o", color=col, ms=5)
            near = (np.abs(tb[:, f, 0]) < 0.3)
            hits = np.where(fc[:, f] & near)[0]
            for h in hits[::25]:
                ax.plot(tb[h, f, 0], tb[h, f, 2], "x", color="red", ms=9, mew=2)
            first_hit = tt[hits[0]] if len(hits) else None
            desc.append("%s %s: lift-off %.1f cm before face, over top %.1f cm, face hits %s" % (
                ["1st", "2nd"][rank], "LR"[f], 100 * (sp.FACE - xr[0]), 100 * (zz[int(np.argmax(xr >= sp.FACE))] - TOP),
                "none" if first_hit is None else "yes (%.2f s; its swing %.2f-%.2f s)" % (first_hit, tt[a], tt[b])))
        ax.add_patch(plt.Rectangle((-HW, 0), 2 * HW, TOP, color="saddlebrown", alpha=0.8)); ax.axhline(0, color="k", lw=0.5)
        ax.set_title("4x4 #%d (x = %.1f m)" % (k + 1, bx), fontsize=10); ax.grid(alpha=0.3)
        ax.text(0.02, 0.98, "\n".join(desc), transform=ax.transAxes, va="top", fontsize=7.5)
        rows.append((k + 1, desc))
    axs[0, 0].set_xlim(-0.45, 0.45); axs[0, 0].set_ylim(-0.01, 0.32)
    for ax in axs[1]:
        ax.set_xlabel("distance along the walk from the beam centre (m)")
    for ax in axs[:, 0]:
        ax.set_ylabel("toe tip height (m)")
    fig.suptitle("Sim drive over 10 solid 8.9 cm 4x4s: release s3_v2 23,000 (robot's pair), perfect maps, no student, no strike bump. "
                 "Blue = foot that crosses first, orange dashed = second, dot = lift-off, red X = 4x4 face contact", fontsize=11)
    fig.tight_layout(); fig.savefig(os.path.join(od, "beams10_swings.png"), dpi=100)
    for k, desc in rows:
        print("beam %d: %s" % (k, " | ".join(desc)))


if __name__ == "__main__":
    main()
