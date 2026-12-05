"""Approach + crossing chart per 4x4 (user, 2026-11-30: "you cannot just plot the swing - you must also include the approach -
closest first step to the beam, and end only after both feet stepped on the other side").
Window per beam: from the moment the LAST step that lands before the beam lands (the step closest to the beam, either foot) - minus
that step's own flight, so the step itself is drawn - until both feet stand beyond the beam. Both feet's toe tips, side view.
    python plot_approach.py SCENE_XML REC_DIR OUT_PNG [TITLE]"""
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

BEAMS = [1.0 + 1.5 * k for k in range(10)]
HW, TOP = 0.0445, 0.089


def main():
    xml, rd, out = sys.argv[1:4]
    title = sys.argv[4] if len(sys.argv) > 4 else ""
    Z = [np.load(f) for f in sorted(glob.glob(os.path.join(rd, "sim_record_*.npz")))]
    t = np.concatenate([z["t"] for z in Z]); q = np.concatenate([z["qpos"] for z in Z]); face = np.concatenate([z["c_face"] for z in Z])
    flo = np.concatenate([z["c_floor"] for z in Z])
    o = np.argsort(t, kind="stable"); t, q, face, flo = t[o], q[o], face[o], flo[o]
    idx = np.arange(0, len(t), 2); t, q, face, flo = t[idx], q[idx], face[idx], flo[idx]
    m = mujoco.MjModel.from_xml_path(xml); d = mujoco.MjData(m)
    feet = [m.body(n).id for n in ("left_ankle_roll_link", "right_ankle_roll_link")]
    sph = [[g for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE] for b in feet]
    toe_g = [max(s, key=lambda g: m.geom_pos[g][0] - 10 * abs(m.geom_pos[g][1])) for s in sph]
    heel_g = [min(s, key=lambda g: m.geom_pos[g][0] + 10 * abs(m.geom_pos[g][1])) for s in sph]
    toe = np.zeros((len(t), 2, 3)); heel = np.zeros((len(t), 2, 3))
    for n in range(len(t)):
        d.qpos[:] = q[n]; mujoco.mj_kinematics(m, d)
        for f in (0, 1):
            toe[n, f] = d.geom_xpos[toe_g[f]] - [0, 0, m.geom_size[toe_g[f]][0]]
            heel[n, f] = d.geom_xpos[heel_g[f]] - [0, 0, m.geom_size[heel_g[f]][0]]
    down = flo.copy()                                                 # [n, foot] touching the floor (recorded contact)
    for f in (0, 1):                                                  # ignore flickers shorter than 20 ms
        c = down[:, f]
        for n in range(1, len(c)):
            if c[n] != c[n - 1] and not np.all(c[n:n + 10] == c[n]):
                c[n] = c[n - 1]
    fig, axs = plt.subplots(2, 5, figsize=(28, 10), sharey=True)
    lines = []
    for k, bx in enumerate(BEAMS):
        ax = axs.flat[k]
        face_x = bx - HW
        # end: both feet down beyond the beam (heel past the far face)
        past = down & (heel[..., 0] > bx + HW)
        both = np.where(past[:, 0] & past[:, 1])[0]
        if not len(both):
            continue
        t_end = both[0]
        # landings before the beam: a foot goes down with its toe short of the face; the last one before t_end, either foot
        lands = []
        for f in (0, 1):
            dn = down[:, f]
            for n in np.where(dn[1:] & ~dn[:-1])[0] + 1:
                if n < t_end and toe[n, f, 0] < face_x and toe[n, f, 0] > face_x - 1.2:
                    lands.append((n, f))
        if not lands:
            continue
        n_last, f_last = max(lands)
        # start the window at the lift-off of that closest step (so the step itself is drawn)
        # start: the last moment before anything reaches the beam (first face contact, or the first crossing) when both feet stood on
        # the floor at least 15 cm short of the face - so the approach steps of BOTH feet are drawn (user, 2026-11-30)
        near = face & (np.abs(toe[..., 0] - face_x) < 0.2)
        reach = [n for n in range(len(t)) if n < t_end and (near[n].any() or (toe[n, :, 0] > face_x).any()) and (toe[n, :, 0] > face_x - 0.6).all()]
        n_first = reach[0] if reach else n_last
        ok = np.where(down[:n_first, 0] & down[:n_first, 1] & (toe[:n_first, 0, 0] < face_x - 0.15) & (toe[:n_first, 1, 0] < face_x - 0.15))[0]
        n0 = ok[-1] if len(ok) else max(n_first - 400, 0)
        w = slice(n0, t_end + 1)
        # lead = the foot whose toe passes over the far face first; colour by lead / trail, not by side (user, 2026-11-30)
        tx = [np.argmax(toe[w, f, 0] > bx + HW) if (toe[w, f, 0] > bx + HW).any() else 10 ** 9 for f in (0, 1)]
        lead = 0 if tx[0] <= tx[1] else 1
        for f in (lead, 1 - lead):
            col, ls, nm = ("C0", "-", "lead") if f == lead else ("C1", "--", "trail")
            ax.plot(toe[w, f, 0] - bx, toe[w, f, 2], ls, color=col, lw=1.8, label="%s foot (%s)" % (nm, "left" if f == 0 else "right"))
            hit = np.where(face[w][:, f] & (np.abs(toe[w, f, 0] - face_x) < 0.2))[0]      # this beam's face only
            if len(hit):
                ax.plot(toe[w, f, 0][hit] - bx, toe[w, f, 2][hit], "x", color="red", ms=7, mew=2)
            # where the foot stood (flat) inside the window: footprints on the floor
            st = np.where(down[w][:, f])[0]
            if len(st):
                segs = np.split(st, np.where(np.diff(st) > 1)[0] + 1)
                for s in segs:
                    a, b = toe[w, f, 0][s[0]] - bx, heel[w, f, 0][s[0]] - bx
                    ax.plot([b, a], [-0.006 - 0.006 * f] * 2, color=col, lw=5, solid_capstyle="butt")
        gap = face_x - toe[n_last, f_last, 0]
        nhit = [int((face[w][:, f] & (np.abs(toe[w, f, 0] - face_x) < 0.2)).any()) for f in (0, 1)]
        lines.append("4x4 #%d: closest step before the beam: %s toe %.1f cm from the face | face contact: left %s, right %s"
                     % (k + 1, "left" if f_last == 0 else "right", gap * 100, "yes" if nhit[0] else "no", "yes" if nhit[1] else "no"))
        ax.add_patch(plt.Rectangle((-HW, 0), 2 * HW, TOP, color="saddlebrown", alpha=0.8))
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xlim(-0.7, 0.6); ax.set_ylim(-0.02, 0.3); ax.grid(alpha=0.3)
        ax.set_title("4x4 #%d: lead = %s (blue), trail = %s (orange)\nclosest step %s, toe %.1f cm from face | face hit: lead %s, trail %s" % (
            k + 1, "LEFT" if lead == 0 else "RIGHT", "RIGHT" if lead == 0 else "LEFT", "L" if f_last == 0 else "R", gap * 100,
            "YES" if nhit[lead] else "no", "YES" if nhit[1 - lead] else "no"), fontsize=10)
        ax.legend(fontsize=8, loc="upper left")
    for ax in axs[1]:
        ax.set_xlabel("distance along the walk from the beam centre (m)")
    for ax in axs[:, 0]:
        ax.set_ylabel("toe tip height (m)")
    fig.suptitle((title + "\n" if title else "") + "Approach and crossing: from the last moment both feet stood 15+ cm short of the face until both "
                 "feet stand beyond it. Toe tips: BLUE solid = lead foot (crosses first), ORANGE dashed = trail foot; bars under the floor = where each foot stood flat; "
                 "red X = touching the 4x4 face", fontsize=11)
    fig.tight_layout(); fig.savefig(out, dpi=100)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
