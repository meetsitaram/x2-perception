"""Approach + crossing chart per 4x4, at TRUE SCALE (user, 2026-11-30: "you cannot just plot the swing - you must also include the
approach"; then: the first version's foot point and scale did not match the renders).

v1 (plot_approach_v1.py) tracked one point: the bottom of the front sole sphere (2 cm behind and under the real toe front), on axes
that were not equal-scale; its "heel" was the upper toe sphere by mistake. This version draws the whole foot:
  - outline  = side silhouette of the foot's VISUAL mesh (what the renders show), every 80 ms, faint;
  - front tip / heel = the front-most / rear-most points of the foot's COLLISION spheres (what touches the world), as paths;
  - contacts are replayed from the recorded joint positions (mj_fwdPosition): red X = a foot touching a 4x4 FACE, green square =
    touching its TOP, at the contact point; the deepest penetration per foot is reported.
Window per beam: from the last moment both feet stood on the floor 15+ cm short of the face, until each foot has landed beyond the
beam (heel past the far face) and stayed on the floor 0.2 s. Lead = the foot whose front tip passes the far face first.
    python plot_approach.py SCENE_XML REC_DIR OUT_PNG [TITLE]"""
import glob
import json
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os as _os
if _os.environ.get("PLOT_DARK", "1") == "1":   # dark plots for night review (user, 2026-11-30)
    plt.style.use("dark_background")
INK = "w" if _os.environ.get("PLOT_DARK", "1") == "1" else "k"   # baseline / reference lines: visible on the dark style
import mujoco
import numpy as np
from scipy.spatial import ConvexHull

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from approach_metrics import split_contacts  # noqa: E402  (near / far / land-short classes, 2026-11-30)

BEAMS = [1.0 + 1.5 * k for k in range(10)]
HW, TOP = 0.0445, 0.089
STEP = 2                                  # every 2nd 1 ms sample
# fixed points in the foot (ankle-roll link) frame, from its collision spheres (r 2 cm): the front of the toe sphere at x 0.139 and the
# back of the heel spheres at x -0.065, both at sole-sphere centre height (z -0.053 / -0.051): points rigidly on the foot, no jumps
TIP_B = np.array([0.159, 0.0, -0.051])
HEEL_B = np.array([-0.085, 0.0, -0.053])


def load(rd):
    Z = [np.load(f) for f in sorted(glob.glob(os.path.join(rd, "sim_record_*.npz")))]
    cat = lambda k: np.concatenate([z[k] for z in Z])
    t = cat("t"); o = np.argsort(t, kind="stable")[::STEP]
    return t[o], cat("qpos")[o], cat("c_floor")[o], cat("c_face")[o], cat("c_top")[o]


def replay(m, t, q):
    """Per sample: collision-sphere front tip / heel (x, z) per foot, visual mesh vertices (world), beam contacts per foot."""
    d = mujoco.MjData(m)
    feet = [m.body(n).id for n in ("left_ankle_roll_link", "right_ankle_roll_link")]
    coll = [[g for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_contype[g]] for b in feet]
    vis = [[g for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH] for b in feet]
    beam = {g for g in range(m.ngeom) if (m.geom(g).name or "").startswith("beam_solid_")}
    g2f = {g: f for f in (0, 1) for g in coll[f]}
    mv = {}
    for f in (0, 1):
        g = vis[f][0]; mi = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[mi]:m.mesh_vertadr[mi] + m.mesh_vertnum[mi]].astype(float)
        mv[f] = (g, v[ConvexHull(v).vertices])                        # the hull's vertices give the same silhouette
    n = len(t)
    tip = np.zeros((n, 2, 2)); heel = np.zeros((n, 2, 2)); low = np.zeros((n, 2))
    verts = {f: np.zeros((n, len(mv[f][1]), 2), np.float32) for f in (0, 1)}
    cons = []                                                         # (sample, foot, kind 'face'/'top', x, z, dist)
    for i in range(n):
        d.qpos[:] = q[i]
        mujoco.mj_fwdPosition(m, d)
        for f in (0, 1):
            c = np.array([d.geom_xpos[g] for g in coll[f]]); r = np.array([m.geom_size[g][0] for g in coll[f]])
            R = d.xmat[feet[f]].reshape(3, 3); p = d.xpos[feet[f]]
            tip[i, f] = (p + R @ TIP_B)[[0, 2]]; heel[i, f] = (p + R @ HEEL_B)[[0, 2]]
            low[i, f] = float((c[:, 2] - r).min())
            g, v = mv[f]
            w = v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
            verts[f][i] = w[:, [0, 2]]
        for j in range(d.ncon):
            ct = d.contact[j]
            a, b = int(ct.geom1), int(ct.geom2)
            fg = a if a in g2f else (b if b in g2f else -1)
            if fg < 0 or (b if fg == a else a) not in beam:
                continue
            kind = "top" if abs(ct.frame[2]) > 0.7 else "face"
            cons.append((i, g2f[fg], kind, float(ct.pos[0]), float(ct.pos[2]), float(ct.dist)))
    return tip, heel, low, verts, cons


def debounce(c, k=10):
    c = c.copy()
    for f in range(c.shape[1]):
        for n in range(1, len(c)):
            if c[n, f] != c[n - 1, f] and not np.all(c[n:n + k, f] == c[n, f]):
                c[n, f] = c[n - 1, f]
    return c


def windows(t, floor, tip, heel):
    out = []
    hold = int(round(0.2 / (t[1] - t[0])))
    for bx in BEAMS:
        face_x, far_x = bx - HW, bx + HW
        beyond = floor & (heel[..., 0] > far_x)
        ends = []
        for f in (0, 1):                                              # each foot: first landing beyond that holds 0.2 s
            e = [n for n in np.where(beyond[:, f])[0] if beyond[n:n + hold, f].all()]
            ends.append(e[0] + hold if e else None)
        if None in ends:
            out.append(None); continue
        n_end = min(max(ends), len(t) - 1)
        near = (tip[..., 0] > face_x - 0.03) & (tip[..., 0] < far_x + 0.3)
        reach = [n for n in range(n_end) if near[n].any() and (tip[n, :, 0] > face_x - 0.6).all()]
        n1 = reach[0] if reach else n_end
        ok = np.where(floor[:n1, 0] & floor[:n1, 1] & (tip[:n1, 0, 0] < face_x - 0.15) & (tip[:n1, 1, 0] < face_x - 0.15))[0]
        n0 = ok[-1] if len(ok) else max(n1 - 300, 0)
        out.append((n0, n_end))
    return out


def panel(ax, t, floor, tip, heel, verts, cons, bx, n0, n1, label, every, fs=10, low=None):
    """One approach + crossing panel (beam centred at bx, window samples n0..n1); returns the summary line."""
    face_x, far_x = bx - HW, bx + HW
    tx = [np.argmax(tip[n0:n1, f, 0] > far_x) if (tip[n0:n1, f, 0] > far_x).any() else 10 ** 9 for f in (0, 1)]
    lead = 0 if tx[0] <= tx[1] else 1
    info = {}
    for f in (lead, 1 - lead):
        col, ls, role = ("C0", "-", "lead") if f == lead else ("C1", "--", "trail")
        side = "left" if f == 0 else "right"
        for n in range(n0, n1, every):
            v = verts[f][n]
            try:
                h = ConvexHull(v); p = v[np.append(h.vertices, h.vertices[0])]
                ax.plot(p[:, 0] - bx, p[:, 1], ls, color=col, lw=0.5, alpha=0.35)
            except Exception:
                pass
        ax.plot(tip[n0:n1, f, 0] - bx, tip[n0:n1, f, 1], ls, color=col, lw=2.0, label="%s foot (%s): toe front point" % (role, side))
        ax.plot(heel[n0:n1, f, 0] - bx, heel[n0:n1, f, 1], ":", color=col, lw=1.5, label="%s foot (%s): heel back point" % (role, side))
        cf = [c for c in cons if n0 <= c[0] < n1 and c[1] == f and abs(c[3] - bx) < 0.3]
        apex = n0 + int(np.argmax(low[n0:n1, f])) if low is not None else n0 + int(np.argmax(tip[n0:n1, f, 1]))
        nf, ff, lt, ot = split_contacts([c[3] for c in cf], np.array([c[2] for c in cf]), [c[0] for c in cf], bx, apex) if cf else [np.zeros(0, bool)] * 4
        for msk, mk, mc, mfc in ((nf, "x", "red", None), (ot, "s", "green", "none"), (ff, "x", "magenta", None), (lt, "s", "magenta", "none")):
            pts = [c for c, m_ in zip(cf, msk) if m_]
            if pts:
                ax.plot([c[3] - bx for c in pts], [c[4] for c in pts], mk, color=mc, ms=6, mew=1.5, **({"mfc": mfc} if mfc else {}))
        cr = n0 + tx[f] if tx[f] < 10 ** 9 else n1
        st = [n for n in range(n0, cr) if floor[n, f] and tip[n, f, 0] < face_x + 0.005]
        gap = (face_x - max(tip[n, f, 0] for n in st)) * 100 if st else float("nan")
        pen = [-c[5] * 1000 for c in cf]
        info[f] = dict(role=role, side=side, gap=gap, face=bool(nf.any()), top=bool(ot.any()), short=bool(ff.any() or lt.any()),
                       pen=max(pen) if pen else 0.0)
    L, T = info[lead], info[1 - lead]
    ax.set_title("%s: lead %s (blue), trail %s (orange) | closest stance toe to face: lead %.1f cm, trail %.1f cm\n"
                 "lead: near face %s, top %s, land short %s | trail: near face %s, top %s, land short %s | deepest penetration %.1f mm" % (
                     label, L["side"].upper(), T["side"].upper(), L["gap"], T["gap"], "HIT" if L["face"] else "no",
                     "TOUCH" if L["top"] else "no", "YES" if L["short"] else "no", "HIT" if T["face"] else "no", "TOUCH" if T["top"] else "no",
                     "YES" if T["short"] else "no",
                     max(L["pen"], T["pen"])), fontsize=fs)
    ax.add_patch(plt.Rectangle((-HW, 0), 2 * HW, TOP, color="saddlebrown", alpha=0.75))
    ax.axhline(0, color=INK, lw=0.6)
    ax.set_xlim(-0.75, 0.75); ax.set_ylim(-0.02, 0.36); ax.set_aspect("equal"); ax.grid(alpha=0.3)
    ax.legend(fontsize=6, loc="upper left", ncol=2)
    return dict(lead=L, trail=T, line="%s: lead %s gap %.1f cm face %s top %s short %s | trail %s gap %.1f cm face %s top %s short %s | max pen %.1f mm | t %.2f-%.2f" % (
        label, L["side"], L["gap"], L["face"], L["top"], L["short"], T["side"], T["gap"], T["face"], T["top"], T["short"], max(L["pen"], T["pen"]), t[n0], t[n1]))



SUBTITLE = ("TRUE SCALE side view (1 cm across = 1 cm up). Faint outlines = the foot's visual mesh silhouette every 80 ms. Thick line = toe "
            "front point (front of the toe collision sphere, 2 cm above the sole);\ndotted = heel back point. Red X = touching the 4x4's NEAR face, "
            "green square = touching its TOP, magenta = LAND SHORT (X far face, square far edge of the top while coming down). Window: from both feet on the floor 15+ cm short of the face until each has landed beyond it for 0.2 s.")


def main():
    xml, rd, out = sys.argv[1:4]
    title = sys.argv[4] if len(sys.argv) > 4 else ""
    t, q, floor, cface, ctop = load(rd)
    keep = (q[:, 0] > -0.5) & (q[:, 0] < BEAMS[-1] + 1.5)            # the walk over the beams (the recording also holds idle time)
    keep = np.arange(len(t))[keep]
    keep = np.arange(keep[0], keep[-1] + 1)
    t, q, floor, cface, ctop = t[keep], q[keep], floor[keep], cface[keep], ctop[keep]
    print("samples", len(t), "t %.2f-%.2f" % (t[0], t[-1]))
    floor = debounce(floor)
    m = mujoco.MjModel.from_xml_path(xml)
    tip, heel, low, verts, cons = replay(m, t, q)
    sd = float(os.environ.get("SLOPE_DEG", "0") or 0)                # beams10_up: heights relative to the ramp under each point
    if sd:
        g = lambda x: math.tan(math.radians(sd)) * np.clip(x - 0.5, 0, None)
        tip[..., 1] -= g(tip[..., 0]); heel[..., 1] -= g(heel[..., 0]); low -= g(tip[..., 0])
        for f in (0, 1):
            verts[f][..., 1] -= g(verts[f][..., 0])
        cons = [(c[0], c[1], c[2], c[3], c[4] - float(g(np.array(c[3]))), c[5]) for c in cons]
    np.savez_compressed(os.path.join(os.path.dirname(out), "approach_replay.npz"), t=t, tip=tip, heel=heel, low=low, floor=floor,
                        cons=np.array([(c[0], c[1], c[3], c[4], c[5]) for c in cons], dtype=float).reshape(-1, 5),
                        cons_kind=np.array([c[2] for c in cons]))
    wins = windows(t, floor, tip, heel)
    # 2026-11-30 (user: grade every crossing; show the reference crossings beside the export's own): GRADES=<json {beam: grade}> adds
    # each panel's grade to its title; REF_PANELS="dir:beam:label;dir:beam:label" draws those crossings of other recordings (same
    # scene) in a top row, each titled with its label (grade included by the caller).
    grades = json.load(open(os.environ["GRADES"])) if os.environ.get("GRADES") else {}
    refs = [r_.split(":") for r_ in os.environ.get("REF_PANELS", "").split(";") if r_]
    R0 = 1 if refs else 0
    fig, axs = plt.subplots(5 + R0, 2, figsize=(24, 22 + 4.4 * R0))
    lines = []
    every = int(round(0.08 / (t[1] - t[0])))
    for j, (rdir, rbeam, rlab) in enumerate(refs[:2]):
        t2, q2, f2, _, _ = load(rdir)
        k2 = np.arange(len(t2))[(q2[:, 0] > -0.5) & (q2[:, 0] < BEAMS[-1] + 1.5)]; k2 = np.arange(k2[0], k2[-1] + 1)
        t2, q2, f2 = t2[k2], q2[k2], debounce(f2[k2])
        tp2, hl2, lw2, vt2, cn2 = replay(m, t2, q2)
        w2 = windows(t2, f2, tp2, hl2)[int(rbeam) - 1]
        if w2 is not None:
            panel(axs[0, j], t2, f2, tp2, hl2, vt2, cn2, BEAMS[int(rbeam) - 1], w2[0], w2[1], "REFERENCE " + rlab, int(round(0.08 / (t2[1] - t2[0]))), low=lw2)
    for k, (bx, win) in enumerate(zip(BEAMS, wins)):
        ax = axs[R0 + k // 2, k % 2]
        if win is None:
            ax.set_title("4x4 #%d: no complete crossing" % (k + 1)); continue
        g_ = grades.get(str(k + 1))
        r = panel(ax, t, floor, tip, heel, verts, cons, bx, win[0], win[1], "4x4 #%d%s" % (k + 1, " - " + g_ if g_ else ""), every, low=low)
        lines.append(r["line"])
    for ax in axs[-1]:
        ax.set_xlabel("distance along the walk from the beam centre (m), equal scale")
    for ax in axs[:, 0]:
        ax.set_ylabel("height (m)")
    fig.suptitle((title + "\n" if title else "") + SUBTITLE, fontsize=12)
    fig.tight_layout(); fig.savefig(out, dpi=90)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
