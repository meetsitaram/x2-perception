"""Stairs course metrics, grades and true-scale chart for one deploy-sim walk on scene stairs2 (2026-11-30; user: one or two straight
solid staircases, per-riser true-scale chart, riser / tread contacts, stance gap, lift-off, clearance over the nose, GOOD / MIXED / BAD).

Scene stairs2 (deploy/hiking/sim/make_scene.py STAIRS2): flight A 5 risers x 10 cm, treads 30 cm, first riser at x 1.5 m; flight B 5 risers
x 15 cm, treads 28 cm, first riser at x 7.5 m; each up to a 1.2 m landing and down again. Only the 10 ASCENDING risers are graded; the
descents count for completion (falls). The recording (sim_record_*.npz: t, qpos) is replayed with mj_fwdPosition as plot_approach.py
does (same foot points: collision-sphere toe front TIP_B / heel back HEEL_B; lowest sphere point for clearance).

Per riser r (face x_r, top z_r), per foot (lead = the foot whose crossing swing lands first):
  stance_gap_cm    x_r - the toe's foremost x during its last stance below z_r before the crossing swing (negative = toe past the face)
  liftoff_gap_cm   x_r - toe x where the crossing swing left its support
  clear_cm         lowest foot point over z_r while the foot straddles the nose line (heel behind, toe 1+ cm past x_r) in that swing
  riser_hit        any contact with riser r's face (horizontal normal) from the start of that stance until the landing
  hit_before_lift  a riser-r face contact during that stance (toe stubbed / pressed against the riser before lifting)
  nose_scrape      contact on riser r's nose (upward normal, within 3 cm past x_r) during the swing, before the landing
  overhang_cm      x_r - heel x at the landing when the foot lands on tread r (heel hanging over the nose; <= 0 = whole foot on it)
Grades: BAD   a riser contact before that foot's lift-off, an overhang >= 11 cm (half the foot), or a foot that never crossed (fell / stopped)
        GOOD  no riser contact, no nose scrape, clearance > 1 cm and overhang <= 3 cm for both feet
        MIXED everything else
DESCENT (2026-11-30 late, next-run plan; user: "we need atleast the heel part on the tread"): per descending edge k (nosing at x_e,
the lower tread from x_e to x_e + T), per foot, its FIRST landing on that lower tread:
  heel_gap_cm      heel back x - x_e (the riser behind the landing; the target is ~3 cm; < 0 = heel over the riser line)
  support_cm       x_e + T - heel back x (rear foot on the tread; < 10 cm is short; the toe may overhang)
  toe_over_cm      toe tip x - (x_e + T) (positive = toe over the next nosing; not penalised by itself)
  nosing_heel      a heel / rear-sole sphere (local x <= 0) touched the nosing of the tread being left (within 3 cm of x_e, at its
                   level) during the swing that ended in this landing
  skipped          the foot came from two or more treads up
    python stairs_metrics.py SCENE_XML REC_DIR [TITLE]   -> REC_DIR/stairs_metrics.json, REC_DIR/stairs.png
"""
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
if os.environ.get("PLOT_DARK", "1") == "1":
    plt.style.use("dark_background")
INK = "w" if os.environ.get("PLOT_DARK", "1") == "1" else "k"
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

STAIRS2 = ((1.5, 0.10, 0.30), (7.5, 0.15, 0.28))     # as make_scene.py: (first riser x, riser height, tread depth)
LANDING = 1.2
DESC = [(xa + 5 * T + LANDING + k * T, (5 - k) * h, (4 - k) * h, T, fl) for fl, (xa, h, T) in enumerate(STAIRS2) for k in range(5)]   # (x_e, upper, lower, T, flight)
RISERS = [(xa + (k - 1) * T, k * h, (k - 1) * h, fl) for fl, (xa, h, T) in enumerate(STAIRS2) for k in range(1, 6)]   # (x, top, base, flight)
END_X = STAIRS2[-1][0] + 4 * STAIRS2[-1][2] + LANDING + 5 * STAIRS2[-1][2]
TIP_B = np.array([0.159, 0.0, -0.051])
HEEL_B = np.array([-0.085, 0.0, -0.053])
STEP = 2
OVER_BAD, OVER_GOOD, CLEAR_GOOD = 11.0, 3.0, 1.0


def load(rd):
    Z = [np.load(f) for f in sorted(glob.glob(os.path.join(rd, "sim_record_*.npz")))]
    t = np.concatenate([z["t"] for z in Z]); o = np.argsort(t, kind="stable")[::STEP]
    return t[o], np.concatenate([z["qpos"] for z in Z])[o]


def replay(m, q):
    d = mujoco.MjData(m)
    feet = [m.body(n).id for n in ("left_ankle_roll_link", "right_ankle_roll_link")]
    coll = [[g for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_contype[g]] for b in feet]
    g2f = {g: f for f in (0, 1) for g in coll[f]}
    g_heel = {g for f in (0, 1) for g in coll[f] if m.geom_pos[g][0] <= 0.0}     # heel / rear-sole spheres (next_terms.HEEL_X_MAX)
    world = {g for g in range(m.ngeom) if m.geom_bodyid[g] == 0}
    n = len(q)
    tip = np.zeros((n, 2, 2)); heel = np.zeros((n, 2, 2)); low = np.zeros((n, 2)); on = np.zeros((n, 2), bool); sup = np.full((n, 2), np.nan)
    cons = []                                                             # (sample, foot, 'face' / 'up', x, z)
    pel = np.zeros((n, 3))
    for i in range(n):
        d.qpos[:] = q[i]
        mujoco.mj_fwdPosition(m, d)
        pel[i] = d.qpos[:3]
        for f in (0, 1):
            c = np.array([d.geom_xpos[g] for g in coll[f]]); r = np.array([m.geom_size[g][0] for g in coll[f]])
            R = d.xmat[feet[f]].reshape(3, 3); p = d.xpos[feet[f]]
            tip[i, f] = (p + R @ TIP_B)[[0, 2]]; heel[i, f] = (p + R @ HEEL_B)[[0, 2]]
            low[i, f] = float((c[:, 2] - r).min())
        for j in range(d.ncon):
            ct = d.contact[j]
            a, b = int(ct.geom1), int(ct.geom2)
            fg = a if a in g2f else (b if b in g2f else -1)
            if fg < 0 or (b if fg == a else a) not in world or ct.dist > 0.002:
                continue
            f = g2f[fg]
            if abs(ct.frame[2]) > 0.7:
                on[i, f] = True; sup[i, f] = float(ct.pos[2]) if np.isnan(sup[i, f]) else max(sup[i, f], float(ct.pos[2]))
                cons.append((i, f, "up", float(ct.pos[0]), float(ct.pos[2]), fg in g_heel))
            else:
                cons.append((i, f, "face", float(ct.pos[0]), float(ct.pos[2]), fg in g_heel))
    return tip, heel, low, on, sup, cons, pel


def debounce(c, k=10):
    c = c.copy()
    for f in range(c.shape[1]):
        for n in range(1, len(c)):
            if c[n, f] != c[n - 1, f] and not np.all(c[n:n + k, f] == c[n, f]):
                c[n, f] = c[n - 1, f]
    return c


def stances(on, sup, tip, heel, f):
    """[(start, end, support height, max toe x, heel x at start)] for foot f."""
    out, n, N = [], 0, len(on)
    while n < N:
        if on[n, f]:
            e = n
            while e + 1 < N and on[e + 1, f]:
                e += 1
            z = np.nanmedian(sup[n:e + 1, f]) if np.isfinite(sup[n:e + 1, f]).any() else 0.0
            out.append((n, e, float(z), float(tip[n:e + 1, f, 0].max()), float(heel[n, f, 0])))
            n = e + 1
        else:
            n += 1
    return out


def riser_rows(t, tip, heel, low, on, sup, cons, pel):
    rows = []
    st = [stances(on, sup, tip, heel, f) for f in (0, 1)]
    for r, (xr, zr, zb, fl) in enumerate(RISERS):
        per = {}
        for f in (0, 1):
            S = st[f]; cr = None
            for i in range(len(S) - 1):
                if S[i][2] < zr - 0.02 and S[i + 1][2] >= zr - 0.02 and S[i][3] < xr + 0.05 and S[i + 1][4] > xr - 0.25:
                    cr = i; break
            if cr is None:
                per[f] = None; continue
            s0, s1, _, tx, _ = S[cr]; l0 = S[cr + 1][0]
            cf = [c for c in cons if c[1] == f and s0 <= c[0] <= l0]
            face = [c for c in cf if c[2] == "face" and abs(c[3] - xr) < 0.03 and c[4] < zr - 0.005]
            nose = [c for c in cf if c[2] == "up" and s1 < c[0] < l0 - 10 and xr - 0.005 <= c[3] <= xr + 0.03 and abs(c[4] - zr) < 0.01]
            sw = np.arange(s1 + 1, l0)
            strad = [i for i in sw if heel[i, f, 0] < xr and tip[i, f, 0] > xr + 0.01]     # toe 1+ cm past the face (not a toe pressed into it)
            land_z = S[cr + 1][2]
            per[f] = dict(stance_gap_cm=round((xr - tx) * 100, 1), liftoff_gap_cm=round((xr - tip[s1, f, 0]) * 100, 1),
                          clear_cm=round((min(low[i, f] for i in strad) - zr) * 100, 1) if strad else None,
                          riser_hit=bool(face), hit_before_lift=any(c[0] <= s1 for c in face), nose_scrape=bool(nose),
                          overhang_cm=round((xr - S[cr + 1][4]) * 100, 1) if abs(land_z - zr) < 0.02 else None,
                          t_land=float(t[l0]), n0=int(s0), n1=int(l0))
        ok = [f for f in (0, 1) if per[f] is not None]
        lead = min(ok, key=lambda f: per[f]["t_land"]) if ok else 0
        row = dict(riser=r + 1, flight="AB"[fl], x=xr, top_cm=round(zr * 100, 1), riser_cm=round((zr - zb) * 100, 1),
                   lead=dict(per[lead] or {}, side="LR"[lead]), trail=dict(per[1 - lead] or {}, side="LR"[1 - lead]),
                   crossed=len(ok))
        row["grade"] = grade(row)
        rows.append(row)
    return rows


def descent_rows(t, tip, heel, on, sup, cons):
    """First landing of each foot on each lower tread of the descents (DESC); see the module doc."""
    TIPX = lambda i, f: tip[i, f, 0]
    out = []
    st = [stances(on, sup, tip, heel, f) for f in (0, 1)]
    for k, (xe, zu, zl, T, fl) in enumerate(DESC):
        for f in (0, 1):
            S = st[f]
            for i in range(1, len(S)):
                s0, s1, z, _, hx = S[i]
                if abs(z - zl) < 0.025 and xe - 0.12 <= hx <= xe + T + 0.02 and S[i - 1][2] > zl + 0.05:
                    p0 = S[i - 1][1]                                           # lift-off of the swing that ended here
                    nose = [c for c in cons if c[1] == f and p0 < c[0] <= s0 + 2 and len(c) > 5 and c[5]
                            and abs(c[3] - xe) < 0.03 and zu - 0.05 < c[4] < zu + 0.01]
                    out.append(dict(edge=k % 5 + 1, flight="AB"[fl], foot="LR"[f], heel_gap_cm=round((hx - xe) * 100, 1),
                                    support_cm=round((xe + T - hx) * 100, 1), toe_over_cm=round((TIPX(s0, f) - (xe + T)) * 100, 1),
                                    nosing_heel=bool(nose), skipped=bool(S[i - 1][2] > zu + 0.05), t=float(t[s0])))
                    break
    return out


def descent_summary(rows):
    if not rows:
        return dict(landings=0)
    g = np.array([r["heel_gap_cm"] for r in rows]); sp = np.array([r["support_cm"] for r in rows])
    return dict(landings=len(rows), heel_gap_med_cm=round(float(np.median(g)), 1), support_med_cm=round(float(np.median(sp)), 1),
                support_short_share=round(float((sp < 10.0).mean()), 3), heel_near_riser_share=round(float(((g >= -1) & (g <= 6)).mean()), 3),
                nosing_heel=int(sum(r["nosing_heel"] for r in rows)), skipped=int(sum(r["skipped"] for r in rows)))


def grade(row):
    L, T = row["lead"], row["trail"]
    if row["crossed"] < 2:
        return "BAD"
    ov = [v.get("overhang_cm") for v in (L, T)]
    if L.get("hit_before_lift") or T.get("hit_before_lift") or any(o is not None and o >= OVER_BAD for o in ov):
        return "BAD"
    cl = [v.get("clear_cm") for v in (L, T)]
    good = (not L.get("riser_hit") and not T.get("riser_hit") and not L.get("nose_scrape") and not T.get("nose_scrape")
            and all(c is not None and c > CLEAR_GOOD for c in cl) and all(o is None or o <= OVER_GOOD for o in ov))
    return "GOOD" if good else "MIXED"


def chart(path, title, rows, tip, heel, cons):
    fig, axs = plt.subplots(2, 5, figsize=(30, 11)); axs = axs.ravel()
    for ax, row in zip(axs, rows):
        xr, zr = row["x"], row["top_cm"] / 100
        xa, h, T = STAIRS2["AB".index(row["flight"])]
        xs = np.linspace(xr - 0.6, xr + 0.5, 1101)                       # stair profile of the ascending flight around this riser
        ax.plot(xs - xr, h * np.clip(np.floor((xs - xa) / T + 1e-9) + 1, 0, 5), color=INK, lw=2)
        L, Tr = row["lead"], row["trail"]
        ns = [v["n0"] for v in (L, Tr) if "n0" in v]; ne = [v["n1"] for v in (L, Tr) if "n1" in v]
        if ns:
            n0, n1 = min(ns), max(ne) + 100
            for v, col, ls in ((L, "C0", "-"), (Tr, "C1", "--")):
                f = "LR".index(v["side"])
                ax.plot(tip[n0:n1, f, 0] - xr, tip[n0:n1, f, 1], ls, color=col, lw=2, label="%s toe (%s)" % ("lead" if v is L else "trail", v["side"]))
                ax.plot(heel[n0:n1, f, 0] - xr, heel[n0:n1, f, 1], ":", color=col, lw=1.5)
                cf = [c for c in cons if c[1] == f and n0 <= c[0] < n1 and abs(c[3] - xr) < 0.35]
                fx = [c for c in cf if c[2] == "face" and abs(c[3] - xr) < 0.03]
                if fx:
                    ax.plot([c[3] - xr for c in fx], [c[4] for c in fx], "x", color="red", ms=7, mew=1.5)
        fmt = lambda v, k: "-" if v.get(k) is None else ("%.1f" % v[k])
        ax.set_title("%s riser %d (%s, top %.0f cm): %s\nstance gap L %s / T %s cm | lift-off L %s / T %s\nclear L %s / T %s | "
                     "riser hit L %s T %s | overhang L %s / T %s" % (
                         row["flight"], row["riser"], "%.0f cm" % row["riser_cm"], row["top_cm"], row["grade"],
                         fmt(L, "stance_gap_cm"), fmt(Tr, "stance_gap_cm"), fmt(L, "liftoff_gap_cm"), fmt(Tr, "liftoff_gap_cm"),
                         fmt(L, "clear_cm"), fmt(Tr, "clear_cm"), "Y" if L.get("riser_hit") else "n", "Y" if Tr.get("riser_hit") else "n",
                         fmt(L, "overhang_cm"), fmt(Tr, "overhang_cm")), fontsize=9,
                     color={"GOOD": "#2a9d48", "MIXED": "#e0a800", "BAD": "#c0392b"}[row["grade"]])
        ax.set_aspect("equal"); ax.set_xlim(-0.6, 0.5); ax.set_ylim(zr - 0.2, zr + 0.25); ax.grid(alpha=0.2)
        ax.set_xlabel("x from riser face (m)")
    axs[0].legend(fontsize=7)
    fig.suptitle(title + "  (true scale; red x = riser-face contact; solid = toe front, dotted = heel back)")
    fig.tight_layout(rect=[0, 0, 1, 0.95]); fig.savefig(path, dpi=70); plt.close(fig)


def main():
    xml, rd = sys.argv[1], sys.argv[2]
    title = sys.argv[3] if len(sys.argv) > 3 else rd
    m = mujoco.MjModel.from_xml_path(xml)
    t, q = load(rd)
    tip, heel, low, on, sup, cons, pel = replay(m, q)
    on = debounce(on)
    rows = riser_rows(t, tip, heel, low, on, sup, cons, pel)
    n = {g: sum(r["grade"] == g for r in rows) for g in ("GOOD", "MIXED", "BAD")}
    crs = pel[:, 0] < END_X + 1.0                                     # on the course (the floor ends at x 21 m; the walk may run off it)
    fell = bool((((pel[:, 2] - low.min(-1)) < 0.40) & crs).any())     # pelvis within 40 cm of the lower foot: down
    drows = descent_rows(t, tip, heel, on, sup, cons)
    out = dict(risers=rows, totals=dict(good=n["GOOD"], mixed=n["MIXED"], bad=n["BAD"], risers=len(rows)),
               descent=drows, descent_summary=descent_summary(drows),
               max_x=round(float(pel[:, 0].max()), 2), completed=bool(pel[:, 0].max() > END_X + 0.3), fell=fell)
    json.dump(out, open(os.path.join(rd, "stairs_metrics.json"), "w"), indent=1)
    chart(os.path.join(rd, "stairs.png"), title + " | %d good / %d mixed / %d bad of 10, completed %s, fell %s" % (
        n["GOOD"], n["MIXED"], n["BAD"], out["completed"], fell), rows, tip, heel, cons)
    for r in rows:
        print(r["flight"], r["riser"], r["grade"], {k: r["lead"].get(k) for k in ("stance_gap_cm", "liftoff_gap_cm", "clear_cm", "overhang_cm", "riser_hit")},
              {k: r["trail"].get(k) for k in ("stance_gap_cm", "liftoff_gap_cm", "clear_cm", "overhang_cm", "riser_hit")})
    print("descent", out["descent_summary"])
    print("totals", out["totals"], "max_x", out["max_x"], "completed", out["completed"], "fell", fell)


if __name__ == "__main__":
    main()
