"""Stepping-stone reference motions for ACP (user, 2026-11-27: "Add reference motions for the new skills ... use some clean
successful motions ... and create custom fitted terrains that can then go as new motions to further train planner - but we
cannot include bad motions there - got to make sure to fix weird arm poses, avoid stumbled steps"; "why not work on that on the
local pc as gpu is idle anyway").

Idea (as the fitted-stair sets gs2lo / gs2dn): keep a clean walking motion exactly as captured and build the terrain around it.
Every stance of every foot gets a stone right under the sole; everything else is a pit. The motion is then a correct crossing
of those stones: each foot only ever touches a stone top, and the gaps between stones are whatever the walk's own steps leave.
  source   x2_loco_flat_train_hold.pkl (the stage-1/2 flat reference set), only plain walking styles: walk_ff, walk_arc,
           turn_walk, street_avoid (no injured / bump / jump / crouch / dance / hands / leaning clips)
  pit      the whole motion is lifted by H (0.6-1.0 m, per clip); the floor stays at z = 0
  stones   one size for all (STONE_L x STONE_W, standing on the floor, top at H), centred on the sole under the stance foot and
           turned with it; a stance that lands on an existing stone reuses it; at most MAX_STONES per clip (longer walks are
           cut into pieces); a start deck under the first stance of both feet, an end deck under the last
  accepted only if, on every frame (50 Hz, the sole's 12 contact spheres and the foot shell box of the model):
    - a stance foot has at least 85 % of its sole spheres over its stone's top (no heel or toe hanging over a gap)
    - no swing-foot sphere is within 1 cm of a stone's side or below a stone's top while over that stone (no scuff, no stub)
    - shins / knees never come within 3 cm of a stone (boxes against the link's collision capsules)
    - arms: shoulder roll, shoulder yaw and elbow within the range the clean walking clips use:
      no odd arm poses (the real-robot finding of 2026-11-27); range = 1st-99th percentile of the walking clips + 0.2 rad
  rejected clips are listed with the reason in the report; nothing is changed in an accepted motion except the lift
    python gen_stonefit.py SRC.pkl OUT_PREFIX [SEED]     (CPU, a few minutes)
Writes OUT_PREFIX.pkl (clips stonefit_*), OUT_PREFIX_props.json (boxes: kind stone / deck, centre, half, yaw), OUT_PREFIX_report.json.
"""
import json, math, os, re, sys
import numpy as np
import joblib
import mujoco

SRC, OUT = sys.argv[1], sys.argv[2]
SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 11
RD = os.environ.get("PA_ROBOT_DIR", os.path.expanduser("~/Projects/gwbc-x2/gear_sonic/data/assets/robot_description"))
STYLES = ("walk_ff", "walk_arc", "turn_walk", "street_avoid")
STONE_L, STONE_W = 0.30, 0.22           # stone top (m): the sole's sphere footprint is 0.205 x 0.12, so 4.75 cm / 5 cm to spare
DECK = 0.55                              # deck top side (m): just the first / last stance pair, so stances beyond it get stones
MAX_STONES = 22
# short crossings (Pico takes cut at turnarounds, 2026-11-28): the minimums can be lowered
MIN_DS_FRAMES = int(50 * float(os.environ.get("STONEFIT_MIN_S", "2.0")))
DECK_TOL = float(os.environ.get("STONEFIT_DECK_TOL", "0.005"))
MIN_STANCES = int(os.environ.get("STONEFIT_MIN_STANCES", "3")); MIN_STONES = int(os.environ.get("STONEFIT_MIN_STONES", "4"))
TERR = os.environ.get("STONEFIT_TERRAIN", "0") == "1"      # source walks on terrain (stairs): each stone at its stance's own height
H_RANGE = (0.6, 1.0)
rng = np.random.default_rng(SEED)

spec = mujoco.MjSpec.from_file(os.path.join(RD, "mjcf", "x2_ultra.xml")); spec.meshdir = os.path.join(RD, "urdf", "x2_ultra", "meshes")
m = spec.compile(); d = mujoco.MjData(m)
JN = [m.joint(j).name for j in range(1, m.njnt)]
QADR = np.array([m.jnt_qposadr[j] for j in range(1, m.njnt)])
feet = {s: m.body(f"{s}_ankle_roll_link").id for s in ("left", "right")}
soles = {s: [g for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE] for s, b in feet.items()}
legs = [g for g in range(m.ngeom) if m.geom_contype[g] and any(k in m.body(m.geom_bodyid[g]).name for k in ("knee", "ankle_pitch"))]
ARM = [JN.index(f"{s}_{j}_joint") for s in ("left", "right") for j in ("shoulder_roll", "shoulder_yaw", "elbow")]


def frames(clip):
    """World positions per frame: the 12 sole spheres of each foot (T, 12, 3), the foot yaw (T,), leg geoms (T, n, 3) + radii."""
    r, q, dof = np.asarray(clip["root_trans_offset"]), np.asarray(clip["root_rot"]), np.asarray(clip["dof"])
    T = len(r); S = {s: np.zeros((T, len(soles[s]), 3)) for s in feet}; Y = {s: np.zeros(T) for s in feet}; Lg = np.zeros((T, len(legs), 3))
    for t in range(T):
        d.qpos[:3] = r[t]; d.qpos[3:7] = [q[t, 3], q[t, 0], q[t, 1], q[t, 2]]; d.qpos[QADR] = dof[t]
        mujoco.mj_kinematics(m, d)
        for s in feet:
            S[s][t] = d.geom_xpos[soles[s]]; R = d.xmat[feet[s]].reshape(3, 3); Y[s][t] = math.atan2(R[1, 0], R[0, 0])
        Lg[t] = d.geom_xpos[legs]
    return S, Y, Lg


def stances(Sf):
    """Frames where the foot stands: lowest sole sphere within 2 cm of the clip's floor and the foot's lowest sphere (the part on
    the ground) moving under 0.15 m/s: a foot rolling heel to toe still stands (its centre moves faster than that)."""
    low = Sf[:, :, 2].min(1); floor = np.percentile(low, 3)
    vs = np.r_[np.zeros((1, Sf.shape[1])), np.linalg.norm(np.diff(Sf, axis=0), axis=2) * 50]       # each sphere's speed
    if TERR:                                   # no single floor: the foot's own lowest spheres, still, and not moving up or down
        near = Sf[:, :, 2] < low[:, None] + 0.02
        vz = np.r_[0.0, np.abs(np.diff(low)) * 50]
        st = (np.where(near, vs, 9.0).min(1) < 0.25) & (vz < 0.15)
    else:
        near = Sf[:, :, 2] < floor + 0.02                                                          # spheres on the ground
        v = np.where(near, vs, 9.0).min(1)                                # the slowest sphere on the ground: the foot's pivot
        st = (low < floor + 0.025) & (v < 0.25)
    out, t = [], 0
    while t < len(st):                                            # runs of at least 4 frames (0.08 s)
        if st[t]:
            u = t
            while u < len(st) and st[u]: u += 1
            if u - t >= 4: out.append((t, u))
            t = u
        else:
            t += 1
    return out, floor


def inside(P, box, pad=0.0):
    c, (hx, hy), yaw = box["center"], box["half"][:2], box["yaw"]
    dx, dy = P[..., 0] - c[0], P[..., 1] - c[1]
    u = math.cos(yaw) * dx + math.sin(yaw) * dy; w = -math.sin(yaw) * dx + math.cos(yaw) * dy
    return (np.abs(u) <= hx + pad) & (np.abs(w) <= hy + pad)


def fit(name, clip, arm_lo, arm_hi):
    dof = np.asarray(clip["dof"]); A = dof[:, ARM]
    if (A < arm_lo).any() or (A > arm_hi).any():
        k = int(np.argmax(((A < arm_lo) | (A > arm_hi)).any(0))); return None, "arm pose outside the clean range (%s)" % JN[ARM[k]]
    S, Y, Lg = frames(clip)
    # ground the lower foot in every frame (2026-11-27: the source clips' standing start / end poses hover 2-3 cm above the height
    # the feet press to while walking, so on a deck the robot floated, then dropped at its first step): shift the whole body down by
    # the lower foot's height above the walking floor, smoothed over +-3 frames; nothing else in the motion changes
    lowmin = np.minimum(S["left"][:, :, 2].min(1), S["right"][:, :, 2].min(1))
    g = np.clip(lowmin - np.percentile(lowmin, 3), 0, 0.05) * (0.0 if TERR else 1.0)   # simulator walks stand on their terrain
    k_ = np.exp(-0.5 * (np.arange(-6, 7) / 3.0) ** 2); k_ /= k_.sum()
    g = np.convolve(np.pad(g, 6, mode="edge"), k_, mode="valid")
    clip = dict(clip); r0 = np.asarray(clip["root_trans_offset"]).copy(); r0[:, 2] -= g; clip["root_trans_offset"] = r0
    S, Y, Lg = frames(clip)
    # trim to the first and last frame with both feet bearing weight (low and still): clips cut from longer walks start and end
    # mid-stride, with a foot in the air over what becomes the pit (2026-11-27)
    lo_ = np.percentile(np.minimum(S["left"][:, :, 2].min(1), S["right"][:, :, 2].min(1)), 3)
    def bear(Sf):
        v_ = np.r_[np.zeros((1, Sf.shape[1])), np.linalg.norm(np.diff(Sf, axis=0), axis=2) * 50]
        return ((Sf[:, :, 2] < lo_ + 0.02) & (v_ < 0.25)).any(1)
    if TERR:
        def bear(Sf):
            m_ = np.zeros(len(Sf), bool)
            for a_, b_ in stances(Sf)[0]: m_[a_:b_] = True
            return m_
    both = bear(S["left"]) & bear(S["right"])
    if both.sum() < 2:
        return None, "never stands on both feet"
    t0_, t1_ = int(np.argmax(both)), int(len(both) - np.argmax(both[::-1]))
    if t1_ - t0_ < MIN_DS_FRAMES:
        return None, "under %.1f s between the first and last double support" % (MIN_DS_FRAMES / 50)
    if t0_ > 0 or t1_ < len(both):
        clip = dict(clip)
        for k_ in ("root_trans_offset", "root_rot", "dof"):
            clip[k_] = np.asarray(clip[k_])[t0_:t1_]
        dof = np.asarray(clip["dof"])
        S, Y, Lg = frames(clip)
    st = {s: stances(S[s]) for s in feet}
    floor = min(st[s][1] for s in feet)
    if min(len(st[s][0]) for s in feet) < MIN_STANCES:
        return None, "fewer than %d stances per foot" % MIN_STANCES
    H = float(rng.uniform(*H_RANGE)); lift = H - floor              # sole spheres end up on the stone tops at H
    boxes, steps = [], []
    first = min(st[s][0][0][0] for s in feet); last = max(st[s][0][-1][1] for s in feet)
    for s in feet:
        for a, b in st[s][0]:
            c = S[s][a:b].mean((0, 1))[:2]; yaw = float(np.median(Y[s][a:b]))
            steps.append((a, s, c, yaw, b))
    ztop = {(a, s): float(np.median(S[s][a:b, :, 2].min(1))) for s in feet for a, b in st[s][0]}   # stance height (source frame)
    steps.sort(key=lambda e: e[0])
    # decks: under every foot that is on the ground at the clip's first frame, until that foot first lifts (and the same backwards
    # from the last frame). 2026-11-27: a deck under the first detected stance only left the start pose beside the deck, over the pit;
    # clips cut from longer walks start mid-stride, so the deck takes the grounded foot only
    def sp(Sf): return np.r_[np.zeros((1, Sf.shape[1])), np.linalg.norm(np.diff(Sf, axis=0), axis=2) * 50]
    if TERR:
        gr = {s: (S[s][:, :, 2] < S[s][:, :, 2].min(1, keepdims=True) + 0.02) & (sp(S[s]) < 0.25) & bear(S[s])[:, None] for s in feet}
    else:
        gr = {s: (S[s][:, :, 2] < floor + 0.02) & (sp(S[s]) < 0.25) for s in feet}     # sole spheres bearing weight: low and still

    def end_pts(rev):
        out = []
        for s in feet:
            Z = S[s][::-1] if rev else S[s]; G_ = gr[s][::-1] if rev else gr[s]
            out.append(Z[0, :, :2])                               # both feet at the first (last) frame stand on the deck
            if not G_[0].any():
                continue
            up = ~G_.any(1)                                       # the foot leaves the ground (no sphere low and still)
            k = int(np.argmax(up)) if up.any() else len(up)
            out.append(Z[:k][G_[:k]][:, :2])
        return np.concatenate(out) if out else None
    P0, PN = end_pts(False), end_pts(True)
    if P0 is None or PN is None:
        return None, "no foot on the ground at the clip start or end"
    y0 = float(np.median(Y["left"][:10])); yN = float(np.median(Y["left"][-10:]))
    def corners(bx):
        c_, (hx, hy), yw = bx["center"], bx["half"][:2], bx["yaw"]
        return np.array([[c_[0] + math.cos(yw) * u - math.sin(yw) * w, c_[1] + math.sin(yw) * u + math.cos(yw) * w]
                         for u in np.linspace(-hx, hx, 7) for w in np.linspace(-hy, hy, 5)])

    def box_over(P, yaw, kind, minL, minW, top=None):
        """The smallest box in the frame `yaw` that holds the points P with 3 cm to spare (at least minL x minW)."""
        u = math.cos(yaw) * P[:, 0] + math.sin(yaw) * P[:, 1]; w = -math.sin(yaw) * P[:, 0] + math.cos(yaw) * P[:, 1]
        hu = max((u.max() - u.min()) / 2 + 0.03, minL / 2); hw = max((w.max() - w.min()) / 2 + 0.03, minW / 2)
        cu, cw = (u.max() + u.min()) / 2, (w.max() + w.min()) / 2
        top = H if top is None else top
        return dict(kind=kind, center=[math.cos(yaw) * cu - math.sin(yaw) * cw, math.sin(yaw) * cu + math.cos(yaw) * cw, top / 2],
                    half=[hu, hw, top / 2], yaw=yaw)
    def tz(z): return z + lift                                  # a source height -> the top in the lifted world
    def top_of(bx): return bx["center"][2] + bx["half"][2]
    z0 = float(np.median([S[s][0, :, 2].min() for s in feet])); zN = float(np.median([S[s][-1, :, 2].min() for s in feet]))
    boxes += [box_over(P0, y0, "deck", DECK, DECK, tz(z0)), box_over(PN, yN, "deck", DECK, DECK, tz(zN))]
    # one stone per stance, sized to every sole sphere of the stance (a foot that rolls or pivots stays on it), 3 cm to spare
    for a, s, c, yaw, b in steps:
        P_ = S[s][a:b, :, :2].reshape(-1, 2)
        if inside(P_, boxes[0]).mean() >= 0.9 or inside(P_, boxes[1]).mean() >= 0.9:
            continue
        boxes.append(box_over(P_, yaw, "stone", STONE_L, STONE_W, tz(ztop[(a, s)])))
    # stones closer than 6 cm (or overlapping) merge into one stone: no sliver gap a foot edge could sit in
    merged = True
    while merged:
        merged = False
        for i in range(2, len(boxes)):
            for j in range(i + 1, len(boxes)):
                if inside(corners(boxes[j]), boxes[i], 0.06).any() or inside(corners(boxes[i]), boxes[j], 0.06).any():
                    bi = boxes[i]
                    if abs(top_of(bi) - top_of(boxes[j])) > 0.03:
                        return None, "two stances at different heights (%.0f cm apart) closer than 6 cm" % (100 * abs(top_of(bi) - top_of(boxes[j])))
                    nb = box_over(np.r_[corners(bi), corners(boxes[j])], bi["yaw"], bi["kind"], 0, 0, max(top_of(bi), top_of(boxes[j])))
                    nb["half"][0] -= 0.03; nb["half"][1] -= 0.03
                    boxes[i] = nb; del boxes[j]; merged = True; break
            if merged: break
    for k in range(2, len(boxes)):                             # a stone within 6 cm of a deck, not on it: widen it 6 cm to overlap
        for dk in boxes[:2]:
            if inside(corners(boxes[k]), dk, 0.06).any() and not inside(corners(boxes[k]), dk).any():
                if abs(top_of(boxes[k]) - top_of(dk)) > 0.03:
                    return None, "a stone and a deck at different heights closer than 6 cm"
                boxes[k]["half"][0] += 0.06; boxes[k]["half"][1] += 0.06
    for bx in boxes:
        lim = 0.7 if bx["kind"] == "stone" else 0.9
        if 2 * max(bx["half"][:2]) > lim:
            return None, "stances merge into a %s longer than %.1f m (a laid path, not stones)" % (bx["kind"], lim)
    ns = sum(1 for bx in boxes if bx["kind"] == "stone")
    if ns > MAX_STONES:
        return None, "%d stones (more than %d)" % (ns, MAX_STONES)
    if ns < MIN_STONES:
        return None, "only %d stones" % ns
    stone_of = {}
    for a, s, c, yaw, b in steps:
        k = [inside(S[s][a:b, :, :2], bx).mean() for bx in boxes]; stone_of[(a, s)] = int(np.argmax(k))
        if abs(top_of(boxes[stone_of[(a, s)]]) - tz(ztop[(a, s)])) > 0.03:     # standing at the height of the box under it
            return None, "%s stance at %.2f s is %.0f cm off the top of the box under it" % (s, a / 50, 100 * (top_of(boxes[stone_of[(a, s)]]) - tz(ztop[(a, s)])))
    # checks per frame
    for a, s, c, yaw, b in steps:
        on = np.zeros(S[s][a:b, :, 0].shape, bool)
        for bx in boxes:
            on |= inside(S[s][a:b, :, :2], bx)
        frac = on.mean()
        if frac < 0.85:
            return None, "%s stance at %.2f s only %.0f %% on stones" % (s, a / 50, 100 * frac)
    T = len(dof)
    # first and last frame: both feet over a deck, also a foot in the air (2026-11-27: a clip cut mid-stride started with the back
    # foot in the air behind the deck, as if it had stepped off the pit)
    for s in feet:
        for t_, dk in ((0, boxes[0]), (-1, boxes[1])):
            if inside(S[s][t_, :, :2], dk).mean() < 0.9:
                return None, "%s foot not over the deck at the clip %s" % (s, "start" if t_ == 0 else "end")
    # every frame: a foot at the ground level must be over a stone or deck (no standing or shuffling over the pit)
    for s in feet:
        on = np.zeros(S[s].shape[:2], bool)
        for bx in boxes:
            on |= inside(S[s][:, :, :2], bx)
        bad = (gr[s] & ~on).sum(1) >= 2
        if bad.any():
            t = int(np.argmax(bad)); return None, "%s foot on the ground over the pit at %.2f s" % (s, t / 50)
    for s in feet:
        stance = np.zeros(T, bool)
        for a, b in st[s][0]: stance[a:b] = True
        P = S[s].copy(); P[:, :, 2] += lift
        for bx in boxes:
            over = inside(P[:, :, :2], bx); near = inside(P[:, :, :2], bx, 0.01) & ~over
            low = P[:, :, 2] < top_of(bx) - (DECK_TOL if bx["kind"] == "deck" else 0.005)   # a foot pivoting on a deck while turning is low but not a scuff
            bad = (~stance[:, None]) & ((over & low) | (near & low))
            if bad.any():
                t = int(np.argmax(bad.any(1))); return None, "%s foot scuffs a %s at %.2f s (%.1f cm below its top)" % (s, bx["kind"], t / 50, 100 * (top_of(bx) - P[t, :, 2].min()))
    L = Lg.copy(); L[:, :, 2] += lift
    for bx in boxes:
        if (inside(L[:, :, :2], bx, 0.03) & (L[:, :, 2] < top_of(bx) + 0.03)).any():
            return None, "a shin / knee within 3 cm of a %s" % bx["kind"]
    # no missed stance: a foot's consecutive stances at most 1.2 m apart (a longer "step" means a stance was not found, and the
    # foot would come down over the pit in the motion)
    for s_ in feet:
        cs = [e[2] for e in steps if e[1] == s_]
        if any(math.dist(p_, q_) > 1.2 for p_, q_ in zip(cs[:-1], cs[1:])):
            return None, "a missed stance (%s foot steps more than 1.2 m)" % s_
    out = dict(clip); r = np.asarray(clip["root_trans_offset"]).copy(); r[:, 2] += lift; out["root_trans_offset"] = r.astype(np.float32)
    gaps = []
    seq = [stone_of[(a, s)] for a, s, *_ in steps if stone_of[(a, s)] >= 2]
    for i, j in zip(seq[:-1], seq[1:]):
        if i != j:
            gaps.append(math.dist(boxes[i]["center"][:2], boxes[j]["center"][:2]))
    return (out, boxes, dict(H=round(H, 3), stones=ns, steps=len(steps), centre_to_centre_m=[round(min(gaps), 3), round(max(gaps), 3)] if gaps else [])), "ok"


src = joblib.load(SRC)
names = list(src) if (TERR or os.environ.get("STONEFIT_ALL") == "1") else [k for k in src if any(re.search(r"(^|_)" + s + r"(_|$)", k) for s in STYLES) and not re.search(r"injured|bump|jump|crouch|dance|hands|lean", k)]
clean = np.concatenate([np.asarray(src[k]["dof"])[:, ARM] for k in names])
arm_lo, arm_hi = np.percentile(clean, 1, axis=0) - 0.2, np.percentile(clean, 99, axis=0) + 0.2   # the walking clips' own range
clips, props, rep = {}, {}, dict(source=SRC, styles=STYLES, candidates=len(names), accepted=[], rejected={},
                                     arm_range={JN[ARM[i]]: [round(float(arm_lo[i]), 3), round(float(arm_hi[i]), 3)] for i in range(len(ARM))})
for k in names:
    res, why = fit(k, src[k], arm_lo, arm_hi)
    if res is None:
        rep["rejected"][k] = why; continue
    out, boxes, info = res; nm = "stonefit_" + k
    clips[nm], props[nm] = out, boxes; rep["accepted"].append(dict(name=nm, **info))
    print("ok   %-70s H %.2f, %2d stones, step %s" % (k[:70], info["H"], info["stones"], info["centre_to_centre_m"]), flush=True)
joblib.dump(clips, OUT + ".pkl"); json.dump(props, open(OUT + "_props.json", "w")); json.dump(rep, open(OUT + "_report.json", "w"), indent=1)
why = {}
for v in rep["rejected"].values(): k = re.sub(r"[0-9.]+", "#", v); why[k] = why.get(k, 0) + 1
print("accepted %d of %d; rejected by reason: %s" % (len(clips), len(names), sorted(why.items(), key=lambda e: -e[1])))
