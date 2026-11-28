"""ACP reference sets from the Pico captures of 2026-11-28 (terrain-park data/2026-11-28), with props that match the motions
(user, 2026-11-28: "for in-place high turns - add 4x4s, and for stepping stone walks, add stepping stones.. for in-place turns on
flat ground, we dont need to add anything, but wouldn't hurt to include some random 4x4 away from x2's positions - not too many";
"make sure to have the objects as solids"). Props are ACP prop slots (real boxes in the physics, never height-field cells).

    python build_pico1128_sets.py OUT_DIR

In : ~/acp_stonefit/pico1128/sf_*.pkl / _props.json (gen_stonefit.py on the crossings and the turnaround-to-turnaround legs),
     ~/pico_stone_takes/20261128_segments/final_turn_in_place_deslid.pkl (56 turns, foot slide removed)
Out: pico1128_stones / pico1128_turns_high / pico1128_turns_flat (.pkl + _props.json), each with left/right mirrored copies (_mir)
Prop sizes are quantised (stones and decks one pit height, a few top sizes; one 4x4 length) so the simulator needs few box slots.
"""
import json, math, os, sys
import numpy as np, joblib, mujoco

OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
HOME = os.path.expanduser("~")
RD = os.environ.get("PA_ROBOT_DIR", HOME + "/Projects/gwbc-x2/gear_sonic/data/assets/robot_description")
spec = mujoco.MjSpec.from_file(RD + "/mjcf/x2_ultra.xml"); spec.meshdir = RD + "/urdf/x2_ultra/meshes"; m = spec.compile(); d = mujoco.MjData(m)
MIR = json.load(open(HOME + "/Projects/terrain-park/tools/mirror/x2_mirror_map.json")); PERM, SIGN = np.array(MIR["perm"]), np.array(MIR["sign"], float)
SOLE = [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name.endswith("ankle_roll_link") and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE and m.geom_contype[g]]
SIDE = np.array([0 if m.body(m.geom_bodyid[g]).name.startswith("left") else 1 for g in SOLE])
rng = np.random.default_rng(20261128)
# inputs and set names (the close-feet retarget of the same takes builds its own sets: TAG=pico1128c)
TAG = os.environ.get("TAG", "pico1128"); SF = os.environ.get("SF_DIR", HOME + "/acp_stonefit/pico1128")
TURNS = os.environ.get("TURNS_PKL", HOME + "/pico_stone_takes/20261128_segments/final_turn_in_place_deslid.pkl")
H_FIX = float(os.environ.get("H_FIX", "0.6"))       # pit depth of every Pico stone clip (0.2: the shallow version, a misstep is not fatal)
STONE_HALF = [(0.15, 0.11), (0.18, 0.14), (0.22, 0.18)]; DECK_HALF = [0.3, 0.4, 0.5]
BEAM = (0.5, 0.0445, 0.0445)                        # a 1 m 4x4 lying on the floor


def soles(c):
    P, Q, D = c["root_trans_offset"], c["root_rot"], c["dof"]; S = np.zeros((len(P), len(SOLE), 3))
    for t in range(len(P)):
        d.qpos[:3] = P[t]; d.qpos[3:7] = [Q[t, 3], *Q[t, :3]]; d.qpos[7:] = D[t]; mujoco.mj_kinematics(m, d); S[t] = d.geom_xpos[SOLE]
    return S, float(m.geom_size[SOLE[0]][0])


def box_dist(pts, b):
    c, h, yaw = np.array(b["center"]), np.array(b["half"]), b["yaw"]; q = pts - c
    cy, sy = math.cos(yaw), math.sin(yaw); u = cy * q[..., 0] + sy * q[..., 1]; v = -sy * q[..., 0] + cy * q[..., 1]
    k = np.abs(np.stack([u, v, q[..., 2]], -1)) - h
    return np.linalg.norm(np.maximum(k, 0), axis=-1) + np.minimum(k.max(-1), 0)


def up_to(x, opts):
    return next((o for o in opts if o >= x - 1e-6), opts[-1])


def mirror(clips, props):
    oc, op = {}, {}
    for n, c in clips.items():
        P = np.array(c["root_trans_offset"]); P[:, 1] *= -1
        Q = np.array(c["root_rot"]); Q[:, 0] *= -1; Q[:, 2] *= -1
        D = np.asarray(c["dof"])[:, PERM] * SIGN
        oc[n + "_mir"] = dict(c, root_trans_offset=P.astype(np.float32), root_rot=Q.astype(np.float32), dof=D.astype(np.float32))
        op[n + "_mir"] = [dict(b, center=[b["center"][0], -b["center"][1], b["center"][2]], yaw=-b["yaw"]) for b in props.get(n, [])]
    return oc, op


def save(name, clips, props):
    mc, mp = mirror(clips, props); clips = {**clips, **mc}; props = {**props, **mp}
    joblib.dump(clips, f"{OUT}/{name}.pkl"); json.dump(props, open(f"{OUT}/{name}_props.json", "w"))
    sizes = sorted({tuple(round(x, 3) for x in b["half"]) for v in props.values() for b in v})
    print("%-22s %3d clips (with mirrors), %3d boxes, box sizes %s" % (name, len(clips), sum(len(v) for v in props.values()), sizes))


# ---- stepping stones: gen_stonefit output, quantised to one pit depth and a few top sizes
sc, sp = {}, {}
for tag in ("sf_final_stepping_cross_deslid", "sf_stone_legs"):
    C = joblib.load(f"{SF}/{tag}.pkl"); Pp = json.load(open(f"{SF}/{tag}_props.json"))
    for n, c in C.items():
        bx = Pp[n]; H = max(b["center"][2] + b["half"][2] for b in bx); dz = H_FIX - H
        P = np.array(c["root_trans_offset"]); P[:, 2] += dz
        nb = []
        for b in bx:
            if b["kind"] == "deck":
                hx = hy = up_to(max(b["half"][0], b["half"][1]), DECK_HALF)
            else:
                hx, hy = next((s for s in STONE_HALF if s[0] >= b["half"][0] - 1e-6 and s[1] >= b["half"][1] - 1e-6), STONE_HALF[-1])
            nb.append(dict(kind=b["kind"], center=[b["center"][0], b["center"][1], H_FIX / 2], half=[hx, hy, H_FIX / 2], yaw=b["yaw"]))
        key = TAG + "_stones_" + n
        sc[key] = dict(c, root_trans_offset=P.astype(np.float32)); sp[key] = nb
save(TAG + "_stones", sc, sp)
if os.environ.get("STONES_ONLY") == "1":
    sys.exit(0)
# wide-stone variant of each clip (user, 2026-11-28: "one with wider blocks and narrow gaps at level 0 or 1, and another one with
# barely enough to fit the feet and far away from each other"): every stone grown to the largest top size that keeps 4 cm from the
# other stones and that no swing foot passes below the top of or clips; the fitted stones (just larger than the sole) stay the hard one
wc, wp = {}, {}
for n, c in sc.items():
    S, r = soles(c); grown = []
    for i, b in enumerate(sp[n]):
        if b["kind"] != "stone":
            grown.append(b); continue
        best = b
        for hx, hy in STONE_HALF[::-1]:
            g = dict(b, half=[max(hx, b["half"][0]), max(hy, b["half"][1]), b["half"][2]])
            if any(box_dist(np.array([o["center"]]), g)[0] - max(o["half"][:2]) < 0.04 for j, o in enumerate(sp[n]) if j != i):
                continue
            dist = box_dist(S, g) - r
            below = S[..., 2] - r < H_FIX - 0.02                     # a sole point more than 2 cm under the top, inside or touching the grown stone
            if not ((dist < 0.0) & below).any():
                best = g; break
        grown.append(best)
    wc[n.replace("stones_", "stones_wide_")] = c; wp[n.replace("stones_", "stones_wide_")] = grown
save(TAG + "_stones_wide", wc, wp)

# ---- in-place turns: high-step turns get 4x4s their swing feet pass over (never touched); flat turns 0-2 4x4s far from the feet
T = joblib.load(TURNS)
sets = {TAG + "_turns_4x4": ({}, {}), TAG + "_turns_2x2": ({}, {}), TAG + "_turns_flat": ({}, {})}
BEAM2 = (0.5, 0.019, 0.019)                         # a 1 m 2x2 (user: "if 4x4s can't be placed, at least ... 2x2s")


def place(pts, lifted, r, centre, half, n_max, near):
    beams = []
    for _ in range(600):
        if len(beams) >= n_max:
            break
        rad = rng.uniform(0.15, 0.6) if near else rng.uniform(0.7, 1.2)
        a = rng.uniform(-math.pi, math.pi); yaw = float(rng.uniform(-math.pi, math.pi))
        b = dict(kind="beam" if half[2] > 0.03 else "board", center=[float(centre[0] + rad * math.cos(a)), float(centre[1] + rad * math.sin(a)), half[2]], half=list(half), yaw=yaw)
        if any(math.dist(b["center"][:2], o["center"][:2]) < 0.3 for o in beams):
            continue
        dist = box_dist(pts, b) - r
        if near:
            over = (box_dist(pts * [1, 1, 0], dict(b, center=[*b["center"][:2], 0.0], half=[half[0], half[1], 1.0])) < 0) & lifted
            if dist.min() > 0.02 and over.any():
                beams.append(b)
        elif dist.min() > 0.3:
            beams.append(b)
    return beams


for n, c in T.items():
    S, r = soles(c); z0 = S[..., 2].min(); lifted = (S[..., 2] - z0) > 0.03
    centre = np.asarray(c["root_trans_offset"])[:, :2].mean(0); pts = S - [0, 0, z0]
    zfix = np.array(c["root_trans_offset"]); zfix[:, 2] -= z0 - r                                  # soles on the floor (z = 0)
    cc = dict(c, root_trans_offset=zfix.astype(np.float32))
    b4 = place(pts, lifted, r, centre, BEAM, 3, True) if c.get("step_height_m", 0) >= 0.18 else []
    if b4:
        sets[TAG + "_turns_4x4"][0][TAG + "_turn_4x4_" + n] = cc; sets[TAG + "_turns_4x4"][1][TAG + "_turn_4x4_" + n] = b4; continue
    b2 = place(pts, lifted, r, centre, BEAM2, 3, True)
    if b2:
        sets[TAG + "_turns_2x2"][0][TAG + "_turn_2x2_" + n] = cc; sets[TAG + "_turns_2x2"][1][TAG + "_turn_2x2_" + n] = b2; continue
    sets[TAG + "_turns_flat"][0][TAG + "_turn_flat_" + n] = cc
    sets[TAG + "_turns_flat"][1][TAG + "_turn_flat_" + n] = place(pts, lifted, r, centre, BEAM, int(rng.integers(0, 3)), False)
for k, (cs, ps) in sets.items():
    save(k, cs, ps)
