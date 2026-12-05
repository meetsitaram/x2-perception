"""Section F: reference clips of data v5z - touchdowns on obstacle tops vs clean crossings, swing clearance over obstacles.
usage: python3 ref_ontop.py <cfg ft_s3_df.json> <out.json> [workers]
Geometry: eval/strict_clean.py Geo (exact boxes, full rotation; floor raster z = 0) and its sole model (15 x 5 points, true sole).
Contacts are kinematic (reference clips have no load): a stance is >= 3 frames with the lowest sole point within 2 cm of the solid
surface under it (SUP_TOL) and ankle speed < 0.25 m/s; graded 0.1 s after its start (SETTLE). on_top = >= 10 % of the sole points
supported on one raised box top (top > 3 cm, < 1.0 m) that is not a stair tread (ON_TOP_MIN, as strict_clean). Stair sets / families:
every raised box is a tread (not on_top). A cleared crossing = a swing whose sole passes over a raised non-stair box's footprint
without landing on it (and not starting on it). Peak clearance = max over the swing frames with the sole over that footprint of
(lowest sole point over the footprint - box top). Box class: 4x4 = horizontal width <= 0.12 m and top <= 0.12 m; else block/stone.
"""
import json, os, sys, pathlib, re
from multiprocessing import Pool
import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "eval"))
import strict_clean as SC

STAIR_RE = re.compile(r"stairs|gst_|gs2lo|gs2dn")
CT = 0.03                       # contact / support tolerance for kinematic references (strict_clean SUP_TOL 0.02 + 1 cm: fitted feet float 1-2 cm)


class Course:
    def __init__(self, boxes):
        self.grid = np.zeros((3, 3))
        self.boxes = boxes
        self.route = {}

    def cell(self, x, y):
        x = np.asarray(x)
        return np.ones_like(x, dtype=int), np.ones_like(x, dtype=int)


def _box(b):
    q = b.get("quat")
    if q is None:
        y = float(b.get("yaw", 0.0))
        q = [np.cos(y / 2), 0.0, 0.0, np.sin(y / 2)]
    return dict(center=b["center"], half=b["half"], quat=q, label="")


def analyse(job):
    name, c, boxes, stair = job
    M = SC._model()
    geo = SC.Geo(Course([_box(b) for b in boxes]))
    nb = len(geo.lab)
    top = np.array([geo.top_z(k) for k in range(nb)])
    # horizontal width: the smaller of the two near-horizontal extents
    hw = []
    for k in range(nb):
        R, h = geo.R[k], geo.H[k]
        ax = sorted(range(3), key=lambda a: abs(R[2, a]))[:2]
        hw.append(min(2 * h[a] * np.linalg.norm(R[:2, a]) for a in ax))
    hw = np.array(hw)
    raised = (top > 0.03) & (top < 1.0) & (hw < 3.0)
    obst = raised & (not stair)
    is4 = obst & (hw <= 0.12) & (top <= 0.12)
    rr = np.asarray(c["root_rot"])
    qpos = np.concatenate([np.asarray(c["root_trans_offset"]), rr[:, [3, 0, 1, 2]], np.asarray(c["dof"])], 1).astype(float)
    fps = float(c["fps"])
    feet = [SC._feet(q) for q in qpos]
    sole = M["sole"]
    T = len(qpos)
    S = np.zeros((T, 2, len(sole), 3))
    for i in range(T):
        for f in (0, 1):
            p, R = feet[i][f]
            S[i, f] = p + sole @ R.T
    gap = np.full((T, 2), np.inf)
    for f in (0, 1):
        P = S[:, f].reshape(-1, 3)
        zs, _ = geo.surface(P[:, :2], P[:, 2] + 0.03)
        gap[:, f] = (P[:, 2] - zs).reshape(T, -1).min(1)
    ank = np.array([[feet[i][f][0] for f in (0, 1)] for i in range(T)])
    v = np.zeros((T, 2))
    v[1:] = np.linalg.norm(np.diff(ank[..., :2], axis=0), axis=-1) * fps
    settle = int(round(SC.SETTLE * fps))
    out = dict(td=0, on_top=0, on_top4=0, on_top_blk=0, tread=0, cross=0, cross4=0, peak=[], peak4=[], land4=0, td_obst=0)
    for f in (0, 1):
        cnt = (gap[:, f] <= CT) & (v[:, f] < 0.25)
        runs, i = [], 0
        while i < T:
            if cnt[i]:
                j = i
                while j + 1 < T and cnt[j + 1]:
                    j += 1
                if j - i + 1 >= 3:
                    runs.append((i, j))
                i = j + 1
            else:
                i += 1
        for r0, r1 in zip(runs[:-1], runs[1:]):
            L, Td = r0[1], r1[0]
            if np.linalg.norm(ank[Td, f, :2] - ank[L, f, :2]) < SC.MIN_MOVE:
                continue
            G = min(Td + settle, r1[1])
            P = S[G, f]
            zs, idx = geo.surface(P[:, :2], P[:, 2] + 0.03)
            sup = (P[:, 2] - zs) <= CT
            out["td"] += 1
            land_k = None
            ks = [k for k in set(idx[sup].tolist()) if k >= 0 and raised[k]]
            if ks:
                k = max(ks, key=lambda k_: int(np.sum(sup & (idx == k_))))
                if np.sum(sup & (idx == k)) / len(P) >= SC.ON_TOP_MIN:
                    land_k = k
            if land_k is not None:
                if obst[land_k]:
                    out["on_top"] += 1
                    out["on_top4" if is4[land_k] else "on_top_blk"] += 1
                else:
                    out["tread"] += 1
            # start box (lift-off support)
            Pl = S[L, f]
            zl, il = geo.surface(Pl[:, :2], Pl[:, 2] + 0.03)
            start_k = set(il[(Pl[:, 2] - zl) <= CT].tolist())
            # obstacles passed under the swing
            lo = S[L:Td + 1, f, :, :2].reshape(-1, 2).min(0) - 0.05
            hi = S[L:Td + 1, f, :, :2].reshape(-1, 2).max(0) + 0.05
            near = np.where(obst & (geo.lo[:, 0] <= hi[0]) & (geo.hi[:, 0] >= lo[0]) & (geo.lo[:, 1] <= hi[1]) & (geo.hi[:, 1] >= lo[1]))[0]
            for k in near:
                if k == land_k or k in start_k:
                    continue
                pk = -np.inf
                for i in range(L + 1, Td):
                    d = geo.rect_dist(k, S[i, f, :, :2])
                    o = d < 0
                    if o.any():
                        pk = max(pk, float(S[i, f, o, 2].min() - top[k]))
                if np.isfinite(pk):
                    out["cross"] += 1
                    out["peak"].append(round(pk, 3))
                    if is4[k]:
                        out["cross4"] += 1
                        out["peak4"].append(round(pk, 3))
    out["n_obst"] = int(obst.sum())
    out["n_4x4"] = int(is4.sum())
    out["dur"] = (T - 1) / fps
    return name, out


def jobs_for(cfg):
    d = cfg["dir"]
    J, setinfo = [], []
    seen_h = {}
    for si, s in enumerate(cfg["sets"]):
        if not s.get("props"):
            continue
        import joblib
        pp = os.path.join(d, s["pkl"])
        data = seen_h.setdefault(pp, joblib.load(pp))
        pr = json.load(open(os.path.join(d, s["props"])))
        fam = None
        if s.get("include_family"):
            man = {c_["clip"]: c_["family"] for c_ in json.load(open(s["manifest"]))["clips"]}
            fam = s["include_family"][0]
        label = (pathlib.Path(s["pkl"]).stem + ("@" + fam if fam else ""))
        stair = bool(STAIR_RE.search(label))
        n = 0
        for name, c in data.items():
            if fam and man.get(name) != fam:
                continue
            if s.get("exclude_name") and any(w in name.lower() for w in s["exclude_name"]):
                continue
            if f"s{si}/{name}" in s.get("exclude_clips", ()):
                continue
            if s.get("exclude_leg_flip") and float(np.abs(np.asarray(c["dof"])[:, [2, 8]]).max()) > 2.0:
                continue
            if name not in pr:
                continue
            J.append(((si, label, name), c, pr[name], stair))
            n += 1
            if os.environ.get("LIMIT") and n >= int(os.environ["LIMIT"]):
                break
        setinfo.append((si, label, s["weight"], n))
    return J, setinfo


JOBS = []


def run(i):
    key, c, boxes, stair = JOBS[i]
    try:
        return key, analyse((key[2], c, boxes, stair))[1]
    except Exception as e:  # noqa
        return key, dict(err=repr(e)[:200])


if __name__ == "__main__":
    cfg = json.load(open(sys.argv[1]))
    J, setinfo = jobs_for(cfg)
    JOBS.extend(J)                                   # workers read the clips through fork (copy-on-write), not pickled per job
    print("jobs", len(J), flush=True)
    res = []
    with Pool(int(sys.argv[3]) if len(sys.argv) > 3 else 8, maxtasksperchild=200) as pool:
        for n, r in enumerate(pool.imap(run, range(len(J)), chunksize=4)):
            res.append(r)
            if n % 500 == 0:
                print("done", n, flush=True)
    json.dump(dict(sets=setinfo, clips=[[list(k), o] for k, o in res]), open(sys.argv[2], "w"))
    print("DONE", flush=True)
