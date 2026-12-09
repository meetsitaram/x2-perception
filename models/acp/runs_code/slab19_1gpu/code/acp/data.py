"""Clip sets, terrain and reference-derived contact labels for ACP stage 1 (arXiv 2610.31608) on the X2.

Only kinematic clips are used; nothing here reads a SuperMimic checkpoint, rollout or label file. Contact labels are
derived from the reference kinematics and the clip's own terrain (the paper's oracle contacts): a body is in contact
when its contact point is within Z of the terrain under it and slower than V_CONTACT; runs shorter than MIN_RUN frames
are absorbed; the target of a frame is the next contact ONSET within HORIZON, at the terrain point under the body's
contact point once settled.
"""
from __future__ import annotations

import json
import math
import os
import socket
import uuid

import joblib
import numpy as np
import torch

from gear_sonic.supermimic.assets import build_x2

# Speed cap on every goal route (user, 2026-11-30: "0.81 m/s - can we cap max speed to 0.5 m/s somehow?"; "does not like high speeds
# indoors"): move2goal pays only while the pelvis speed is <= the route's v_max, so the tiles' v_max (logs 2.0, extended 0.8) is clamped
# here to ACP_VMAX_CAP (default 0.5 m/s; 0 = off, the tiles' own values). No minimum speed (user: "the model can learn to go slow").
VMAX_CAP = float(os.environ.get("ACP_VMAX_CAP", "0.5") or 0)
assert VMAX_CAP == 0 or VMAX_CAP > 0.1, "ACP_VMAX_CAP must exceed move2goal's V_MIN 0.1 m/s"
from gear_sonic.supermimic.kinematics import X2Kinematics, mv3
from gear_sonic.supermimic.motion import MotionLib


def wall_order(W, P, return_dist=False):
    """per-world boxes W (n, 10: centre, half, quat wxyz) sorted by their footprint's distance to the route polyline P (k, 2: spawn +
    waypoints, sampled every 0.2 m along its legs), nearest first (tools/audit_solid.py wall_order is the same in numpy)"""
    seg = [P[:1, :2]]
    for a_, b_ in zip(P[:-1, :2], P[1:, :2]):
        m_ = max(1, int(math.ceil(float((b_ - a_).norm()) / 0.2)))
        seg.append(a_ + (b_ - a_) * (torch.arange(1, m_ + 1, device=P.device, dtype=P.dtype) / m_)[:, None])
    P = torch.cat(seg)
    w_, x_, y_, z_ = W[:, 6], W[:, 7], W[:, 8], W[:, 9]
    R = torch.stack([torch.stack([1 - 2 * (y_ * y_ + z_ * z_), 2 * (x_ * y_ - z_ * w_), 2 * (x_ * z_ + y_ * w_)], -1),
                     torch.stack([2 * (x_ * y_ + z_ * w_), 1 - 2 * (x_ * x_ + z_ * z_), 2 * (y_ * z_ - x_ * w_)], -1),
                     torch.stack([2 * (x_ * z_ - y_ * w_), 2 * (y_ * z_ + x_ * w_), 1 - 2 * (x_ * x_ + y_ * y_)], -1)], -2)   # (n, 3, 3)
    d = torch.cat((P[None, :, :2] - W[:, None, :2], torch.zeros_like(P[None, :, :1]).expand(len(W), -1, 1)), -1)   # (n, k, 3), z = 0
    loc = torch.einsum("nji,nkj->nki", R, d)                       # into box coordinates
    out = (loc.abs() - W[:, None, 3:6]).clamp(min=0)
    dist = out[..., :2].norm(dim=-1).amin(1)
    o = torch.sort(dist, stable=True).indices
    return (o, dist) if return_dist else o
from gear_sonic.supermimic.terrain import Terrain, box_top

KEEP_M = float(os.environ.get("ACP_SOLID_KEEP_M", "2.0"))   # a per-world solid this close to the route (footprint) must get a slot (2026-11-30)

BODIES = ("left_foot", "right_foot", "left_knee", "right_knee", "left_hand", "right_hand", "left_elbow", "right_elbow", "pelvis")
LINKS = ("left_ankle_roll_link", "right_ankle_roll_link", "left_knee_link", "right_knee_link", "left_wrist_roll_link",
         "right_wrist_roll_link", "left_elbow_link", "right_elbow_link", "pelvis")
# contact point of each body in its link frame: sole centre for the feet, link origin otherwise
SOLE_Z = -0.073
POINT = ((0.038, 0.0, SOLE_Z), (0.038, 0.0, SOLE_Z)) + ((0.0, 0.0, 0.0),) * 7
SOLE_CORNERS = ((-0.072, -0.065, SOLE_Z), (-0.072, 0.065, SOLE_Z), (0.148, -0.065, SOLE_Z), (0.148, 0.065, SOLE_Z))
RADIUS = (0.0, 0.0, 0.06, 0.06, 0.05, 0.05, 0.05, 0.05, 0.10)  # m: body surface below the contact point (non-feet)
Z_FOOT, Z_TOUCH, V_CONTACT, MIN_RUN = 0.04, 0.02, 0.5, 4
HORIZON_STEPS, SETTLE = 75, 25                                  # 1.5 s at 50 Hz; settle window after touchdown
SEG_S, SEG_MAX_S = 10.0, 12.0                                   # clips longer than SEG_MAX_S are cut into ~SEG_S pieces


def load_sets(cfg_path: str):
    """cfg: {"dir": ..., "hmap": file or "", "sets": [{"pkl", "props" (or ""), "weight", "shift": [x, y] (optional)}]}.
    Returns clips {name: clip}, props {name: boxes}, set_of {name: set index}, cfg."""
    cfg = json.load(open(cfg_path))
    d = cfg["dir"]
    clips, props, set_of = {}, {}, {}
    clip_walls = {}                                       # loader name -> (world solids, root xy path): sets with "props_as_walls"
    _pkl, _man = {}, {}                                   # one load per file when several sets share it (include_family)
    for si, s in enumerate(cfg["sets"]):
        pp = os.path.join(d, s["pkl"])
        data = _pkl[pp] if pp in _pkl else _pkl.setdefault(pp, joblib.load(pp))
        pr = json.load(open(os.path.join(d, s["props"]))) if s.get("props") else {}
        sh = np.array(list(s.get("shift", [0.0, 0.0])) + [0.0])
        dropped = 0
        # family split (fresh run 2026-11-30, LAUNCH agent): "include_family": [...] keeps only the clips whose family in the
        # manifest.json beside the props file (or "manifest") is listed, so one harvested pickle can be several equal-share sets.
        # Without the key nothing changes. The set name (logs / metrics) becomes "<pkl>@<first family>".
        fam_of, route_of = None, {}
        if s.get("include_family"):
            mp = s.get("manifest") or os.path.join(os.path.dirname(os.path.join(d, s["props"])), "manifest.json")
            if mp not in _man:
                _mc = json.load(open(mp))["clips"]
                _man[mp] = ({c_["clip"]: c_.get("family") for c_ in _mc}, {c_["clip"]: c_.get("route") for c_ in _mc})
            fam_of, route_of = _man[mp]
        for name, c in data.items():
            if fam_of is not None and fam_of.get(name) not in s["include_family"]:
                continue
            # style filter (data set 2e, 2026-11-12): drop clips whose name contains one of the words (case-insensitive)
            if s.get("exclude_name") and any(w in name.lower() for w in s["exclude_name"]):
                dropped += 1
                continue
            if name in s.get("exclude_clips", ()):
                dropped += 1
                continue
            # clip-quality filters (cfg, per set): a leg solved on the flipped branch (|hip yaw| > 2 rad; MJCF joints 2 and 8),
            # or a single step higher than exclude_step_over metres in the clip's props (floor -> box or box -> box)
            if s.get("exclude_leg_flip") and float(np.abs(np.asarray(c["dof"])[:, [2, 8]]).max()) > 2.0:
                dropped += 1
                continue
            if s.get("exclude_step_over") and name in pr:
                tops = sorted({0.0} | {round(box_top(b_), 3) for b_ in pr[name] if box_top(b_) < 1.5})   # full rotation (2026-11-30)
                if any(b2 - b1 > float(s["exclude_step_over"]) for b1, b2 in zip(tops[:-1], tops[1:])):
                    dropped += 1
                    continue
            fps = float(c["fps"])
            T = len(c["dof"])
            dur = (T - 1) / fps
            k = 1 if dur <= SEG_MAX_S else int(np.ceil(dur / SEG_S))
            edges = np.linspace(0, T - 1, k + 1).round().astype(int)
            for i in range(k):
                a, b = edges[i], edges[i + 1] + 1
                nm = f"s{si}/{name}" + (f"#{i}" if k > 1 else "")
                if nm in s.get("exclude_clips", ()):          # data set 2f: single segments, by their loader name
                    dropped += 1
                    continue
                clips[nm] = dict(root_trans_offset=np.asarray(c["root_trans_offset"])[a:b] + sh,
                                 root_rot=np.asarray(c["root_rot"])[a:b], dof=np.asarray(c["dof"])[a:b], fps=fps)
                if name in pr:
                    boxes = pr[name]
                    if sh.any():
                        boxes = [dict(b_, center=[b_["center"][0] + sh[0], b_["center"][1] + sh[1], b_["center"][2]]) for b_ in boxes]
                    if s.get("props_as_walls"):
                        # set key "props_as_walls" (2026-12-01, user: "harvested walks use the same storage as the routes"): the clip
                        # takes its route's storage (manifest "route" = goal tile name, resolved below): the tile's "boxes" as Terrain
                        # props (at most 27) and its tile_walls in the per-world wall slots (physics only), heights from the scan
                        # raster + those boxes, exactly as the route. As Terrain props the harvest's boxes made K = 365 (street front)
                        # and every height lookup tested all 365 boxes per point: 7x slower steps on the 8-GPU node.
                        clip_walls[nm] = (route_of.get(name), boxes, clips[nm]["root_trans_offset"][:, :2])
                    else:
                        props[nm] = boxes
                set_of[nm] = si
        if dropped:
            print(f"[data] {s['pkl']}: {dropped} of {len(data)} clips left out by the quality filters", flush=True)
    if cfg.get("goal_tiles"):                  # stage 3: goal-reaching tiles as short standing clips (acp/goals.py); weight 0 in the
        g = cfg["goal_tiles"]                  # reference sampling, the goal environments draw them by family and level
        gt = json.load(open(g["file"] if os.path.isabs(g["file"]) else os.path.join(d, g["file"])))
        si = len(cfg["sets"])
        cfg["sets"] = cfg["sets"] + [dict(pkl="goal_tiles.pkl", props="", weight=0.0, goal=True)]
        q0 = np.asarray(gt["default_q"], dtype=np.float32)
        for t in gt["tiles"]:
            x, y, z, yaw = t["spawn"]
            nm = f"s{si}/{t['name']}"
            T = 3
            clips[nm] = dict(root_trans_offset=np.tile(np.array([x, y, z + gt["stand_root_h"]], np.float32), (T, 1)),
                             root_rot=np.tile(np.array([0.0, 0.0, np.sin(yaw / 2), np.cos(yaw / 2)], np.float32), (T, 1)),
                             dof=np.tile(q0, (T, 1)), fps=50.0)
            props[nm] = t["boxes"]
            set_of[nm] = si
        cfg["_goal_tiles"] = gt
        print(f"[data] goal tiles: {len(gt['tiles'])} from {g['file']}", flush=True)
    if clip_walls:
        gt_ = cfg.get("_goal_tiles")
        if not gt_ or not gt_.get("tile_walls"):
            raise RuntimeError("sets with \"props_as_walls\" need goal tiles with tile_walls (the routes' storage)")
        tby = {t["name"]: t for t in gt_["tiles"]}
        tw_ = gt_["tile_walls"]
        miss = sorted({r for r, _, _ in clip_walls.values() if r not in tby})
        if miss:
            raise RuntimeError(f"props_as_walls: {len(miss)} manifest routes not among the goal tiles, e.g. {miss[:3]}")
        cfg["_clip_route"] = {nm: r for nm, (r, _, _) in clip_walls.items()}     # route_seen_maps: the clip reads its route's patch
        for nm, (r, _, path) in list(clip_walls.items()):
            t = tby[r]
            if t["boxes"]:
                props[nm] = t["boxes"]
            else:
                props.pop(nm, None)
            clip_walls[nm] = ([dict(center=w[0:3], half=w[3:6], quat=w[6:10], kind="wall") for w in tw_.get((t.get("info") or {}).get("tile_id"), [])], path)
        print(f"[data] props_as_walls: {len(clip_walls)} clips take their route's storage (wall slots: most "
              f"{max(len(w) for w, _ in clip_walls.values())}; route boxes: most {max(len(props.get(n, [])) for n in clip_walls)})", flush=True)
    cfg.setdefault("_clip_route", {})
    cfg["_clip_walls"] = clip_walls
    return clips, props, set_of, cfg


def load_label_cache(cache, dev, num_frames):
    """The contact-label cache, or None when it is missing, unreadable or for other clip sets (then the caller relabels).
    2026-12-01 crash fix (docs/FINDINGS.md "s3_ft1 trainer crashes"): after the 05:35 data switch all 8 ranks found no cache, labelled
    and torch.save'd the same file at once; ranks 1 and 7 opened it half-written (zip central directory missing / legacy-format error)
    and the trainer died. A stale cache (new goal tiles = new frame count) used to fail an assert and crash-loop the supervisor."""
    if not os.path.exists(cache):
        return None
    try:
        lab = torch.load(cache, map_location=dev)
    except Exception as e:                                       # half-written or corrupt: relabel (the writer replaces it atomically)
        print(f"[data] label cache {cache} unreadable ({type(e).__name__}): relabelling", flush=True)
        return None
    if lab["contact"].shape[0] != num_frames:
        print(f"[data] label cache {cache} is for {lab['contact'].shape[0]} frames, the clip sets have {num_frames}: relabelling", flush=True)
        return None
    return lab


def save_label_cache(lab, cache):
    """Atomic write: a private temporary file in the same folder, then os.replace, so a reader sees the old file or the whole new one."""
    tmp = f"{cache}.tmp.{socket.gethostname()}.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    try:
        torch.save(lab, tmp)
        os.replace(tmp, cache)
    except OSError as e:                                         # read-only folder etc.: train without the cache
        print(f"[data] label cache not written ({e})", flush=True)
        if os.path.exists(tmp):
            os.remove(tmp)


def split_family(tiles, families, spec):
    """Q_stairs (2026-12-05, user: "focus only on the garage stair routes so they get a ton of training time"): ACP_GOAL_FAM_SPLIT=
    "src:substr:new" moves the tiles of family src whose info.tile_id (or name) contains substr into a new family new, appended to
    families (in place), so ACP_GOAL_FAM_W can weight it on its own. The goal file is not changed (its audits and caches stay valid).
    Returns (fam_of(tile) -> family name, new family name or None). Empty spec: identity."""
    if not spec:
        return (lambda t: t["family"]), None
    src, sub, new = spec.split(":")
    assert src in families and new not in families, f"ACP_GOAL_FAM_SPLIT {spec}: bad families"
    moved = {t["name"] for t in tiles if t["family"] == src and sub in ((t.get("info") or {}).get("tile_id") or t["name"])}
    assert moved, f"ACP_GOAL_FAM_SPLIT {spec}: no tile matches"
    assert len(moved) < sum(1 for t in tiles if t["family"] == src), f"ACP_GOAL_FAM_SPLIT {spec}: would empty {src}"
    families.append(new)
    return (lambda t: new if t["name"] in moved else t["family"]), new


def fill_levels(pools_f, nlev):
    """In place: each empty level < nlev of one family's pools takes a copy of the nearest non-empty level's clip list (lower first
    on a tie). Used only for the two families of ACP_GOAL_FAM_SPLIT (tiles keep their own levels; the curriculum needs a route at
    every level)."""
    full = [l for l in range(nlev) if pools_f[l]]
    assert full, "fill_levels: family has no routes"
    for l in range(nlev):
        if not pools_f[l]:
            src = min(full, key=lambda k: (abs(k - l), k))
            pools_f[l] = list(pools_f[src])


class Dataset:
    def __init__(self, cfg_path: str, device, cache: str = ""):
        clips, props, set_of, cfg = load_sets(cfg_path)
        self.cfg = cfg
        dev = self.device = torch.device(device)
        plant = os.environ.get("ACP_PLANT") or None      # None = the active plant (vendor_20260823); e.g. ACP_PLANT=mc_20261024
        base = build_x2(plant, foot_terrain=True)
        self.kin = X2Kinematics(base.model, dev)
        self.motion = m = MotionLib(clips, self.kin, dev)
        hmap = os.path.join(cfg["dir"], cfg["hmap"]) if cfg.get("hmap") else ""
        # cfg "prop_world_slots": true (2026-11-30): props as K per-world box geoms (pose, size, full rotation written at reset);
        # without it the legacy per-size mocap slots, which Terrain refuses above ACP_PROP_SLOTS_MAX instead of dropping props
        self.terrain = Terrain(m.names, props, dev, hmap, world_slots=bool(cfg.get("prop_world_slots", False)))
        # physics raster (cfg "hmap_phys", 2026-11-27): the floor and what is low; tall things (walls, rails, posts ...) are
        # per-world boxes (cfg "wall_slots", goal tiles' "tile_walls"). The scan raster (cfg "hmap": everything) stays what
        # the height scans read, so walls and rails are seen as before.
        raster_phys = self.terrain.raster
        if cfg.get("hmap_phys"):
            zp = np.load(os.path.join(cfg["dir"], cfg["hmap_phys"]))
            raster_phys = dict(x0=float(zp["x0"]), y0=float(zp["y0"]), res=float(zp["res"]), grid=np.nan_to_num(np.maximum(zp["grid"], 0.0)).astype(np.float32))
        self.wall_slots = int(cfg.get("wall_slots", 0)) if cfg.get("hmap_phys") else 0
        self.x2 = build_x2(plant, prop_slots=self.terrain.slot_half or None, raster=raster_phys, foot_terrain=True, wall_slots=self.wall_slots,
                           prop_world_slots=self.terrain.K if self.terrain.world_slots else 0)
        self.link_idx = self.kin.body_index(list(LINKS))
        self.point = torch.tensor(POINT, device=dev)
        self.corners = torch.tensor(SOLE_CORNERS, device=dev)
        self.radius = torch.tensor(RADIUS, device=dev)
        # clip sampling: each set gets its weight, shared between its clips by duration
        w = torch.zeros(len(m.names), device=dev)
        sid = torch.tensor([set_of[n] for n in m.names], device=dev)
        for si, s in enumerate(cfg["sets"]):
            mask = sid == si
            ln = m.clip_len.float() * mask
            mult = 1.0                                              # focus: ACP_SET_W_MULT="name part:factor,.." (the forked focus run)
            for kv in [x for x in os.environ.get("ACP_SET_W_MULT", "").split(",") if x]:
                if kv.split(":")[0] in s["pkl"]:
                    mult = float(kv.split(":")[1])
            w += mult * float(s["weight"]) * ln / ln.sum().clamp(min=1)
        self.clip_w = w / w.sum()
        self.clip_set = sid
        self.set_names = [s["pkl"].replace(".pkl", "") + ("@" + s["include_family"][0] if s.get("include_family") else "") for s in cfg["sets"]]
        self.grounded = self._ground([si for si, s in enumerate(cfg["sets"]) if s.get("ground_stance")])
        self.armfix = self._armfix(cfg, os.path.dirname(os.path.abspath(cfg_path)))
        self._goals(cfg)
        # cfg "route_seen_maps": true (2026-12-01, user: "make sure such discrepancies don't creep up into training or evals"): goal tiles
        # and props_as_walls clips read a per-route patch = max(physics raster, the route's walls, its boxes) instead of the scan raster,
        # so the seen height is what the physics stands on (acp/route_seen.py). Without the key nothing changes.
        if cfg.get("route_seen_maps"):
            from acp.route_seen import for_dataset
            self.route_seen = for_dataset(self, cfg, raster_phys if cfg.get("hmap_phys") else None)
        lab = load_label_cache(cache, dev, m.num_frames) if cache else None
        if lab is None:
            lab = self._label()
            if cache:
                save_label_cache(lab, cache)
        self.contact, self.occ, self.next = lab["contact"], lab["occ"], lab["next"]   # (F, 9) bool, (F, 9) bool, (F, 9, 3)

    # ---------------------------------------------------------------- contact points
    def body_points(self, S):
        """Contact points of the nine bodies for a state (p, R, v, w, q, qd): positions (..., 9, 3), velocities, and
        the link rotations (..., 9, 3, 3)."""
        P, Rb, V, W = self.kin.forward(*S)
        i = self.link_idx
        P, Rb, V, W = P[..., i, :], Rb[..., i, :, :], V[..., i, :], W[..., i, :]
        off = mv3(Rb, self.point)
        return P + off, V + torch.cross(W, off, dim=-1), Rb, P

    def _goals(self, cfg):
        """Stage-3 goal tiles per clip: is_goal (C,), route waypoints (C, K, 5: x, y, floor z, heading, station), count (C,),
        v_max (C,), level (C,), family (C,); pools[f][l] = clip ids of family f at level l (for the goal environments)."""
        m, dev = self.motion, self.device
        C = len(m.names)
        self.is_goal = torch.zeros(C, dtype=torch.bool, device=dev)
        gt = cfg.get("_goal_tiles")
        self.goal_families = list(gt["families"]) if gt else []
        # defined without goal tiles too (fresh run 2026-11-30): env.step reads goal_T[clip] under torch.where for every env, so a
        # stage-1 / stage-2 cfg without goal tiles crashed at the first step (AttributeError 'goal_T'; found by ops_g8/fresh/cpu_smoke.sh)
        self.goal_T = torch.full((C,), 750, dtype=torch.long, device=dev)
        if not gt:
            return
        by = {f"s{len(cfg['sets']) - 1}/{t['name']}": t for t in gt["tiles"]}
        fam_of, split_new = split_family(gt["tiles"], self.goal_families, os.environ.get("ACP_GOAL_FAM_SPLIT", ""))   # Q_stairs (off)
        K = max(len(t["route"]) for t in gt["tiles"])
        self.goal_wp = torch.zeros(C, K, 5, device=dev)
        self.goal_n = torch.zeros(C, dtype=torch.long, device=dev)
        tw = gt.get("tile_walls") or {}
        self.wall_slots = getattr(self, "wall_slots", 0) if tw else 0
        park = torch.tensor([0.0, 0.0, -50.0, 0.01, 0.01, 0.01, 1.0, 0.0, 0.0, 0.0], device=dev)       # an unused slot: a 2 cm box 50 m down
        self.goal_walls = park.repeat(C, max(self.wall_slots, 1), 1)
        self.goal_vmax = torch.full((C,), 2.0, device=dev)
        self.goal_level = torch.full((C,), -1, dtype=torch.long, device=dev)
        self.goal_T = torch.full((C,), 750, dtype=torch.long, device=dev)        # control steps per goal episode (15 s)
        GOAL_T_FAMS = [x for x in os.environ.get("ACP_GOAL_T_FAMS", "").split(",") if x]; GOAL_T_V = float(os.environ.get("ACP_GOAL_T_V", "0.3"))
        self.goal_family = torch.full((C,), -1, dtype=torch.long, device=dev)
        self.stand_root_h = float(gt["stand_root_h"])
        # levels per family: 10, stepping stones 20 (user, 2026-11-28: "For these like 20 levels of difficulty"); the curriculum
        # clamps each family at its own top level (env goal_nlev)
        nlev = {f: 10 for f in self.goal_families}
        for t in gt["tiles"]:
            if fam_of(t) in nlev:
                nlev[fam_of(t)] = max(nlev[fam_of(t)], int(t["level"]) + 1)
        LM = max(nlev.values())
        self.goal_nlev = torch.tensor([nlev[f] for f in self.goal_families], dtype=torch.long, device=dev)
        pools = [[[] for _ in range(LM)] for _ in self.goal_families]
        for c, n in enumerate(m.names):
            t = by.get(n)
            if t is None:
                continue
            self.is_goal[c] = True
            r = torch.tensor(t["route"], device=dev, dtype=torch.float32)
            self.goal_wp[c, :len(r)] = r
            self.goal_wp[c, len(r):] = r[-1]
            self.goal_n[c] = len(r)
            self.goal_vmax[c] = min(float(t["v_max"]), VMAX_CAP) if VMAX_CAP > 0 else float(t["v_max"])
            self.goal_level[c] = int(t["level"])
            # episode time per route (ACP_GOAL_T_FAMS, 2026-11-28): the stepping-stone routes are 7.0-8.7 m and cannot be split
            # (a piece would start on a stone), so the 15 s episode timed out good crossings: 30 % "success" at level 0 while the
            # eval, which gives more time, passes level 0. Listed families get length / ACP_GOAL_T_V (0.3 m/s) + 2 s + 1 s per
            # station, never under 15 s.
            if "all" in GOAL_T_FAMS or t["family"] in GOAL_T_FAMS:     # "all": every goal route (2026-11-28: 35-69 % of the routes of eleven families need more than 15 s at 0.4 m/s)
                pts_ = [t["spawn"][:2]] + [w[:2] for w in t["route"]]
                L_ = sum(math.dist(a_, b_) for a_, b_ in zip(pts_[:-1], pts_[1:]))
                self.goal_T[c] = max(750, int(50 * (L_ / GOAL_T_V + 2.0 + sum(1 for w in t["route"] if w[4] > 0.5))))
            W = tw.get((t.get("info") or {}).get("tile_id"), []) if self.wall_slots else []
            if W:                                                         # the tile's tall boxes; if more than the slots, those nearest the route
                W = torch.tensor(W, device=dev, dtype=torch.float32)
                if len(W) > self.wall_slots:
                    # nearest to the route by footprint, not by centre (2026-11-30, data v5t: long riser boxes and rails have far
                    # centres but edges on the route); acp/tools/audit_solid.py picks the same way and fails a tile that loses a
                    # solid within 1 m of its route
                    o_, d_ = wall_order(W, torch.cat((torch.tensor([t["spawn"][:2]], device=dev), r[:, :2])), return_dist=True)
                    # 2026-11-30 (user: "no per-tile slot limit silently drops objects near the path: raise limits or fail
                    # loudly"): a dropped solid must be farther than KEEP_M from the route
                    if float(d_[o_[self.wall_slots]]) < KEEP_M:
                        raise RuntimeError(f"goal tile {t['name']}: {int((d_ < KEEP_M).sum())} solids within {KEEP_M} m of the route "
                                           f"but wall_slots = {self.wall_slots}: raise wall_slots in the data cfg")
                    W = W[o_[: self.wall_slots]]
                # zero-thickness source panels (goal_tiles_v5u homes_L3_v0 79-86, homes_L7_v0 77-80: half z = 0) -> 5 mm, the same
                # floor as tools/props_from_tiles.py (a size-0 box has no collision volume; 2026-11-30 late)
                W = W.clone(); W[:, 3:6] = W[:, 3:6].clamp(min=0.005)
                self.goal_walls[c, :len(W)] = W
            f = self.goal_families.index(fam_of(t))
            self.goal_family[c] = f
            # focus: ACP_GOAL_TURN_REPEAT=n puts a route with a turn in place (two consecutive waypoints at one spot, the second a
            # station with another heading) n times into its level's pool, so it is drawn n times as often
            rt_ = t["route"]
            is_turn = any(abs(a_[0] - b_[0]) < 1e-3 and abs(a_[1] - b_[1]) < 1e-3 and b_[4] > 0.5 for a_, b_ in zip(rt_[:-1], rt_[1:]))
            pools[f][int(t["level"])] += [c] * (int(os.environ.get("ACP_GOAL_TURN_REPEAT", "1")) if is_turn else 1)
        cw = cfg.get("_clip_walls") or {}
        if cw and not self.wall_slots:
            raise RuntimeError("sets with \"props_as_walls\" need wall slots: cfg \"wall_slots\" > 0, \"hmap_phys\" and goal tiles with tile_walls")
        for c, n in enumerate(m.names):                               # reference clips with props_as_walls: same slots as the routes
            if n not in cw:
                continue
            boxes, path = cw[n]
            if not boxes:                                             # a route with no tile walls (e.g. the separate stair tiles)
                continue
            W = torch.tensor([list(b_["center"]) + list(b_["half"]) + list(b_.get("quat") or
                              [math.cos(float(b_.get("yaw", 0.0)) / 2), 0.0, 0.0, math.sin(float(b_.get("yaw", 0.0)) / 2)]) for b_ in boxes],
                             device=dev, dtype=torch.float32)
            if len(W) > self.wall_slots:                              # nearest the clip's path first; a dropped solid must be far away
                P_ = torch.as_tensor(np.asarray(path)[::5], device=dev, dtype=torch.float32)
                o_, d_ = wall_order(W, P_, return_dist=True)
                if float(d_[o_[self.wall_slots]]) < KEEP_M:
                    raise RuntimeError(f"clip {n}: {int((d_ < KEEP_M).sum())} solids within {KEEP_M} m of its path but wall_slots = "
                                       f"{self.wall_slots}: raise wall_slots in the data cfg")
                W = W[o_[: self.wall_slots]]
            W = W.clone(); W[:, 3:6] = W[:, 3:6].clamp(min=0.005)
            self.goal_walls[c, :len(W)] = W
        if split_new is not None:                                     # Q_stairs: empty levels of the split pair (source and new family)
            for fn_ in (split_new, os.environ["ACP_GOAL_FAM_SPLIT"].split(":")[0]):        # take the nearest level's routes
                fill_levels(pools[self.goal_families.index(fn_)], int(self.goal_nlev[self.goal_families.index(fn_)]))
        P = max(len(p) for fam in pools for p in fam)
        self.goal_pool = torch.zeros(len(pools), LM, P, dtype=torch.long, device=dev)
        self.goal_pool_n = torch.zeros(len(pools), LM, dtype=torch.long, device=dev)
        for f, fam in enumerate(pools):
            for l, p in enumerate(fam):
                if l >= int(self.goal_nlev[f]):
                    continue
                assert p, f"no goal tile for family {self.goal_families[f]} level {l}"
                self.goal_pool[f, l, :len(p)] = torch.tensor(p, device=dev)
                self.goal_pool_n[f, l] = len(p)

    def _armfix(self, cfg, cfg_dir):
        """Arm clearance data fix (cfg key "armfix": file from tools/arm_clear.py): per-frame offsets of shoulder roll and
        elbow so each arm clears its thigh and the torso by >= 1 cm with the training collision geometry; joint velocities
        follow by central differences within each clip. ACP_NO_ARMFIX=1 skips it (used by arm_clear.py itself)."""
        if not cfg.get("armfix") or os.environ.get("ACP_NO_ARMFIX"):
            return None
        fx = torch.load(os.path.join(cfg_dir, cfg["armfix"]), map_location="cpu")
        m = self.motion
        nc, F0 = len(fx["names"]), int(fx["num_frames"])          # the file covers the reference clips; goal tiles (stage 3) come after
        assert list(m.names[:nc]) == list(fx["names"]) and int(m.clip_end[nc - 1]) + 1 == F0, "armfix file does not match the clip sets"
        cols = [self.x2.joint_names.index(n) for n in fx["joints"]]
        dq = fx["dq"].to(self.device, m.q.dtype)
        m.q[:F0, cols] += dq
        vel = torch.zeros_like(dq)
        vel[1:-1] = (dq[2:] - dq[:-2]) / (2 * 0.02)
        s, e = m.clip_start[:nc], m.clip_end[:nc]
        vel[s] = (dq[torch.minimum(s + 1, e)] - dq[s]) / 0.02
        vel[e] = (dq[e] - dq[torch.maximum(e - 1, s)]) / 0.02
        m.qd[:F0, cols] += vel
        print(f"[data] armfix: {cfg['armfix']} applied ({int((dq.abs().amax(-1) > 1e-4).sum())} of {m.num_frames} frames changed, "
              f"largest {float(dq.abs().max()):.2f} rad)", flush=True)
        return cfg["armfix"]

    def _ground(self, sets):
        """Data-build fix for clips whose stance soles sit inside their terrain (cfg flag "ground_stance" per set): if the
        median gap of the lowest sole corner of the feet in stance is below -1.5 cm, the whole clip is lifted by that amount.
        Returns (clips lifted, clips checked, largest lift in m)."""
        if not sets:
            return (0, 0, 0.0)
        m, T = self.motion, self.terrain
        link = self.kin.body_index(["left_ankle_roll_link", "right_ankle_roll_link"])
        lifted, checked, most = 0, 0, 0.0
        for c in torch.isin(self.clip_set, torch.tensor(sets, device=self.device)).nonzero().squeeze(-1).tolist():
            a, b = int(m.clip_start[c]), int(m.clip_end[c]) + 1
            f = torch.arange(a, b, device=self.device)
            P, Rb, V, W = self.kin.forward(*m.ref_state(f))
            P, Rb, V, W = P[:, link], Rb[:, link], V[:, link], W[:, link]
            cp = P[:, :, None, :] + mv3(Rb[:, :, None, :, :], self.corners)
            h = T.height(cp[..., 0].reshape(len(f), 8), cp[..., 1].reshape(len(f), 8), m.clip_id[f]).reshape(len(f), 2, 4)
            gap = (cp[..., 2] - h).amin(-1)
            off = mv3(Rb, self.point[:2])
            st = ((V + torch.cross(W, off, dim=-1)).norm(dim=-1) < V_CONTACT) & (gap.abs() < 0.08)
            checked += 1
            if int(st.sum()) < 10:
                continue
            md = float(gap[st].median())
            if md < -0.015:
                m.root_p[a:b, 2] -= md
                lifted += 1; most = max(most, -md)
        print(f"[data] ground_stance: {lifted} of {checked} clips lifted (largest {100 * most:.1f} cm)", flush=True)
        return (lifted, checked, most)

    def _label(self):
        m, T = self.motion, self.terrain
        F = m.num_frames
        gap = torch.zeros(F, 9, device=self.device)
        spd = torch.zeros(F, 9, device=self.device)
        pts = torch.zeros(F, 9, 3, device=self.device)
        gnd = torch.zeros(F, 9, device=self.device)
        for a in range(0, F, 20000):
            f = torch.arange(a, min(a + 20000, F), device=self.device)
            p, v, Rb, origin = self.body_points(m.ref_state(f))
            clip = m.clip_id[f]
            h = T.height(p[..., 0], p[..., 1], clip)
            g = p[..., 2] - h - self.radius
            # feet: the lowest sole corner over the terrain under it (a toe-down foot touches with its toe)
            c = origin[:, :2, None, :] + mv3(Rb[:, :2, None, :, :], self.corners)          # (n, 2, 4, 3)
            hc = T.height(c[..., 0].reshape(len(f), 8), c[..., 1].reshape(len(f), 8), clip).reshape(len(f), 2, 4)
            g[:, :2] = (c[..., 2] - hc).min(-1).values
            gap[f], spd[f], pts[f], gnd[f] = g, v.norm(dim=-1), p, h
        zmax = torch.tensor([Z_FOOT, Z_FOOT] + [Z_TOUCH] * 7, device=self.device)
        raw = ((gap < zmax) & (spd < V_CONTACT)).cpu().numpy()
        gap_n, pts_n, gnd_n = gap.cpu().numpy(), pts.cpu().numpy(), gnd.cpu().numpy()
        contact = np.zeros((F, 9), bool)
        occ = np.zeros((F, 9), bool)
        nxt = np.zeros((F, 9, 3), np.float32)
        starts, lens = m.clip_start.cpu().numpy(), m.clip_len.cpu().numpy()
        for a, n in zip(starts, lens):
            for b in range(9):
                c = raw[a:a + n, b].copy()
                # absorb short runs of either state
                edges = np.flatnonzero(np.diff(c.astype(np.int8))) + 1
                bounds = np.concatenate(([0], edges, [n]))
                for i in range(len(bounds) - 1):
                    s, e = bounds[i], bounds[i + 1]
                    if e - s < MIN_RUN and s > 0 and e < n:
                        c[s:e] = c[s - 1]
                contact[a:a + n, b] = c
                on = np.flatnonzero(c[1:] & ~c[:-1]) + 1                      # onsets
                if len(on) == 0:
                    continue
                ends = np.concatenate((np.flatnonzero(~c[1:] & c[:-1]) + 1, [n]))
                tgt = np.zeros((len(on), 3), np.float32)
                for k, o in enumerate(on):
                    e = ends[ends > o][0]
                    w = slice(a + o, a + min(o + SETTLE, e))
                    j = a + o + int(np.argmin(gap_n[w, b]))
                    tgt[k] = (pts_n[j, b, 0], pts_n[j, b, 1], gnd_n[j, b])
                t = np.arange(n)
                k = np.searchsorted(on, t, side="right")                    # first onset strictly after t
                ok = k < len(on)
                kk = np.minimum(k, len(on) - 1)
                ok &= (on[kk] - t) <= HORIZON_STEPS
                occ[a:a + n, b] = ok
                nxt[a:a + n, b] = np.where(ok[:, None], tgt[kk], 0.0)
        dev = self.device
        return dict(contact=torch.as_tensor(contact, device=dev), occ=torch.as_tensor(occ, device=dev),
                    next=torch.as_tensor(nxt, device=dev))
