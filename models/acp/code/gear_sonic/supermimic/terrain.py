"""Props and the height scan for terrain-aware SuperMimic (ACP's contact-informed tracker sees a 9 x 7 height scan).

Props: per clip, a list of static boxes (center xyz, half extents xyz, "quat" wxyz or, in older files, "yaw") from a JSON sidecar keyed by clip name
(``x2_chains_props.json``: the props each chained motion was generated on). Every clip's boxes are assigned to a fixed
set of SLOTS (one MuJoCo mocap box each, so all worlds share one model): a slot per distinct box size, as many of each
as the clip that needs most. A clip leaves unused slots parked far below the floor. Clips with no entry have no props.

Height scan: SCAN_NX x SCAN_NY points on a grid in the robot's heading frame (x forward, y left; SCAN_X / SCAN_Y
spacing, from SCAN_X0 behind to ahead), height of the highest box top under each point (the floor is 0), relative to
the root height (ACP: relative to the base height). Exact and cheap (analytic boxes), so it is the same in the simulator,
in imagined rollouts and in the critic. Not differentiable in the root position (the scan is an input, like the goal).

Course (2026-10-27): a height raster (loco-manip-apparatus ``build/hmap/<scene>_20mm.npz``: x0, y0, res, grid) is the
static terrain every world shares: a MuJoCo heightfield in the physics (add_hfield) and, in the scan, the raster
height of the cell under each point (0 outside it); the scan takes the higher of the boxes and the raster.

Walls (2026-10-28): the course raster has its tall obstacles removed (a heightfield cannot leave the space under a
rail or a door header open), so walls, door jambs, posts and rails come in as static boxes instead (loco-manip-apparatus
``pipeline.walls``: ``build/hmap/cad_walls.json``, each tall CAD geom near the route as its oriented box). They collide
with the whole robot, so an arm can no longer pass through a door post. Not in the height scan.

Collision layers: the floor and the robot use bit 1 as before; props and the heightfield also carry bit 2 in their
conaffinity, so a geom with contype 2 only (the terrain foot boxes, assets.build_x2(foot_terrain=True)) collides with
them and with nothing else.
"""

from __future__ import annotations

import json
import os

import torch

SCAN_NX, SCAN_NY = 9, 7
SCAN_X0, SCAN_X, SCAN_Y = -0.2, 0.1, 0.1          # m: first row 0.2 m behind, 0.1 m apart, 0.6 m wide
SCAN_DIM = SCAN_NX * SCAN_NY
PARK_Z = -20.0                                    # m: where an unused slot sits
# Seen height = max over the map cell's footprint (ACP_SEEN_FOOTMAX=1; coordinator / user 2026-12-01, docs/FINDINGS.md "How the fine-tune
# fails at apparatus button 3": a 2 cm board 0.37 m high beside a station showed in the planner map in ~70 % of frames and in the tracker
# scan in 25-50 %, because heights were sampled at cell centres; the knee then hit it). Both maps are 10 cm grids, so a seen query
# (height(..., seen=True): the tracker scan, the planner / critic map) grows every box by SEEN_GROW = 5 cm in its horizontal axes (the
# box covers the point's 10 cm cell) and reads the route patch's "seen" copy (acp/route_seen.py: boxes grown the same, physics raster
# max-pooled over 3 x 3 cells). Non-seen queries (foot targets, ground under the feet, rewards) are unchanged. Off: identical to before.
SEEN_GROW = 0.05 if os.environ.get("ACP_SEEN_FOOTMAX", "0") == "1" else 0.0
TERRAIN_BIT = 2                                   # conaffinity bit of props and the heightfield (see the module doc)


def _grid(device):
    xs = SCAN_X0 + SCAN_X * torch.arange(SCAN_NX, device=device, dtype=torch.float32)
    ys = SCAN_Y * (torch.arange(SCAN_NY, device=device, dtype=torch.float32) - (SCAN_NY - 1) / 2)
    gx, gy = torch.meshgrid(xs, ys, indexing="ij")
    return torch.stack((gx.flatten(), gy.flatten()), -1)    # (63, 2)


PROP_SLOTS_MAX = int(__import__("os").environ.get("ACP_PROP_SLOTS_MAX", "512"))   # legacy per-size mocap slots above this: refuse


def box_quat(b: dict) -> list:
    """wxyz rotation of a props box: its "quat" when present (full rotation: pitch and roll of tilted solids), else its "yaw"
    (2026-11-30: stage-1 props stored only the yaw and flattened every tilted wedge, slope, stair stringer and street-front solid)."""
    if b.get("quat") is not None:
        q = [float(x) for x in b["quat"]]
        n = sum(x * x for x in q) ** 0.5
        return [x / n for x in q]
    y = float(b.get("yaw", 0.0))
    return [__import__("math").cos(y / 2), 0.0, 0.0, __import__("math").sin(y / 2)]


def quat_mat(q: torch.Tensor) -> torch.Tensor:
    """(..., 4) wxyz -> (..., 3, 3) rotation (columns = the box axes in the world)."""
    w, x, y, z = q.unbind(-1)
    return torch.stack((torch.stack((1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)), -1),
                        torch.stack((2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)), -1),
                        torch.stack((2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)), -1)), -2)


def box_top(b: dict) -> float:
    """Highest point of a props box (any rotation): centre z + sum_k |R[2, k]| * half_k."""
    w, x, y, z = box_quat(b)
    r2 = (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y))
    return float(b["center"][2]) + sum(abs(r) * float(h) for r, h in zip(r2, b["half"]))


def is_tilted(q, eps: float = 1e-8) -> bool:
    return q[1] * q[1] + q[2] * q[2] > eps


class Terrain:
    """Per-clip prop boxes (centre, half extents, full rotation), their physics slots, and the height scan.

    Storage (2026-11-30): per clip, K = the most boxes any clip has: boxes (C, K, 5) = centre xyz, heading yaw (atan2 of the box x
    axis; diagnostics only), present; bhalf (C, K, 3); quat (C, K, 4) wxyz; rot (C, K, 3, 3) only when some box is tilted (pitch or
    roll), else None and the height / depth queries take the yaw-only path (same numbers as before the change).
    Physics: legacy = one MuJoCo mocap box per distinct size (slot_half, slot_of), refused above PROP_SLOTS_MAX slots (the v5t
    reference set needs 12,962); world_slots=True = K static box geoms per world whose pose AND size the env writes at reset
    (world_boxes), like the stage-3 wall slots; no prop is ever dropped."""

    def __init__(self, names: list[str], props: dict | None, device, hmap: str = "", world_slots: bool = False):
        self.device = torch.device(device)
        self.raster = None
        if hmap:
            import numpy as np
            z = np.load(hmap)
            grid = np.nan_to_num(np.maximum(z["grid"], 0.0)).astype(np.float32)
            self.raster = dict(x0=float(z["x0"]), y0=float(z["y0"]), res=float(z["res"]), grid=grid,
                               t=torch.as_tensor(grid, device=self.device))
        props = props or {}
        C = len(names)
        self.K = K = max([len(props.get(n, [])) for n in names] + [0])
        Kc = max(K, 1)
        boxes = torch.zeros((C, Kc, 5)); boxes[..., 2] = PARK_Z
        bhalf = torch.full((C, Kc, 3), 0.01)
        quat = torch.zeros((C, Kc, 4)); quat[..., 0] = 1.0
        tilted = False
        for c, name in enumerate(names):
            for k, b in enumerate(props.get(name, [])):
                q = box_quat(b)
                tilted |= is_tilted(q)
                w, x, y, z = q
                boxes[c, k] = torch.tensor([*map(float, b["center"]), __import__("math").atan2(2 * (x * y + z * w), 1 - 2 * (y * y + z * z)), 1.0])
                bhalf[c, k] = torch.tensor([float(v) for v in b["half"]])
                quat[c, k] = torch.tensor(q)
        if not tilted:                                   # yaw-only data: the stored yaw is the box's own (exact old path)
            for c, name in enumerate(names):
                for k, b in enumerate(props.get(name, [])):
                    if b.get("quat") is None:
                        boxes[c, k, 3] = float(b.get("yaw", 0.0))
        self.boxes, self.bhalf, self.quat = boxes.to(self.device), bhalf.to(self.device), quat.to(self.device)
        self.tilted = tilted
        self.rot = quat_mat(self.quat) if tilted else None
        self.world_slots = bool(world_slots)
        self.slot_half, self.slot_of = [], None
        if not self.world_slots and K:
            sizes, need = [], {}                                      # distinct box sizes and how many of each
            for boxes_ in props.values():
                count = {}
                for b in boxes_:
                    key = tuple(round(float(x), 3) for x in b["half"])
                    if key not in need:
                        sizes.append(key); need[key] = 0
                    count[key] = count.get(key, 0) + 1
                for key, v in count.items():
                    need[key] = max(need[key], v)
            S = sum(need.values())
            if S > PROP_SLOTS_MAX:
                raise RuntimeError(f"props need {S} per-size mocap slots (> ACP_PROP_SLOTS_MAX {PROP_SLOTS_MAX}; {len(sizes)} sizes, at "
                                   f"most {K} boxes per clip): set \"prop_world_slots\": true in the data cfg (K = {K} per-world slots) "
                                   "instead of dropping props")
            self.slot_half = [k for k in sizes for _ in range(need[k])]
            slot_of = torch.full((C, Kc), -1, dtype=torch.long)
            for c, name in enumerate(names):
                used = set()
                for kk, b in enumerate(props.get(name, [])):
                    key = tuple(round(float(x), 3) for x in b["half"])
                    s = next(i for i, k in enumerate(self.slot_half) if k == key and i not in used)
                    used.add(s); slot_of[c, kk] = s
            self.slot_of = slot_of.to(self.device)
        self.grid = _grid(self.device)
        self.patch = None                                # per-route seen maps (set_route_seen; cfg "route_seen_maps"), None = off

    def set_route_seen(self, flat: torch.Tensor, off, i0, j0, nx, ny, patch_of, grid: tuple, flat_seen: torch.Tensor | None = None):
        """Per-route seen maps (2026-12-01, user: "make sure such discrepancies don't creep up into training or evals"): patch p covers
        global cells i0[p] <= i < i0[p] + nx[p], j0[p] <= j < j0[p] + ny[p] of the grid (x0, y0, res) and is stored row-major in the
        flat tensor at off[p]; patch_of (C,) = each clip's patch, -1 = none. height() then reads a clip's patch instead of the global
        raster inside it (acp/route_seen.py builds them from the physics raster + the route's walls + its boxes)."""
        d = self.device
        L = lambda v: torch.as_tensor(v, dtype=torch.long, device=d)
        self.patch = dict(flat=flat.to(d), off=L(off), i0=L(i0), j0=L(j0), nx=L(nx), ny=L(ny), of=L(patch_of),
                          x0=float(grid[0]), y0=float(grid[1]), res=float(grid[2]))
        if flat_seen is not None:                        # ACP_SEEN_FOOTMAX: the footprint-max copy read by seen queries
            self.patch["flat_seen"] = flat_seen.to(d)

    def cell(self, i: torch.Tensor, j: torch.Tensor, clip: torch.Tensor, seen: bool = False) -> torch.Tensor:
        """(B, N) raster value at global cells (i, j) (B, N) for clips `clip` (B,): the clip's route patch inside it, else the global
        raster, 0 outside both. One gather each, no box loop."""
        out = torch.zeros(i.shape, device=self.device)
        r = self.raster
        if r is not None:
            nx, ny = r["t"].shape
            ok = (i >= 0) & (i < nx) & (j >= 0) & (j < ny)
            hr = r["t"][i.clamp(0, nx - 1), j.clamp(0, ny - 1)]
            out = torch.where(ok, hr, out)
        P = self.patch
        if P is not None:
            p = P["of"][clip]                                             # (B,)
            pc = p.clamp(min=0)
            di, dj = i - P["i0"][pc][:, None], j - P["j0"][pc][:, None]
            pnx, pny = P["nx"][pc][:, None], P["ny"][pc][:, None]
            ins = (p >= 0)[:, None] & (di >= 0) & (di < pnx) & (dj >= 0) & (dj < pny)
            idx = P["off"][pc][:, None] + di.clamp(min=0) * pny + dj.clamp(min=0)
            fl = P["flat_seen"] if seen and "flat_seen" in P else P["flat"]
            hp = fl[torch.where(ins, idx, torch.zeros_like(idx))].float()
            out = torch.where(ins, hp, out)
        return out

    @staticmethod
    def load(names: list[str], paths: str, device, hmap: str = "", world_slots: bool = False) -> "Terrain":
        """Props from one sidecar or several (comma-separated), merged by clip name; optional course raster."""
        props = {}
        for path in filter(None, paths.split(",")):
            props.update(json.load(open(path)))
        return Terrain(names, props or None, device, hmap, world_slots)

    @property
    def num_slots(self) -> int:
        """legacy per-size mocap slots (0 in world-slot mode)"""
        return len(self.slot_half)

    def mocap(self, clip: torch.Tensor):
        """(n, S, 3) positions and (n, S, 4) wxyz quaternions of each legacy slot's box for clips `clip` (full rotation)."""
        S, n = self.num_slots, clip.shape[0]
        so = self.slot_of[clip]                                           # (n, K), -1 = no box
        idx = torch.where(so >= 0, so, torch.full_like(so, S))            # absent -> a spare column S, cut below
        pos = torch.zeros(n, S + 1, 3, device=self.device); pos[..., 2] = PARK_Z
        q = torch.zeros(n, S + 1, 4, device=self.device); q[..., 0] = 1.0
        pos.scatter_(1, idx[..., None].expand(-1, -1, 3), self.boxes[clip][..., :3])
        q.scatter_(1, idx[..., None].expand(-1, -1, 4), self.quat[clip])
        return pos[:, :S], q[:, :S]

    def world_boxes(self, clip: torch.Tensor) -> torch.Tensor:
        """(n, K, 10): centre, half extents, quat wxyz of every box of clips `clip` (absent: a 2 cm box at PARK_Z) for the
        per-world slots."""
        return torch.cat((self.boxes[clip][..., :3], self.bhalf[clip], self.quat[clip]), -1)

    def height(self, wx: torch.Tensor, wy: torch.Tensor, clip: torch.Tensor, with_raster: bool = True, seen: bool = False,
               grow: float | None = None) -> torch.Tensor:
        """(B, N) ground height at world points (wx, wy) (B, N) for clips `clip` (B,): the highest box top or raster
        cell under each point (the floor is 0); a tilted box's top is where the vertical line leaves it. Row chunks keep the
        (B, K, N) temporaries ~<= 0.5 GB each: one call on the 65k imagined states x 187 planner points spiked 38.5 GB and
        spilled the 32 GB card into system RAM.
        seen=True: a map query (ACP_SEEN_FOOTMAX: max over the 10 cm cell, see SEEN_GROW); grow: explicit box growth (m, route_seen)."""
        g = float(grow) if grow is not None else (SEEN_GROW if seen else 0.0)
        step = max(1, (2**27 if self.rot is None else 2**25) // max(1, self.boxes.shape[1] * wx.shape[1]))
        if wx.shape[0] > step:
            return torch.cat([self._height(wx[i:i + step], wy[i:i + step], clip[i:i + step], with_raster, seen, g)
                              for i in range(0, wx.shape[0], step)])
        return self._height(wx, wy, clip, with_raster, seen, g)

    def _height(self, wx: torch.Tensor, wy: torch.Tensor, clip: torch.Tensor, with_raster: bool = True, seen: bool = False,
                g: float = 0.0) -> torch.Tensor:
        b = self.boxes[clip]                                              # (B, K, 5)
        h = self.bhalf[clip]                                              # (B, K, 3)
        dx = wx[:, None, :] - b[..., 0:1]                                 # (B, K, N)
        dy = wy[:, None, :] - b[..., 1:2]
        hx, hy, hz = h[..., 0:1], h[..., 1:2], h[..., 2:3]
        if self.rot is None:
            cy, sy = torch.cos(b[..., 3]), torch.sin(b[..., 3])
            u = cy[..., None] * dx + sy[..., None] * dy
            v = -sy[..., None] * dx + cy[..., None] * dy
            inside = ((u.abs() <= hx + g) & (v.abs() <= hy + g) if g else (u.abs() <= hx) & (v.abs() <= hy)) & (b[..., 4:5] > 0)
            top = torch.where(inside, b[..., 2:3] + hz, torch.zeros_like(u)).amax(1)    # (B, N); floor 0
        else:
            # vertical line (x, y, t): box-frame point a + t d, a = R^T (dx, dy, -cz), d = R^T e_z = row 2 of R; slab test per axis
            R = self.rot[clip]                                            # (B, K, 3, 3)
            BIG = 1e6
            lo = torch.full_like(dx, -BIG); hi = torch.full_like(dx, BIG)
            for k in range(3):
                ak = R[..., 0, k, None] * dx + R[..., 1, k, None] * dy - R[..., 2, k, None] * b[..., 2:3]
                dk = R[..., 2, k, None].expand_as(ak)
                hk = h[..., k:k + 1]
                if g:                                                     # seen: grow the axis by g times its horizontal share squared
                    hk = hk + g * (1.0 - R[..., 2, k, None] ** 2).clamp(min=0.0)   # (an upright axis barely grows: no taller top)
                par = dk.abs() < 1e-6
                dsafe = torch.where(par, torch.ones_like(dk), dk)
                t1, t2 = (-hk - ak) / dsafe, (hk - ak) / dsafe
                inl = ak.abs() <= hk
                lo = torch.maximum(lo, torch.where(par, torch.where(inl, -BIG, BIG), torch.minimum(t1, t2)))
                hi = torch.minimum(hi, torch.where(par, torch.where(inl, BIG, -BIG), torch.maximum(t1, t2)))
            inside = (lo <= hi) & (b[..., 4:5] > 0)
            top = torch.where(inside, hi, torch.zeros_like(hi)).amax(1)
        if with_raster and self.patch is not None:                       # per-route seen maps: patch inside, global raster outside
            P = self.patch
            i = torch.round((wx - P["x0"]) / P["res"]).long()
            j = torch.round((wy - P["y0"]) / P["res"]).long()
            return torch.maximum(top, self.cell(i, j, clip, seen))
        if with_raster and self.raster is not None:
            r = self.raster
            i = torch.round((wx - r["x0"]) / r["res"]).long()
            j = torch.round((wy - r["y0"]) / r["res"]).long()
            nx, ny = r["t"].shape
            ok = (i >= 0) & (i < nx) & (j >= 0) & (j < ny)
            hr = r["t"][i.clamp(0, nx - 1), j.clamp(0, ny - 1)]
            top = torch.maximum(top, torch.where(ok, hr, torch.zeros_like(hr)))
        return top

    def penetration(self, pts: torch.Tensor, clip: torch.Tensor, margin: float = 0.0) -> torch.Tensor:
        """(B, N) depth of world points pts (B, N, 3) inside the deepest prop box of clips `clip` (B,) (0 outside every
        box): distance to the box's nearest face (box frame, full rotation). Differentiable in pts (edge-penetration reward).
        Boxes only, not the raster. margin: the points are spheres of this radius (depth + margin, 0 when the sphere is clear)."""
        # the deepest box per point without autograd, then its depth recomputed with gradient: same value and gradient
        # as amax over all boxes, but autograd keeps (B, N) instead of (B, K, N) tensors (stage-2 box slots x 65k
        # imagined states x 18 foot points held ~5 GB through the backward pass)
        b_all, h_all = self.boxes[clip], self.bhalf[clip]
        R_all = self.rot[clip] if self.rot is not None else None
        with torch.no_grad():
            k = self._box_depth(pts.detach(), b_all[:, :, None, :], h_all[:, :, None, :],
                                None if R_all is None else R_all[:, :, None]).argmax(1)
        b = b_all.gather(1, k[..., None].expand(-1, -1, 5))               # (B, N, 5): each point's deepest box
        h = h_all.gather(1, k[..., None].expand(-1, -1, 3))
        R = None if R_all is None else R_all.gather(1, k[..., None, None].expand(-1, -1, 3, 3))
        return torch.relu(self._box_depth(pts, b, h, R) + margin)

    @staticmethod
    def _box_depth(pts, b, h, R=None):
        """Signed depth of points pts (B, N, 3) in boxes b (..., 5) with half sizes h (..., 3) and rotations R (..., 3, 3) (None:
        yaw b[..., 3] only), broadcast over a box axis if b has one (B, K, 1, 5); -1 for parked (absent) boxes."""
        p = pts[:, None] if b.dim() == 4 else pts
        dx, dy, dz = p[..., 0] - b[..., 0], p[..., 1] - b[..., 1], p[..., 2] - b[..., 2]
        if R is None:
            cy, sy = torch.cos(b[..., 3]), torch.sin(b[..., 3])
            u = cy * dx + sy * dy
            v = -sy * dx + cy * dy
            w = dz
        else:
            u = R[..., 0, 0] * dx + R[..., 1, 0] * dy + R[..., 2, 0] * dz
            v = R[..., 0, 1] * dx + R[..., 1, 1] * dy + R[..., 2, 1] * dz
            w = R[..., 0, 2] * dx + R[..., 1, 2] * dy + R[..., 2, 2] * dz
        d = torch.minimum(torch.minimum(h[..., 0] - u.abs(), h[..., 1] - v.abs()), h[..., 2] - w.abs())
        return torch.where(b[..., 4] > 0, d, torch.full_like(d, -1.0))

    def scan(self, p: torch.Tensor, R: torch.Tensor, clip: torch.Tensor) -> torch.Tensor:
        """(..., 63) height of the ground under each scan point minus the root height, for roots p (..., 3) with
        rotations R (..., 3, 3) tracking clips `clip` (...). Detached."""
        lead = p.shape[:-1]
        p, R, clip = p.detach().reshape(-1, 3), R.detach().reshape(-1, 3, 3), clip.reshape(-1)
        heading = torch.atan2(R[:, 1, 0], R[:, 0, 0])
        c, s = torch.cos(heading), torch.sin(heading)
        gx, gy = self.grid[:, 0], self.grid[:, 1]
        wx = p[:, :1] + c[:, None] * gx - s[:, None] * gy                 # (B, 63) world points
        wy = p[:, 1:2] + s[:, None] * gx + c[:, None] * gy
        return (self.height(wx, wy, clip, seen=True) - p[:, 2:3]).reshape(*lead, SCAN_DIM)


def contact_params():
    """(solref, priority) of the floor and every solid obstacle geom (config/sim_realism.yaml contact; user 2026-11-30 late: boxes get
    "the same as the floor"). The floor is the height field: ACP_HF_FIX=1 gives it solref [0.01, 1] + priority 1 (add_hfield), else
    MuJoCo's default [0.02, 1] / 0. ACP_BOX_SOLREF=<timeconst> (the 2026-11-30 night experiment) still overrides the boxes; unset, boxes
    follow the floor (was: MuJoCo's default 0.02 on boxes, feet sank 1.0-1.2 cm into them at heel strike: state/acp.md 'v5u re-harvest')."""
    import os
    floor = ([0.01, 1.0], 1) if os.environ.get("ACP_HF_FIX", "0") == "1" else ([0.02, 1.0], 0)
    v = os.environ.get("ACP_BOX_SOLREF", "")
    box = ([float(v), 1.0], 1) if v else floor
    return floor, box


def box_contact(g):
    """a solid obstacle geom (walls, wall slots, prop slots, per-world prop slots) to contact_params() box contact (= the floor's)"""
    _, (solref, prio) = contact_params()
    g.solref = list(solref)
    g.priority = prio
    return g


def add_world_slots(spec, K: int, prefix: str = "pslot"):
    """K static box geoms on the world body whose pose and size the env writes per world at reset (geom_pos / quat / size are
    per-world arrays in MuJoCo Warp; the env also writes geom_xpos / xmat, see acp/env.py). Collide like the props."""
    import mujoco
    for i in range(int(K)):
        g = spec.worldbody.add_geom(name=f"{prefix}_{i}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.01, 0.01, 0.01],
                                    pos=[0.0, 0.0, -50.0 - i], quat=[0.7071068, 0.0, 0.0, 0.7071068], rgba=[0.76, 0.6, 0.42, 1.0])
        # a non-identity quat at compile: MuJoCo marks a geom whose quat equals its body's as geom_sameframe and then ignores a
        # geom_quat written later (found by acp/terrain_quat_test.py: the 20 deg box came out flat in mj_ray)
        g.conaffinity = 1 | TERRAIN_BIT
        box_contact(g)
    return spec


def add_slots(spec, slot_half, park_z: float = PARK_Z):
    """One mocap body with a box geom per slot (collides with everything, like the floor, and with the terrain foot
    boxes)."""
    import mujoco
    for i, half in enumerate(slot_half):
        body = spec.worldbody.add_body(name=f"prop_slot_{i}", mocap=True, pos=[0.0, 0.0, park_z])
        g = body.add_geom(name=f"prop_slot_{i}", type=mujoco.mjtGeom.mjGEOM_BOX, size=list(half),
                          rgba=[0.76, 0.6, 0.42, 1.0])
        g.conaffinity = 1 | TERRAIN_BIT
        box_contact(g)
    return spec


def load_walls(path: str) -> list:
    """Wall boxes (center, half, quat wxyz) from a loco-manip-apparatus walls JSON; [] for ""."""
    return json.load(open(path))["boxes"] if path else []


def add_walls(spec, boxes: list):
    """Static boxes on the world body (collide with everything, like the floor, and with the terrain foot boxes)."""
    import mujoco
    for i, b in enumerate(boxes):
        g = spec.worldbody.add_geom(name=f"wall_{i}", type=mujoco.mjtGeom.mjGEOM_BOX, size=b["half"], pos=b["center"],
                                    quat=b["quat"], rgba=[0.7, 0.62, 0.5, 1.0])
        g.conaffinity = 1 | TERRAIN_BIT
        box_contact(g)
    return spec


HF_CHUNK = int(__import__("os").environ.get("ACP_HF_CHUNK", "400"))   # vertices per side of one heightfield geom (ACP agent 2026-11-12, see add_hfield)


def add_hfield(spec, raster: dict, base: float = 0.05):
    """The course raster as static heightfield geoms (cell centres on the raster's points).
    Chunked (ACP agent 2026-11-12, state/acp.md 17c): MuJoCo Warp mis-collides on one 2,260 x 1,819 field (a foot dropped on a
    flat 1.66 m platform got a 9 m deep contact and was thrown 240 m; MuJoCo C and any crop up to 681 x 763 are correct), so the
    raster is split into pieces of at most HF_CHUNK vertices per side that share their border vertices (same surface). A raster
    that fits in one piece gives one geom named "course", as before.
    ACP_HF_FIX=1 (fixes A + B of state/acp.md 16y, measured with tools/drop_test.py): the field collides only with conaffinity
    bit 1 (sole spheres and other robot geoms; the terrain foot boxes no longer sink into it, they still meet props), and its
    contact is stiffer (solref 0.01 s, priority 1; 0.005 clamps to 2 dt). Default 0 keeps the running stage-2 physics."""
    import os
    import mujoco
    import numpy as np
    fix = os.environ.get("ACP_HF_FIX", "0") == "1"
    grid = raster["grid"]
    NX, NY = grid.shape
    res = raster["res"]
    step = HF_CHUNK - 1
    xs = list(range(0, max(NX - 1, 1), step))
    ys = list(range(0, max(NY - 1, 1), step))
    one = len(xs) == 1 and len(ys) == 1
    for i0 in xs:
        for j0 in ys:
            sub = grid[i0:min(i0 + HF_CHUNK, NX), j0:min(j0 + HF_CHUNK, NY)]
            nx, ny = sub.shape
            if nx < 2 or ny < 2:
                continue
            name = "course" if one else f"course_{i0}_{j0}"
            top = max(float(sub.max()), 1e-3)
            hf = spec.add_hfield(name=name, nrow=ny, ncol=nx, size=[(nx - 1) * res / 2, (ny - 1) * res / 2, top, base])
            hf.userdata = (sub.T / top).astype(np.float32).ravel().tolist()        # rows along y, columns along x
            g = spec.worldbody.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname=name,
                                        pos=[raster["x0"] + (i0 + (nx - 1) / 2) * res, raster["y0"] + (j0 + (ny - 1) / 2) * res, 0.0],
                                        rgba=[0.55, 0.5, 0.45, 1.0])
            g.conaffinity = 1 if fix else (1 | TERRAIN_BIT)
            if fix:
                (g.solref, g.priority) = (list(contact_params()[0][0]), contact_params()[0][1])
    return spec
