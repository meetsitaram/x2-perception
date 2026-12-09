"""CPU checks of the full-rotation props (2026-11-30; stage-1 props kept only the yaw and flattened tilted wedges, slopes, stair
stringers and street-front solids). A 20 deg pitched box must keep its tilt after loading: in the physics geom pose (legacy mocap slot
and per-world slot, checked against MuJoCo by a vertical ray onto the compiled geom), in the height query and in the penetration
depth. Old yaw-only files give the same numbers as before; a legacy slot overflow refuses instead of dropping props.
    python -m acp.terrain_quat_test"""
import math

import torch

from gear_sonic.supermimic import terrain as T

th = math.radians(20.0)
q_pitch = [math.cos(th / 2), 0.0, math.sin(th / 2), 0.0]                  # +20 deg about y
C0, H0 = [0.0, 0.0, 0.1], [0.5, 0.4, 0.05]
props = {"a": [dict(center=C0, half=H0, yaw=0.0, quat=q_pitch)],             # yaw kept for old readers; quat wins
         "b": [dict(center=[2.0, 0.0, 0.15], half=[0.3, 0.3, 0.15], yaw=0.7)]}  # old file format: yaw only
names = ["a", "b", "c"]


def top_analytic(x):
    """top face of the pitched box over (x, 0): n . (p - c) = hz with n = R e_z = (sin th, 0, cos th)"""
    return C0[2] + (H0[2] - x * math.sin(th)) / math.cos(th)


for world in (False, True):
    t = T.Terrain(names, props, "cpu", world_slots=world)
    assert t.tilted and t.K == 1
    # (1) geom pose keeps the tilt
    q = t.world_boxes(torch.tensor([0]))[0, 0, 6:10] if world else t.mocap(torch.tensor([0]))[1][0, 0]
    assert torch.allclose(q, torch.tensor(q_pitch), atol=1e-6), q
    if not world:
        pos, qq = t.mocap(torch.tensor([1]))                               # clip b: its box in its own slot, yaw 0.7, others parked
        s = int(t.slot_of[1, 0])
        assert abs(float(pos[0, s, 0]) - 2.0) < 1e-6 and abs(2 * math.atan2(float(qq[0, s, 3]), float(qq[0, s, 0])) - 0.7) < 1e-6
        assert all(float(pos[0, j, 2]) == T.PARK_Z for j in range(t.num_slots) if j != s)
    # (2) height query: the tilted top, not the flat one (cz + hz = 0.15)
    xs = torch.tensor([[-0.3, 0.0, 0.2, 0.4]])
    h = t.height(xs, torch.zeros_like(xs), torch.tensor([0]))[0]
    ref = torch.tensor([top_analytic(float(x)) for x in xs[0]])
    assert torch.allclose(h, ref, atol=1e-5), (h, ref)
    assert float(h[3]) < 0.08 and float(h[0]) > 0.2, h                   # 20 deg: the far end is low, the near end high
    # beyond the tilted footprint (x = 0.5 / cos th + margin) nothing; inside the yaw-only footprint, the yaw-only box b
    hb = t.height(torch.tensor([[2.1, 0.56]]), torch.tensor([[0.0, 0.0]]), torch.tensor([1]))[0]
    assert abs(float(hb[0]) - 0.3) < 1e-6 and float(hb[1]) == 0.0, hb
    # (3) penetration in the box frame: a point 1 cm under the tilted top at x = 0.4 is inside; 1 cm above it is outside
    x0 = 0.4
    p_in = torch.tensor([[[x0, 0.0, top_analytic(x0) - 0.01]]]); p_out = torch.tensor([[[x0, 0.0, top_analytic(x0) + 0.01]]])
    d_in = float(t.penetration(p_in, torch.tensor([0]))[0, 0]); d_out = float(t.penetration(p_out, torch.tensor([0]))[0, 0])
    assert abs(d_in - 0.01 * math.cos(th)) < 1e-4 and d_out == 0.0, (d_in, d_out)

# (4) MuJoCo: the compiled per-world slot geom with the loaded pose; a vertical ray hits the same top as the height query
import mujoco
import numpy as np
t = T.Terrain(names, props, "cpu", world_slots=True)
spec = mujoco.MjSpec()
T.add_world_slots(spec, t.K)
m = spec.compile(); d = mujoco.MjData(m)
Wb = t.world_boxes(torch.tensor([0]))[0, 0].numpy().astype(float)
m.geom_pos[0], m.geom_size[0], m.geom_quat[0] = Wb[:3], Wb[3:6], Wb[6:10]
mujoco.mj_forward(m, d)
for x in (-0.3, 0.0, 0.2, 0.4):
    gid = np.zeros(1, np.int32)
    dist = mujoco.mj_ray(m, d, np.array([x, 0.0, 2.0]), np.array([0.0, 0.0, -1.0]), None, 1, -1, gid)
    hq = float(t.height(torch.tensor([[x]]), torch.tensor([[0.0]]), torch.tensor([0]))[0, 0])
    assert gid[0] == 0 and abs((2.0 - dist) - hq) < 1e-5, (x, 2.0 - dist, hq)

# (5) old yaw-only file: same numbers as the yaw path before the change (top cz + hz inside the yawed footprint)
t_old = T.Terrain(["b"], {"b": props["b"]}, "cpu")
assert not t_old.tilted and t_old.rot is None and abs(float(t_old.boxes[0, 0, 3]) - 0.7) < 1e-6
g = torch.Generator().manual_seed(0)
px, py = 2.0 + (torch.rand(1, 500, generator=g) - 0.5), (torch.rand(1, 500, generator=g) - 0.5)
u = math.cos(0.7) * (px - 2.0) + math.sin(0.7) * py; v = -math.sin(0.7) * (px - 2.0) + math.cos(0.7) * py
ref = torch.where((u.abs() <= 0.3) & (v.abs() <= 0.3), torch.full_like(px, 0.3), torch.zeros_like(px))
assert torch.equal(t_old.height(px, py, torch.tensor([0])), ref)
# the general (tilted) path agrees with the yaw path on yaw-only boxes
t_mix = T.Terrain(["b", "a"], {"b": props["b"], "a": props["a"]}, "cpu")
assert torch.allclose(t_mix.height(px, py, torch.tensor([0])), ref, atol=1e-6)

# (6) box_top and a legacy slot overflow
assert abs(T.box_top(props["a"][0]) - (C0[2] + H0[0] * math.sin(th) + H0[2] * math.cos(th))) < 1e-9
many = {f"k{i}": [dict(center=[0, 0, 0], half=[0.1 + i * 1e-2, 0.1, 0.1], yaw=0.0)] for i in range(T.PROP_SLOTS_MAX + 1)}
try:
    T.Terrain(list(many), many, "cpu"); raise AssertionError("overflow not refused")
except RuntimeError as e:
    assert "prop_world_slots" in str(e)
assert T.Terrain(list(many), many, "cpu", world_slots=True).K == 1
print("terrain_quat_test: all checks pass (20 deg pitched box: mocap / world-slot pose, MuJoCo ray, height, penetration; yaw-only "
      "files unchanged; overflow refused)")
