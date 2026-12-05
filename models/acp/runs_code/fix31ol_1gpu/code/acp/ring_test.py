"""fix31r padded-ring geometry test (2026-12-02; CPU MuJoCo C, no GPU). Run from the code folder:
    ACP_RING_PAD=1 PYTHONPATH=CODE python -m acp.ring_test
A foot body (free joint, ankle_roll_link frame, sole's lowest point z -0.073) carrying the ring spheres of assets.ring_geometry()
(contype 2, conaffinity 0 as in training) is placed level on a surface; obstacles are boxes with conaffinity 3 (as training's
props / wall slots after sim_realism.apply_contact_spec), the floor a plane with conaffinity 1 (as the physics raster). Counts ring
contacts (penetration). Also: assets.build_x2 builds the padded spheres, sim_realism.check_contact_model accepts them, and with the
pad off the same 1 cm toe gap gives no contact (true ring = outline). Last line "ALL PASS" or "FAILED n: [...]"."""
from __future__ import annotations

import os
import sys

import mujoco
import numpy as np

FAILS = []


def check(name, ok, info=""):
    print(("ok   " if ok else "FAIL ") + name + (f"  {info}" if info != "" else ""), flush=True)
    if not ok:
        FAILS.append(name)


def scene(r, ring, boxes, foot_xyz, yaw=0.0):
    """boxes: list of (centre xyz, half xyz). foot_xyz: ankle frame origin. Returns (n ring contacts, max penetration m)."""
    q = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    geo = "".join(f'<geom name="b{i}" type="box" pos="{c[0]} {c[1]} {c[2]}" size="{h[0]} {h[1]} {h[2]}" contype="0" conaffinity="3"/>'
                  for i, (c, h) in enumerate(boxes))
    rs = "".join(f'<geom name="ring_{lab}_{i}" type="sphere" size="{r}" pos="{x} {y} {z}" contype="2" conaffinity="0" mass="0"/>'
                 for i, (lab, x, y, z) in enumerate(ring))
    xml = (f'<mujoco><option gravity="0 0 0"/><worldbody><geom name="floor" type="plane" size="20 20 .1" contype="1" conaffinity="1"/>{geo}'
           f'<body name="foot" pos="{foot_xyz[0]} {foot_xyz[1]} {foot_xyz[2]}" quat="{q[0]} {q[1]} {q[2]} {q[3]}"><freejoint/>'
           f'<geom name="core" type="sphere" size="0.01" pos="0 0 0.05" contype="0" conaffinity="0" mass="1"/>{rs}</body></worldbody></mujoco>')
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    n, pen = 0, 0.0
    for k in range(d.ncon):
        c = d.contact[k]
        names = (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, c.geom1) or "", mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, c.geom2) or "")
        if any(s.startswith("ring_") for s in names) and c.dist < 0:
            n += 1; pen = max(pen, -c.dist)
    return n, pen


def main():
    from gear_sonic.supermimic import assets as AS
    pad = AS.ring_pad_on()
    check("ACP_RING_PAD=1 in this test", pad)
    r, ring = AS.ring_geometry()
    r0, ring0 = AS.FOOT_RING_R, AS.FOOT_RING
    toe = max(x for _, x, _, _ in ring); heel = min(x for _, x, _, _ in ring); side = max(abs(y) for _, _, y, _ in ring)
    zc = ring[0][3]
    check("padded geometry: r 0.020, toe / heel / side centres on the outline, centre 3.0 cm above the sole",
          abs(r - 0.02) < 1e-9 and abs(toe - 0.148) < 1e-9 and abs(heel + 0.072) < 1e-9 and abs(side - 0.065) < 1e-9 and abs(zc + 0.043) < 1e-9,
          dict(r=r, toe=toe, heel=heel, side=side, z=zc))
    check("reach 2 cm beyond the outline, bottom 1.0 cm above the sole", abs(toe + r - 0.168) < 1e-9 and abs(zc - r + 0.063) < 1e-9)
    check("10 spheres, labels toe 3 / heel 3 / side 4", [l for l, *_ in ring] == ["toe"] * 3 + ["heel"] * 3 + ["side"] * 4)
    SOLE = 0.073                                                   # ankle origin above the surface when the sole is on it
    beam_h = 0.089
    beam = lambda x0, top=beam_h, L=1.6: ((x0 + beam_h / 2, 0.0, top / 2), (beam_h / 2, L / 2, top / 2))   # 4x4 across x at x0..x0+0.089
    # flat on the floor (plane) and on a floor box (a prop platform): no ring contact
    check("flat on the floor plane: 0 ring contacts", scene(r, ring, [], (0, 0, SOLE))[0] == 0)
    check("flat on a big floor box (prop platform 5 cm): 0", scene(r, ring, [((0, 0, 0.025), (2, 2, 0.025))], (0, 0, 0.05 + SOLE))[0] == 0)
    # 4x4 face ahead: toe outline at x 0.148 + ankle x; face at x0
    for gap, want in ((0.01, True), (0.019, True), (0.025, False), (0.03, False)):
        x0 = 0.148 + gap
        n, pen = scene(r, ring, [beam(x0)], (0, 0, SOLE))
        check(f"toe {gap * 100:.1f} cm from a 4x4 face: {'contact' if want else 'none'}", (n > 0) == want, dict(n=n, pen=round(pen, 4)))
    n, _ = scene(r0, ring0, [beam(0.158)], (0, 0, SOLE))
    check("true ring (pad off), toe 1 cm from the face: none (true ring = outline)", n == 0, n)
    # riser ahead (30 cm tread, 9.9 cm riser): toe 1 cm / 2.5 cm
    step = lambda x0, top: ((x0 + 0.15, 0.0, top / 2), (0.15, 0.45, top / 2))
    for gap, want in ((0.01, True), (0.025, False)):
        n, _ = scene(r, ring, [step(0.0, 0.099), step(0.30, 0.198)], (0.30 - 0.148 - gap, 0, 0.099 + SOLE))
        check(f"stairs up: toe {gap * 100:.1f} cm from the next riser: {'contact' if want else 'none'}", (n > 0) == want, n)
    # foot flat and centred on a 30 cm tread (4 cm from the riser ahead and from the nosing edge behind)
    n, _ = scene(r, ring, [step(0.0, 0.099), step(0.30, 0.198)], (0.15 - 0.038, 0, 0.099 + SOLE))
    check("flat, centred on a 30 cm tread (toe 4 cm from the riser): 0", n == 0, n)
    # heel 1.5 cm from a riser behind (stairs down: the riser behind rises to the tread above)
    n, _ = scene(r, ring, [step(-0.30, 0.198), step(0.0, 0.099)], (0.072 + 0.015, 0, 0.099 + SOLE))
    check("heel 1.5 cm from a riser behind: contact", n > 0, n)
    # side 1 cm from a 4x4 parallel to the foot (beam along x at y = 0.065 + 0.01 .. + 0.089)
    n, _ = scene(r, ring, [((0.0, 0.075 + beam_h / 2, beam_h / 2), (0.8, beam_h / 2, beam_h / 2))], (0, 0, SOLE))
    check("side 1 cm from a parallel 4x4: contact", n > 0, n)
    n, _ = scene(r, ring, [((0.0, 0.09 + beam_h / 2, beam_h / 2), (0.8, beam_h / 2, beam_h / 2))], (0, 0, SOLE))
    check("side 2.5 cm from a parallel 4x4: none", n == 0, n)
    # foot on a 4x4 top: across the beam (centred) and along it
    n1, _ = scene(r, ring, [beam(-beam_h / 2)], (-0.038, 0, beam_h + SOLE))
    n2, _ = scene(r, ring, [((0.0, 0.0, beam_h / 2), (0.8, beam_h / 2, beam_h / 2))], (0, 0, beam_h + SOLE))
    check("flat on a 4x4 top, across (toe and heel overhang): 0", n1 == 0, n1)
    check("flat on a 4x4 top, along (sides overhang): 0", n2 == 0, n2)
    # nosed stair: tread 0.31 m, riser 0.16 m, 3 cm nosing (2.5 cm thick slab) overhanging the tread below; foot toe 2.5 cm from the
    # riser face (under the nosing), the nosing bottom 13.5 cm above the tread vs the ring top 5 cm
    nose = ((0.31 - 0.015, 0.0, 0.32 - 0.0125), (0.015, 0.45, 0.0125))
    n, _ = scene(r, ring, [((0.155, 0.0, 0.08), (0.155, 0.45, 0.08)), ((0.31 + 0.15, 0.0, 0.16), (0.15, 0.45, 0.16)), nose], (0.31 - 0.148 - 0.025, 0, 0.16 + SOLE))
    check("nosed-stair tread, toe 2.5 cm from the riser under the nosing: 0", n == 0, n)
    # fix31m split (metrics = true foot): a padded contact is a TRUE contact only when its distance <= -(pad beyond) + 2 mm
    thr = -(toe + r - 0.148) + 0.002
    def dists(gap):
        q = [np.cos(0), 0, 0, 0]
        xml_boxes = [beam(0.148 + gap)]
        geo = "".join(f'<geom type="box" pos="{c[0]} {c[1]} {c[2]}" size="{h[0]} {h[1]} {h[2]}" contype="0" conaffinity="3"/>' for c, h in xml_boxes)
        rs = "".join(f'<geom name="ring_{lab}_{i}" type="sphere" size="{r}" pos="{x} {y} {z}" contype="2" conaffinity="0" mass="0"/>'
                     for i, (lab, x, y, z) in enumerate(ring))
        m_ = mujoco.MjModel.from_xml_string(f'<mujoco><worldbody>{geo}<body pos="0 0 {SOLE}"><freejoint/><geom type="sphere" size="0.01" pos="0 0 0.05" contype="0" conaffinity="0" mass="1"/>{rs}</body></worldbody></mujoco>')
        d_ = mujoco.MjData(m_); mujoco.mj_forward(m_, d_)
        return [float(d_.contact[k].dist) for k in range(d_.ncon)]
    d1 = dists(0.01)
    check("toe 1 cm from a face: padded contact (reward / grade fire) but no TRUE contact (metric: toe 1 cm, no contact)",
          len(d1) > 0 and all(x > thr for x in d1), dict(dist=[round(x, 4) for x in d1], thr=round(thr, 4)))
    d0 = dists(-0.001)
    check("toe outline 1 mm into the face: TRUE contact (metric counts a real contact)", any(x <= thr for x in d0), [round(x, 4) for x in d0])
    d25 = dists(0.025)
    check("toe 2.5 cm from a face: no contact at all", len(d25) == 0, d25)
    # the build: assets.build_x2 with the ring makes the padded spheres; check_contact_model accepts them
    try:
        x2 = AS.build_x2(foot_terrain=True, foot_ring=True)
        m = x2.model if hasattr(x2, "model") else x2.mj_model
        bad = []
        for side_ in ("left", "right"):
            for i, (lab, x, y, z) in enumerate(ring):
                gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"{side_}_ring_{lab}_{i}")
                if gid < 0 or abs(m.geom_size[gid][0] - r) > 1e-9 or np.abs(m.geom_pos[gid] - [x, y, z]).max() > 1e-9 or \
                        int(m.geom_contype[gid]) != 2 or int(m.geom_conaffinity[gid]) != 0 or float(m.geom_rbound[gid]) > r + 1e-9:
                    bad.append(f"{side_}_ring_{lab}_{i}")
        check("build_x2: 20 padded ring spheres, contype 2 / conaffinity 0", not bad, bad[:3])
        sole = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) for g in range(m.ngeom)
                if m.geom_bodyid[g] == mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link") and m.geom_type[g] == 2
                and abs(m.geom_size[g][0] - 0.005) < 1e-6]
        check("vendor sole spheres (r 5 mm) unchanged, 12 per foot", len(sole) == 12, len(sole))
        sys.path.insert(0, os.path.join(os.path.dirname(AS.__file__), "..", "..", "config"))
        from acp.realism_gate import _sr
        SR = _sr()
        try:
            SR.check_contact_model(m, label="ring_test")
            check("sim_realism.check_contact_model accepts the padded ring with ACP_RING_PAD=1", True)
        except SR.RealismError as e:                               # this bare build_x2 has a default-contact floor plane (no
            # ACP_HF_FIX / raster): only ring mismatches count here; the full model is checked by the realism gate and the sim smoke
            check("sim_realism.check_contact_model accepts the padded ring with ACP_RING_PAD=1 (no _ring_ mismatch)", "_ring_" not in str(e), str(e)[:200])
    except Exception as e:                                         # noqa: BLE001
        check("build_x2 with the padded ring", False, repr(e)[:300])
    print("ALL PASS" if not FAILS else f"FAILED {len(FAILS)}: {FAILS}", flush=True)
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
