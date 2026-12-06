"""Waist-ring mount v2 for the RealSense D435 on the AgiBot X2 Ultra: a body with no teeth plus two separate, mirrored jaws on M3
heat-set inserts (user, 2026-12-05, after the v1 print on the robot: "the side holding parts we have right now have enough gap on
top and bottom, may be 1 or 2mm enough to cause the wiggle" / "those teeth are weak as well. we need to make them more wider. and
make the tooth as separate on both sides instead of one. they are easy to break, but we dont have to print multiple parts for the
main mount piece in the middle").

Everything that sets the camera pose (seat, pocket, tilt, camera offset) is imported from build_waist_mount.py (v1) unchanged, so
the depth origin and axis stay the ones the depth student was trained for (deploy/acp/acp_deploy/core.py: 0.0884, 0.0220, 0.0181 m
in waist_yaw_link, 65 deg down). The build asserts this.

What the robot model says about the vent window (fine ray scan of the waist_yaw_link mesh, 2026-12-05; ring_map.npz is 0.5 mm /
0.5 deg and misread it as 12.5 mm): each window is a 13.0 mm tall opening (z 29.6 .. 42.6, centre 36.1) in a skin about 2.5 mm thick
(r 59 .. 61.5); behind the skin is a taller cavity (z 25.9 .. 44.2) down to the fins at r 48.1. The window's near wall is at 23.4 deg
(left) / 23.65 deg (right) and its corners are rounded (about 4 mm). So a finger bears on the window only over the skin's thickness:
that is where the play was (v1 finger 11.9 mm in a 13.0 mm window) and where the crush ribs go.

v2 geometry, per jaw (left shown; the right is its mirror image). The jaw frame: e = the radial direction along the window's near
wall (WALL_ANG), n = across it, away from the land; rho = P.e, t = P.n, z up.
  - Finger: a prism along e (the insertion direction) of constant width, t from FINGER_T0 (0.25 mm off the wall) to FINGER_T1,
    height SLOT_H - FIT centred on SLOT_ZC, wall-side corners cut to the window's rounded corners (CORNER), a fillet FILLET where it
    leaves the jaw, and RIBS crush ribs on its top and bottom faces where they meet the skin.
  - Jaw block: a slab t FINGER_T0 .. JAW_T_OUT whose inner face is the finger's wall face (one flat face: it prints on it, so the
    tooth's bending stress runs along the layers), drawn towards the body across CLAMP_GAP by two M3 x 8 into heat-set inserts in the
    body; the screws pull along n, straight into the window's wall, so the clamp pulls the finger flat against it (the dovetail: the
    wall's reaction pulls the mount back onto the ring).
  - Body: v1's seat and saddle, its flanks the planes t = FINGER_T0 - CLAMP_GAP on both sides, no fingers.

    PYTHONPATH=<dir with manifold3d, trimesh> [X2_ASSETS=<robot description>] python build_waist_mount_v2.py
writes waist_mount_*_v2_*.stl, waist_mount_summary_v2.json (and with X2_ASSETS + mujoco the exact window check and open fraction).
"""
import json, math, os, sys
import numpy as np
import trimesh
import manifold3d as mf

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import build_waist_mount as v1                       # camera pose, seat, saddle and helpers: unchanged from v1

# ---- the one number to set from the robot before printing ------------------------------------------------------------------------
SLOT_H = float(os.environ.get("SLOT_H", "13.1"))     # vent-window height measured on the robot with calipers, 2026-12-05: 13.1 mm
                                                     # (32.8 mm wide; model: 13.0; v1 assumed 12.5)
FIT = 0.2                                            # finger = SLOT_H - FIT; the crush ribs take up the rest
# ----------------------------------------------------------------------------------------------------------------------------------
SLOT_ZC = 36.1                                       # window centre height in waist_yaw_link (model: 29.6 .. 42.6)
WALL_ANG = 23.65                                     # window near wall, deg from +x (right side; the left one is at 23.42)
FINGER_W = float(os.environ.get("FINGER_W", "17.0"))  # finger width across the window, mm. v1: 4.25 deg = 4.6 mm at the skin; first v2
                                                     # draft 8.75; user, 2026-12-05, on the draft: "this tooth width is too small and can
                                                     # be easily broken.. make it wider and more of it into the vent", then "we need wider
                                                     # more than deeper": 17 mm, the widest that keeps about 45 % of the window open (46 %; 18 mm: 43 %)
FINGER_T0 = 0.25; FINGER_T1 = FINGER_T0 + FINGER_W   # from 0.25 mm off the window's near wall
RHO_IN = 49.5                                        # finger tip: 1.4 mm clear of the fins at r 48.1 (draft: 51.0); cavity clearance checked
CORNER = [(FINGER_T0, 2.9), (1.6, 1.6), (2.6, 0.65), (4.8, 0.0)]   # (t, inset from the full top / bottom face): the window's rounded
                                                     # corner (scan) + 0.1-0.2 mm, so the finger passes the corner
FILLET = 1.5                                         # fillet radius where the finger leaves the jaw (top, bottom, outer side)
RIB_H, RIB_W, RIB_TOP = 0.45, 1.0, 0.3              # crush rib height, base and crest width; sawtooth section (the flank that faces
                                                     # down in print rises at 33 deg from vertical, the other is vertical): no support
RIBS_T = tuple(np.round(np.linspace(5.6, FINGER_T1 - 0.85, int(round((FINGER_T1 - 6.45) / 2.0)) + 1), 2))   # rib centres, about 2 mm
                                                     # apart across the full-height part of the finger (t 4.8 .. FINGER_T1)
RIB_RHO = (57.5, 63.0)                               # ribs where the finger meets the skin (r 59 .. 61.5) with a 1 mm lead-in
JAW_T_OUT = FINGER_T1 + 1.75                         # jaw slab's outer face (covers the finger's root fillet)
JAW_RHO_MAX = 82.5                                   # jaw slab no further out along the wall than this (2.6 mm past the screw heads)
CLAMP_GAP = 1.2                                      # jaw-to-body gap before tightening (0.25 + wall slop closes, the rest stays)
XJ = 74.5                                            # jaw block no further forward than this
SCREWS = [(69.0, 38.0), (76.5, 38.0)]                # (rho, z) of the two M3 x 8 per jaw: two, so the body cannot pivot on a jaw
INSERT_D, INSERT_DEPTH, CLEAR_D, HEAD_D, UNDER_HEAD = 4.0, 6.5, 3.5, 6.8, 3.0   # v1's: M3 x 5.7 x 4.6 inserts, M3 x 8 socket heads
BODY_Y_CAP, BODY_Y_CAP_R = 34.0, 32.0               # body no wider than 34 mm left (v1's left block) / 32 mm right, in front of the jaws
                                                     # (right: at 34 the camera pocket left a 2 mm sliver at the front corner)

R, TAPE, Z0, Z1 = v1.R, v1.TAPE, v1.Z0, v1.Z1
a, u, t_ = v1.a, v1.u, v1.t
W = math.radians(WALL_ANG)
E, N = np.array([math.cos(W), math.sin(W), 0.0]), np.array([-math.sin(W), math.cos(W), 0.0])
M_LOCAL = np.array([[E[0], N[0], 0, 0], [E[1], N[1], 0, 0], [0, 0, 1, 0]], np.float64)   # (rho, t, z) of the left jaw -> robot
ZB, ZT = SLOT_ZC - (SLOT_H - FIT) / 2, SLOT_ZC + (SLOT_H - FIT) / 2


def to_robot(m):
    return m.transform(M_LOCAL)


def tm_of(m):
    g = m.to_mesh(); return trimesh.Trimesh(np.asarray(g.vert_properties)[:, :3], np.asarray(g.tri_verts), process=True)


def extrude_rho(poly_tz, rho0, rho1):
    """A prism along rho (jaw frame) of the (t, z) polygon, from rho0 to rho1."""
    p = mf.CrossSection([np.array(poly_tz, np.float64)]).extrude(rho1 - rho0)          # (t, z, w)
    return p.transform(np.array([[0, 0, 1, rho0], [1, 0, 0, 0], [0, 1, 0, 0]], np.float64))


def box_local(r0, r1, t0, t1, z0, z1):
    return mf.Manifold.cube([r1 - r0, t1 - t0, z1 - z0]).translate([r0, t0, z0])


def cyl_t(rho, z, t0, t1, d):
    """Cylinder along t (jaw frame) at (rho, z)."""
    c = mf.Manifold.cylinder(t1 - t0, d / 2, d / 2, 48)                                  # along z
    return c.transform(np.array([[1, 0, 0, rho], [0, 0, 1, t0], [0, 1, 0, z]], np.float64))   # local z -> t


def finger_section(grow=0.0):
    """(t, z) outline of the finger; grow > 0 widens it on the top, bottom and outer side (not on the wall face)."""
    lo = [(tt, ZB + ins - grow) for tt, ins in CORNER]
    hi = [(tt, ZT - ins + grow) for tt, ins in CORNER][::-1]
    return lo + [(FINGER_T1 + grow, ZB - grow), (FINGER_T1 + grow, ZT + grow)] + hi


def finger_local(ribs=True):
    root = R + TAPE                                                                       # the jaw slab's inner face (at t = 0)
    f = extrude_rho(finger_section(), RHO_IN, root + 1.0)
    # fillet: slices of the grown outline from the slab face (grown FILLET) to FILLET in front of it (not grown), hulled pairwise
    hs = np.linspace(0, FILLET, 7)
    sl = [extrude_rho(finger_section(FILLET - math.sqrt(max(FILLET ** 2 - (FILLET - h) ** 2, 0.0))), root - h - 0.01, root - h) for h in hs]
    for s0, s1 in zip(sl[:-1], sl[1:]):
        f += mf.Manifold.batch_hull([s0, s1])
    f += extrude_rho(finger_section(FILLET), root - 0.01, root + 1.0)
    if ribs:
        for tc in RIBS_T:
            for sgn, zf in ((1, ZT), (-1, ZB)):
                k_ = (RIB_W - RIB_TOP) / RIB_H                                    # lower flank: t per mm of height
                prof = lambda rho, hgt: [[rho, tc + dt, zf + sgn * hz] for dt, hz in ((-RIB_W / 2 - 0.3 * k_, -0.3), (RIB_W / 2, -0.3),
                                         (RIB_W / 2, hgt), (RIB_W / 2 - RIB_TOP, hgt))]   # base buried 0.3 mm in the finger
                pts = prof(RIB_RHO[0], -0.1) + prof(RIB_RHO[0] + 1.0, RIB_H) + prof(RIB_RHO[1], RIB_H)
                f += mf.Manifold.hull_points(pts)
    return f


def section_props(poly):
    """Area, centroid and second moments of a simple polygon [(x, y)] (shoelace / Green)."""
    P = np.array(poly, float); x, y = P[:, 0], P[:, 1]; x1, y1 = np.roll(x, -1), np.roll(y, -1); c = x * y1 - x1 * y
    A = c.sum() / 2; cx = ((x + x1) * c).sum() / (6 * A); cy = ((y + y1) * c).sum() / (6 * A)
    Ixx = ((y * y + y * y1 + y1 * y1) * c).sum() / 12 - A * cy * cy          # about the horizontal centroid axis (bending by a vertical load)
    Iyy = ((x * x + x * x1 + x1 * x1) * c).sum() / 12 - A * cx * cx          # about the vertical axis (bending by a load across the finger)
    A, Ixx, Iyy = abs(A), abs(Ixx), abs(Iyy)
    return dict(area_mm2=A, Zv_mm3=Ixx / max(abs(y - cy).max(), 1e-9), Zt_mm3=Iyy / max(abs(x - cx).max(), 1e-9),
                width_mm=float(x.max() - x.min()), height_mm=float(y.max() - y.min()))


def v1_section(r):
    """v1's finger cut at radius r (arc length s, z): angles 24.25 .. 28.5 deg, wall strip 31.3 .. 40.0 to 25.2 deg, chamfer to
    30.3 .. 42.2 by 26.2 deg (build_waist_mount.py jaw())."""
    s = lambda ang: r * math.radians(ang); a0 = v1.JAW["a0"] + math.degrees(v1.JAW["wall_gap"] / R)
    return [(s(a0), 31.3), (s(25.2), 31.3), (s(26.2), 30.3), (s(28.5), 30.3), (s(28.5), 42.2), (s(26.2), 42.2), (s(25.2), 40.0), (s(a0), 40.0)]


def main():
    # ---- camera pose: v1's code, unchanged ----
    seat_z0 = v1.SEAT_ZC - u[2] * v1.CAM_H / 2
    seat_x0 = R + TAPE + v1.WALL + v1.SEAT_GAP
    seat_x = lambda z: seat_x0 + math.tan(t_) * (z - seat_z0)
    back_c = np.array([seat_x0, v1.CAM_Y, seat_z0]) + u * v1.CAM_H / 2
    cam_back = back_c - a * v1.SEAT_POCKET
    origin = np.array([cam_back[0], v1.CAM_Y + v1.IMAGER_OFF, cam_back[2]]) + a * (v1.CAM_D - v1.ORIGIN_BEHIND_GLASS)
    S1 = json.load(open(os.path.join(HERE, "waist_mount_summary.json")))
    trained = np.array([88.4, 22.0, 18.1])                                         # deploy/acp/acp_deploy/core.py, eval/adapters/acp_depth.py
    pose = dict(depth_origin_v2_mm=origin.round(3).tolist(), depth_origin_v1_summary_mm=S1["depth_origin_waist_yaw_mm"],
                deploy_trained_mm=trained.tolist(), diff_to_v1_mm=float(np.abs(origin.round(2) - S1["depth_origin_waist_yaw_mm"]).max()),
                diff_to_deploy_mm=float(np.abs(origin - trained).max()), axis_v2=a.round(5).tolist(), axis_v1=S1["camera_axis"],
                pitch_deg=v1.PITCH, axis_diff=float(np.abs(a - np.array(S1["camera_axis"])).max()))
    assert pose["diff_to_v1_mm"] < 0.01 and pose["axis_diff"] < 1e-4 and pose["diff_to_deploy_mm"] < 0.06, pose

    # ---- body: v1 seat and saddle between the two flank planes ----
    prof = [(40.0, Z0), (seat_x0, Z0), (seat_x0, seat_z0), (seat_x(Z1), Z1), (40.0, Z1)]
    body = v1.prism(prof, -BODY_Y_CAP_R, BODY_Y_CAP) - v1.cyl(R + TAPE, Z0 - 1, Z1 + 1)
    flank_t = FINGER_T0 - CLAMP_GAP
    half_l = to_robot(box_local(-300, 300, -300, flank_t, -100, 200))                # left: t <= flank_t
    half_r = half_l.mirror([0.0, 1.0, 0.0])
    body = body ^ half_l ^ half_r
    x_cap = seat_x(seat_z0 + u[2] * v1.CAM_H) + 3.0
    body = body ^ mf.Manifold.cube([x_cap, 200.0, 200.0]).translate([0.0, -100.0, -50.0])

    # ---- left jaw (the right one is its mirror image) ----
    front = v1.prism([(40.0, Z0 - 2), (seat_x0, Z0 - 2), (seat_x0, seat_z0), (seat_x(Z1 + 2), Z1 + 2), (40.0, Z1 + 2)], -100.0, 100.0)
    slab = to_robot(box_local(40.0, JAW_RHO_MAX, FINGER_T0, JAW_T_OUT, Z0, Z1)) ^ front
    slab = slab ^ mf.Manifold.cube([XJ, 200.0, 200.0]).translate([0.0, -100.0, -50.0])
    slab = slab - v1.cyl(R + TAPE, Z0 - 1, Z1 + 1)
    jaw_noribs = slab + to_robot(finger_local(ribs=False))
    jaw = slab + to_robot(finger_local(ribs=True))
    holes, cbore, inserts = mf.Manifold(), [], mf.Manifold()
    for rho, z in SCREWS:
        holes += cyl_t(rho, z, FINGER_T0 - 0.5, JAW_T_OUT + 0.5, CLEAR_D)
        cbore.append(cyl_t(rho, z, FINGER_T0 + UNDER_HEAD, JAW_T_OUT + 2.0, HEAD_D))
        inserts += cyl_t(rho, z, flank_t - INSERT_DEPTH, flank_t + 0.1, INSERT_D)
    cut = to_robot(holes + mf.Manifold.batch_hull(cbore))                          # one slot-shaped counterbore for both heads
    jaw -= cut; jaw_noribs -= cut
    ins = to_robot(inserts); body -= ins + ins.mirror([0.0, 1.0, 0.0])

    # ---- camera screws and keep-out: v1's ----
    cam_holes = []
    for s in (-1, 1):
        p = cam_back + np.array([0, s * v1.SCREW_PITCH / 2, 0])
        body -= v1.cyl_along(p + a * 2.0, -a, v1.SCREW_D / 2, 60.0)
        body -= v1.cyl_along(p - a * v1.FLOOR, -a, v1.HEAD_D / 2, 60.0)
        cam_holes.append(p.round(2).tolist())
    hv = np.asarray(trimesh.load(os.environ.get("D435_MESH", os.path.expanduser("~/Documents/Sonic_Training_G1/mujoco_menagerie/realsense_d435i/assets/d435i_8.obj")),
                                 force="mesh").convex_hull.vertices) * 1000.0
    hv[:, 2] -= hv[:, 2].min(); cmid = (hv.max(0) + hv.min(0)) / 2; ext = hv.max(0) - hv.min(0)
    hv[:, :2] = cmid[:2] + (hv[:, :2] - cmid[:2]) * (ext[:2] + 2.0) / ext[:2]; hv[:, 2] = hv[:, 2] * (ext[2] + 1.0) / ext[2]
    cam = mf.Manifold.hull_points((cam_back + np.outer(hv[:, 0], [0.0, 1.0, 0.0]) + np.outer(hv[:, 1], u) + np.outer(hv[:, 2], a)).tolist())
    body -= cam; jaw -= cam; jaw_noribs -= cam
    jaw_r, jaw_r_noribs = jaw.mirror([0.0, 1.0, 0.0]), jaw_noribs.mirror([0.0, 1.0, 0.0])

    parts = {"body": tm_of(body), "jaw_left": tm_of(jaw), "jaw_right": tm_of(jaw_r)}
    for k, m in parts.items():
        assert m.is_watertight, k
        assert m.body_count == 1, "%s is in %d pieces" % (k, m.body_count)
    # interferences between the parts as fitted (must be none) and the jaw-body gap
    for k in ("jaw_left", "jaw_right"):
        jm = jaw if k == "jaw_left" else jaw_r
        assert (body ^ jm).volume() < 1e-6, "body and %s overlap" % k

    # ---- fit against the ring (v1's map check outside the windows; the window itself with the exact scan below) ----
    Mp = np.load(os.path.join(HERE, "ring_map.npz")); Rm, angs, zs = Mp["R"], Mp["angs"], Mp["zs"]
    def map_gap(m):
        P = m.sample(80000); r = np.hypot(P[:, 0], P[:, 1]); ang = np.degrees(np.arctan2(P[:, 1], P[:, 0]))
        in_win = (np.abs(ang) > WALL_ANG - 0.8) & (np.abs(ang) < 56) & (r < 61.8) & (P[:, 2] > 28.8) & (P[:, 2] < 43.4)
        ok = ~in_win & ~((np.abs(ang) > 23.4) & (np.abs(ang) < 24.6))
        surf = Rm[np.clip(np.round((P[:, 2] - zs[0]) / 0.5).astype(int), 0, len(zs) - 1), np.clip(np.round((ang - angs[0]) / 0.5).astype(int), 0, len(angs) - 1)]
        g = (r - surf)[ok]; return float(g[np.isfinite(g)].min())
    fit = {k: round(map_gap(m), 2) for k, m in parts.items()}
    for k, g in fit.items(): assert g > 0.15, "%s cuts into the ring by %.2f mm" % (k, -g)
    fit["note"] = "smallest gap to the ring surface (ring_map.npz) outside the vent windows; the windows: exact_window below"

    exact = exact_window_check(tm_of(jaw_noribs), tm_of(jaw_r_noribs))

    # ---- strength: v1 vs v2 finger sections ----
    s2 = section_props(finger_section())
    s1_root, s1_skin, s1_tip = section_props(v1_section(R + TAPE)), section_props(v1_section(61.5)), section_props(v1_section(v1.JAW["r_in"]))
    L1, L2 = R + TAPE - v1.JAW["r_in"], R + TAPE - RHO_IN
    strength = dict(
        v1_root=dict((k, round(v, 2)) for k, v in s1_root.items()), v1_at_skin=dict((k, round(v, 2)) for k, v in s1_skin.items()),
        v1_tip=dict((k, round(v, 2)) for k, v in s1_tip.items()), v2_every_section=dict((k, round(v, 2)) for k, v in s2.items()),
        v2_draft_8p75mm=dict(area_mm2=103.21, Zv_mm3=195.61, Zt_mm3=131.62, width_mm=8.75, height_mm=12.8),
        ratio_to_draft=dict(area=round(s2["area_mm2"] / 103.21, 2), bending_vertical=round(s2["Zv_mm3"] / 195.61, 2), bending_sideways=round(s2["Zt_mm3"] / 131.62, 2)),
        ratio_area=round(s2["area_mm2"] / s1_root["area_mm2"], 2),
        ratio_bending_vertical_load=round(s2["Zv_mm3"] / s1_root["Zv_mm3"], 2),
        ratio_bending_sideways_load=round(s2["Zt_mm3"] / s1_root["Zt_mm3"], 2),
        note="same load at the same point (the window's edge, r 59-61.5, 2-5 mm from the root), section modulus v2 / v1 at the root "
             "without v2's fillet (the fillet also removes v1's sharp inside corner, a stress raiser of about 2x); ribs not counted. "
             "Finger length root to tip: v1 %.1f mm, v2 %.1f mm (the part behind the skin carries no load)." % (L1, L2))

    # ---- export: robot frame and print orientation ----
    out = {}
    for k, m in parts.items():
        m.export(os.path.join(HERE, "waist_mount_%s_v2_robot_frame.stl" % k))
    trimesh.util.concatenate(list(parts.values())).export(os.path.join(HERE, "waist_mount_v2_robot_frame.stl"))
    for k, m in parts.items():
        pr = m.copy()
        if k == "body":
            T = trimesh.transformations.rotation_matrix(math.pi, [1, 0, 0])      # upside down, its flat top on the bed (as v1)
        else:
            nn = N if k == "jaw_left" else N * [1, -1, 1]                          # the jaw's inner face (finger's wall face) on the bed
            T = trimesh.geometry.align_vectors(nn, [0, 0, 1.0])
        pr.apply_transform(T); pr.apply_translation(-np.r_[pr.bounds.mean(0)[:2], pr.bounds[0][2]])
        pr.export(os.path.join(HERE, "waist_mount_%s_v2_print.stl" % k))
        out[k] = dict(volume_cm3=round(m.volume / 1000, 2), size_print_mm=(pr.bounds[1] - pr.bounds[0]).round(1).tolist(),
                      print_rotation=np.asarray(T)[:3, :3].round(5).tolist())

    # screw axes for the checks (robot frame); left jaw then right jaw
    jaw_screws = []
    for side, sgn in (("left", 1), ("right", -1)):
        nn = N * [1, sgn, 1]
        for rho, z in SCREWS:
            p = rho * (E * [1, sgn, 1]) + np.array([0, 0, z])
            jaw_screws.append(dict(side=side, axis_into_body=(-nn).round(5).tolist(), flank_point=(p + flank_t * nn).round(3).tolist(),
                                   jaw_face_point=(p + FINGER_T0 * nn).round(3).tolist(), head_seat_point=(p + (FINGER_T0 + UNDER_HEAD) * nn).round(3).tolist(),
                                   outer_point=(p + JAW_T_OUT * nn).round(3).tolist()))
    vol = sum(m.volume for m in parts.values()) / 1000
    summ = dict(version="v2 (2026-12-05)", frame="waist_yaw_link (turns with the waist yaw joint); origin 67.1 mm above the pelvis origin",
                pitch_deg=v1.PITCH, depth_origin_waist_yaw_mm=origin.round(2).tolist(), depth_origin_pelvis_mm_at_zero_yaw=(origin + [0, 0, 67.1]).round(2).tolist(),
                camera_back_centre_mm=cam_back.round(2).tolist(), camera_axis=a.round(5).tolist(), pose_check=pose,
                screw_holes_on_seat_mm=cam_holes, screw_d=v1.SCREW_D, head_d=v1.HEAD_D, seat_floor_mm=v1.FLOOR,
                slot=dict(SLOT_H=SLOT_H, FIT=FIT, finger_height=round(SLOT_H - FIT, 2), SLOT_ZC=SLOT_ZC, finger_z=[round(ZB, 2), round(ZT, 2)],
                          wall_angle_deg=WALL_ANG, model_window="13.0 mm tall (z 29.6 .. 42.6) in a ~2.5 mm skin, cavity behind z 25.9 .. 44.2, fins at r 48.1"),
                finger=dict(t=[FINGER_T0, FINGER_T1], width_mm=FINGER_T1 - FINGER_T0, rho_tip=RHO_IN, corner=CORNER, fillet=FILLET,
                            ribs=dict(n_per_face=len(RIBS_T), t=[float(x) for x in RIBS_T], height=RIB_H, base=RIB_W, crest=RIB_TOP, rho=list(RIB_RHO),
                                      interference_per_side_mm=round(RIB_H - FIT / 2, 2))),
                jaw=dict(t_out=JAW_T_OUT, clamp_gap=CLAMP_GAP, xj=XJ, screws_rho_z=SCREWS, insert_d=INSERT_D, insert_depth=INSERT_DEPTH,
                         clear_d=CLEAR_D, head_d=HEAD_D, under_head=UNDER_HEAD, flank_t=flank_t),
                jaw_screws=jaw_screws, parts=out, volume_cm3=round(vol, 1), mass_g_pla_100pct=round(vol * 1.24, 0),
                fit_gap_mm=fit, exact_window=exact, strength=strength,
                body_size_mm=(parts["body"].bounds[1] - parts["body"].bounds[0]).round(1).tolist(),
                assembly_size_mm=np.ptp(trimesh.util.concatenate(list(parts.values())).bounds, 0).round(1).tolist())
    json.dump(summ, open(os.path.join(HERE, "waist_mount_summary_v2.json"), "w"), indent=1)
    print(json.dumps({k: summ[k] for k in ("depth_origin_waist_yaw_mm", "pose_check", "slot", "parts", "volume_cm3", "fit_gap_mm", "exact_window", "strength", "body_size_mm", "assembly_size_mm")}, indent=1))


def exact_window_check(jl, jr):
    """With the robot model (X2_ASSETS, mujoco): rays at the waist_yaw_link mesh. (1) every finger point (no ribs) in the skin
    (r 58.8 .. 61.7) must be inside the window: the smallest margin to the window's edge, in z, over those points; (2) the share of
    each window (seen from outside, at the skin) that the finger leaves open."""
    A = os.environ.get("X2_ASSETS") or os.path.join(HERE, "..", "..", "..", "third_party", "x2_robot_description")
    try:
        import mujoco
        spec = mujoco.MjSpec.from_file(os.path.join(A, "mjcf", "x2_ultra.xml")); spec.meshdir = os.path.join(A, "urdf", "x2_ultra", "meshes")
    except Exception as ex:                                                              # noqa
        return dict(skipped=str(ex)[:200])
    m = spec.compile(); d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    b = m.body("waist_yaw_link").id; o = d.xpos[b]; Rw = d.xmat[b].reshape(3, 3)
    grp = np.zeros(6, np.uint8); grp[1] = 1; gid = np.zeros(1, np.int32)
    def open_at(ang, z):                                                                 # True where a radial ray reaches the cavity (window)
        aa = math.radians(ang); h = mujoco.mj_ray(m, d, o + Rw @ np.array([0.3 * math.cos(aa), 0.3 * math.sin(aa), z / 1000]),
                                                   -(Rw @ np.array([math.cos(aa), math.sin(aa), 0.0])), grp, 1, -1, gid)
        return h >= 0 and m.geom_bodyid[gid[0]] == b and (0.3 - h) * 1000 < 59.0
    res = {}
    for side, jm, sg in (("left", jl, 1), ("right", jr, -1)):
        ga = np.arange(22.5, 56.01, 0.1); gz = np.arange(27.0, 45.01, 0.05)
        win = np.array([[open_at(sg * aa, zz) for aa in ga] for zz in gz])            # (z, angle)
        P = jm.sample(40000); r = np.hypot(P[:, 0], P[:, 1]); ang = np.degrees(np.arctan2(P[:, 1], P[:, 0])) * sg
        sel = (r > 58.8) & (r < 61.7) & (P[:, 2] > 26) & (P[:, 2] < 46); Q, aq = P[sel], ang[sel]
        marg = []
        for p, aa in zip(Q, aq):
            j = int(round((aa - ga[0]) / 0.1)); col = win[:, min(max(j, 0), len(ga) - 1)]
            k = int(round((p[2] - gz[0]) / 0.05)); k = min(max(k, 0), len(gz) - 1)
            if not col[k]: marg.append(-0.05); continue
            lo = k; hi = k
            while lo > 0 and col[lo - 1]: lo -= 1
            while hi < len(gz) - 1 and col[hi + 1]: hi += 1
            marg.append(min(p[2] - gz[lo], gz[hi] - p[2]))
        marg = np.array(marg); tq = Q[:, 0] * N[0] + sg * Q[:, 1] * N[1]                # t of each point (jaw frame)
        corner = tq < CORNER[-1][0]
        # open share: window cells (at the skin's outer face) whose ray misses the finger, using the finger's t extent at r 60.3
        tt = 60.3 * np.sin(np.radians(ga - WALL_ANG))                                    # t of a point at r 60.3 at each angle
        blocked_cols = (tt >= FINGER_T0 - 0.01) & (tt <= FINGER_T1)
        zz = gz[:, None]; blocked = win & blocked_cols[None, :] & (zz >= ZB - 0.01) & (zz <= ZT + 0.01)
        wa = np.where(win.any(0))[0]
        prof_ = []                                                                       # the window's outline across its near end (for renders)
        for j in range(len(ga)):
            tj = 60.3 * math.sin(math.radians(ga[j] - WALL_ANG))
            if -0.5 <= tj <= FINGER_T1 + 2.0 and win[:, j].any():
                kk = np.where(win[:, j])[0]; prof_.append([round(tj, 2), round(float(gz[kk[0]]), 2), round(float(gz[kk[-1]]), 2)])
        # behind the skin: clearance from the finger to the cavity (fins, roof, floor, side walls): rays out of each point
        Pc = jm.sample(30000); rc = np.hypot(Pc[:, 0], Pc[:, 1]); Pc = Pc[rc < 58.8]
        cav = np.inf; cav_at = None
        for p in Pc[:: max(1, len(Pc) // 3000)]:
            rad = np.array([p[0], p[1], 0.0]) / math.hypot(p[0], p[1]); tan_ = np.array([-rad[1], rad[0], 0.0])
            for dv in (-rad, np.array([0, 0, 1.0]), np.array([0, 0, -1.0]), tan_, -tan_):
                h = mujoco.mj_ray(m, d, o + Rw @ (p / 1000), Rw @ dv, grp, 1, -1, gid)
                if h >= 0 and h * 1000 < cav: cav, cav_at = h * 1000, (p.round(1).tolist(), dv.round(2).tolist())
        res[side + "_cavity"] = dict(points=int(len(Pc)), min_clearance_mm=round(float(cav), 2), where_and_ray=cav_at)
        res[side] = dict(window_profile_t_zlo_zhi=prof_, window_angles_deg=[round(float(ga[wa[0]]), 1), round(float(ga[wa[-1]]), 1)],
                         window_height_mm_mid=round(float(win[:, len(ga) // 2].sum() * 0.05), 2),
                         finger_points_in_skin=int(len(marg)), finger_points_outside_window=int((marg < 0).sum()),
                         min_margin_to_window_edge_mm=round(float(marg.min()), 2) if len(marg) else None,
                         min_margin_in_the_rounded_corners_mm=round(float(marg[corner].min()), 2) if corner.any() else None,
                         open_fraction=round(1 - float(blocked.sum()) / float(win.sum()), 3),
                         open_fraction_angular=round(1 - (math.degrees(math.asin(FINGER_T1 / 61.5)) - math.degrees(math.asin(FINGER_T0 / 61.5))) / (ga[wa[-1]] - ga[wa[0]]), 3))
    return res


if __name__ == "__main__":
    main()
