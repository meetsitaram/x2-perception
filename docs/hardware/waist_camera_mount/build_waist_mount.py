"""Waist-ring mount for the Intel RealSense D435 on the AgiBot X2 Ultra (user, 2026-11-27, with photos of the ring: "Place it in
between these two slots so it can also nicely fit, while also getting more field of view"; then: "Make sure they are not being
used for ventilation ... we don't want to block them. And just use the near edge to snugly fit the mount").

The ring is the waist_yaw_link's outer shell (it turns with the waist yaw joint; pitch and roll are above it): a cylinder of
radius 63.4 mm with two pockets at the front, 24 to 54 deg each side of the centreline, 12.5 mm tall and 15 mm deep, and a lip
above them (measure_ring.py, ring_map.npz). The user's photo shows fins behind a pocket, so the pockets are treated as vents and
stay open: the mount sits on the 50 mm of wall BETWEEN them and grips only each pocket's near edge. The walls of that land are
radial, so it is wider at the surface than at depth (a dovetail): a jaw that follows the wall cannot pull off forwards.
Two printed parts: the body (seat for the camera, saddle on the land, the left jaw) and a loose right jaw drawn up against the
body with one M3 screw. Each jaw takes 4.5 of a pocket's 30 deg. No tape needed.
Frame: waist_yaw_link (x forward, y left, z up; origin 67.1 mm above the pelvis origin), mm.

    PYTHONPATH=<dir with manifold3d> [PITCH=60] python build_waist_mount.py      # writes the STLs and waist_mount_summary.json here
"""
import json, math, os
import numpy as np
import trimesh
import manifold3d as mf

HERE = os.path.dirname(os.path.abspath(__file__))
PITCH = float(os.environ.get("PITCH", "65"))   # deg below horizontal
R, TAPE, WALL = 63.4, 0.3, 4.0      # ring radius; fit gap to the ring; plastic in front of the ring at the jaws
Z0, Z1 = 20.5, 46.5                 # saddle: from below the pockets to under the lip (lip from z = 47, radius 69.5)
LAND = 22.5                         # the body covers the land between the pockets to this half angle, deg
POCKET = dict(a0=24.0, a1=54.0, z0=30.0, z1=42.5, floor=48.1)      # measured (measure_ring.py)
JAW = dict(a0=24.0, a1=28.5, z0=31.3, z1=40.0, r_in=53.0, wall_gap=0.25)   # a jaw: against the pocket's near wall, 10 mm deep, clear of its floor and corners
# 2026-11-27 after the first print (user: the jaw hole "not good enough to insert m3", the body hole "not good for an m3 insert ... we need
# to keep removing and placing the mount ... m3 insert ... make the jaw hole work with m3x8 just like the other two"): an M3 heat-set
# insert in the body (hole 4.0 mm x 6.5 mm for the common M3 x 5.7 x 4.6 inserts), a 3.5 mm clearance hole and a 6.8 mm counterbore in
# the jaw leaving 3.0 mm under the head, so an M3 x 8 reaches 3.8 mm into the insert across the 1.2 mm clamping gap. Moved up the block
# (x 66, z 37), where the wider insert hole keeps 2.4 mm or more of plastic to the ring, the camera and the camera screws.
CLAMP = dict(x=66.0, z=37.0, insert_d=4.0, insert_depth=6.5, clear_d=3.5, head_d=6.8, under_head=3.0, gap=1.2)   # mid-block (2026-11-27: at x 67.5 / z 26.3 in the old wedge jaw it had 0.03 mm of plastic)
XJ, JAW_A_OUT = 74.0, 30.0           # a jaw block: from the ring out to x = XJ, no further round than 30 deg (the pocket stays 80 % open)   # the loose jaw's M3 x 16 self-tapping into the body, along y
CAM_L, CAM_H, CAM_D = 90.0, 25.0, 25.0
ORIGIN_BEHIND_GLASS, IMAGER_OFF = 4.2, 17.5
SCREW_PITCH, SCREW_D, HEAD_D, FLOOR = 45.0, 3.4, 6.6, 5.5
SEAT_ZC, SEAT_GAP = 36.0, 1.0       # 2026-11-27 (user: "why can't the cam be closer to the body"): 5 -> 1 mm, 4 mm closer       # z of the camera back face's centre; plastic between the saddle and the seat's lower edge
Y_BLOCK = 34.0                      # left half width of the seat block behind the camera screws (the right side is the flat flank)
CAM_Y = 4.5                         # camera centre 4.5 mm to the robot's left (2026-11-27, user: "not a clean model with so many unnecessary
                                    # extrusions"): its right screw (y -18) then sits inside the body's flat right flank, no ledge over the jaw
SEAT_POCKET = 1.0                   # the camera sits in a 1 mm deep pocket shaped like its back, 1 mm clearance round it (user, 2026-11-27,
                                    # first print: "perfect fit grooves ... now I have to find the correct alignment to get the screws in")
Y_OUT = 36.0                        # a jaw block's outer side at its front corner (plan: a clean quadrilateral, no beak)

t = math.radians(PITCH)
a = np.array([math.cos(t), 0.0, -math.sin(t)]); u = np.array([math.sin(t), 0.0, math.cos(t)])
cyl = lambda r, z0, z1: mf.Manifold.cylinder(z1 - z0, r, r, 256).translate([0.0, 0.0, z0])


def wedge(a0, a1, z0, z1, L=200.0):
    """The sector between angles a0 and a1 (deg from +x towards +y), from z0 to z1."""
    an = np.radians(np.linspace(a0, a1, max(2, int(abs(a1 - a0) / 2) + 1)))
    poly = np.concatenate(([[0.0, 0.0]], np.stack((L * np.cos(an), L * np.sin(an)), 1)))
    return mf.CrossSection([poly]).extrude(z1 - z0).translate([0.0, 0.0, z0])


def prism(poly_xz, y0, y1):
    p = mf.CrossSection([np.array(poly_xz, np.float64)]).extrude(y1 - y0)
    return p.transform(np.array([[1, 0, 0, 0], [0, 0, -1, y1], [0, 1, 0, 0]], np.float64))


def cyl_along(p0, direction, r, length):
    c = mf.Manifold.cylinder(length, r, r, 48)
    k = np.array(direction, float); k /= np.linalg.norm(k)
    return c.rotate([0.0, math.degrees(math.atan2(k[0], k[2])), 0.0]).translate(list(map(float, p0)))


def jaw(side):
    """The finger in the pocket (against its near wall) and the plate in front of the ring that joins it to the body."""
    a0, a1 = JAW["a0"] + math.degrees(JAW["wall_gap"] / R), JAW["a1"]
    w = (lambda p, q, z0, z1: wedge(p, q, z0, z1) if side > 0 else wedge(-q, -p, z0, z1))
    # the finger fills the pocket's height (2026-11-27 first print: "some gap and cam mount [moves] up and down": the 8.7 mm finger in the
    # 12 mm pocket); only the strip next to the wall stays short, clear of the pocket's rounded corners (ring_map: 1.5 mm corners)
    # One solid finger with chamfers on its wall-side top and bottom edges (user, 2026-11-27: "why do we need that extra indent? ...
    # can that make the part weaker"): the step that cleared the pocket's rounded corners is now a slope from z 31.3 / 40.0 at the
    # wall to the full 30.3 / 42.2 at 26.3 deg. A hull of the sector's points (its inner arc sags 0.04 mm over 4.3 deg).
    def sector(p, q, zp, zq):                                  # angles p..q (deg), z bounds (lo, hi) at p and at q, linear between
        pts = [[rr * math.cos(math.radians(side * an)), rr * math.sin(math.radians(side * an)), zz]
               for an, (lo, hi) in ((p, zp), (q, zq)) for rr in (JAW["r_in"], R + TAPE + 1.0) for zz in (lo, hi)]
        pts += [[rr * math.cos(math.radians(side * (p + q) / 2)), rr * math.sin(math.radians(side * (p + q) / 2)), zz]
                for rr in (JAW["r_in"], R + TAPE + 1.0) for zz in ((zp[0] + zq[0]) / 2, (zp[1] + zq[1]) / 2)]
        return mf.Manifold.hull_points(pts)
    # wall strip (to 25.2 deg) clear of the rounded corners; a chamfer to the full height by 26.2 deg (the right pocket's bottom corner
    # reaches 25 deg: ring scan); full height to the finger's outer side
    lo0, hi0, lo1, hi1 = JAW["z0"], JAW["z1"], 30.3, 42.2
    finger = sector(a0, 25.2, (lo0, hi0), (lo0, hi0)) + sector(25.2, 26.2, (lo0, hi0), (lo1, hi1)) + sector(26.2, a1, (lo1, hi1), (lo1, hi1))
    # a solid block, not the old thin wedge (user, 2026-11-27, on the loose jaw: "that piece ... is flawed"; print check: 5 mm at the
    # ring, the clamp hole broke through its edge)
    # plan of the block: a quadrilateral from the body's flank to x = XJ and out to Y_OUT, its outer side running straight from the front
    # corner to the finger's outer side at the ring (2026-11-27: the 30 deg wedge + arc + x-cap made a beak and a step)
    yi = (R + TAPE) * math.sin(math.radians(LAND)) - (3.0 if side > 0 else -CLAMP["gap"])   # left: overlaps the body; right: the clamp gap
    fa = math.radians(JAW["a1"]); fx, fy = (R + TAPE - 1.0) * math.cos(fa), (R + TAPE - 1.0) * math.sin(fa)
    poly = [(40.0, yi), (XJ, yi), (XJ, Y_OUT), (fx, fy), (40.0, fy)]
    if side < 0: poly = [(x_, -y_) for x_, y_ in poly][::-1]
    plate = mf.CrossSection([np.array(poly, np.float64)]).extrude(Z1 - Z0).translate([0.0, 0.0, Z0]) - cyl(R + TAPE, Z0 - 1, Z1 + 1)
    return finger + plate


def main():
    seat_z0 = SEAT_ZC - u[2] * CAM_H / 2                 # lower edge of the camera's back face
    seat_x0 = R + TAPE + WALL + SEAT_GAP
    seat_x = lambda z: seat_x0 + math.tan(t) * (z - seat_z0)
    yb = (R + TAPE) * math.sin(math.radians(LAND))       # the body's flanks: flat, at y = +-yb
    block = prism([(40.0, Z0), (seat_x0, Z0), (seat_x0, seat_z0), (seat_x(Z1), Z1), (40.0, Z1)], -yb, yb) - cyl(R + TAPE, Z0 - 1, Z1 + 1)
    # the camera's two M3 holes are 45 mm apart: the land-wide flanks (+-24.4 mm) left 0.13 mm of plastic beside them (print check,
    # 2026-11-27). In front of the ring (from WALL outside its surface, clear of the pockets) the seat block is +-Y_BLOCK wide.
    wide = prism([(40.0, Z0), (seat_x0, Z0), (seat_x0, seat_z0), (seat_x(Z1), Z1), (40.0, Z1)], 0.0, Y_BLOCK) - cyl(R + TAPE + WALL, Z0 - 1, Z1 + 1)
    wide = wide - mf.Manifold.cube([XJ - 0.5, 100.0, 200.0]).translate([0.0, 0.0, -50.0])                     # left only: merges into the body's own jaw
    block = block + wide
    x_cap = seat_x(seat_z0 + u[2] * CAM_H) + 3.0         # no further forward than the camera's back face needs (a steep tilt made a long nose)
    block = block ^ mf.Manifold.cube([x_cap, 200.0, 200.0]).translate([0.0, -100.0, -50.0])
    # the jaws' fronts follow the body's seat profile (a flat face in line with the camera seat; 2026-11-27: the camera keep-out cut a V
    # into the jaw fronts, a stray tail in the section)
    front = prism([(40.0, Z0 - 2), (seat_x0, Z0 - 2), (seat_x0, seat_z0), (seat_x(Z1 + 2), Z1 + 2), (40.0, Z1 + 2)], -100.0, 100.0)
    body = block + (jaw(+1) ^ front)                     # the left jaw is part of the body
    # the right jaw stops short of the body's flank OUTSIDE the ring only: the finger in the pocket stays whole (2026-11-27: the flank
    # cut sliced most of the finger off, leaving a sliver)
    loose = (jaw(-1) ^ front) - (mf.Manifold.cube([200.0, 200.0, 200.0]).translate([0.0, -yb - CLAMP["gap"], -50.0])
                       - (cyl(R + TAPE + 1.0, Z0 - 2, Z1 + 2) ^ wedge(-JAW["a1"] - 1.0, -JAW["a0"], Z0 - 2, Z1 + 2)))
    cy = lambda y0, y1, r: mf.Manifold.cylinder(abs(y1 - y0), r, r, 48).rotate([-90.0, 0.0, 0.0]).translate([CLAMP["x"], min(y0, y1), CLAMP["z"]])
    ymin = float(np.asarray(loose.to_mesh().vert_properties)[:, 1].min())
    loose -= cy(ymin - 1, -yb + 1, CLAMP["clear_d"] / 2)                         # clearance hole through the loose jaw
    y_face = -yb - CLAMP["gap"] - CLAMP["under_head"]                            # counterbore: 3.0 mm of jaw under the M3 head
    loose -= cy(ymin - 5, y_face, CLAMP["head_d"] / 2)
    # (a USB-C cable clip under the jaw was tried on 2026-11-27 and removed at the user's request)
    body -= cy(-yb - 0.1, -yb + CLAMP["insert_depth"], CLAMP["insert_d"] / 2)    # heat-set insert hole in the body's right flank
    back_c = np.array([seat_x0, CAM_Y, seat_z0]) + u * CAM_H / 2
    cam_back = back_c - a * SEAT_POCKET                  # the camera's back face: the pocket floor
    origin = np.array([cam_back[0], CAM_Y + IMAGER_OFF, cam_back[2]]) + a * (CAM_D - ORIGIN_BEHIND_GLASS)
    holes = []
    for s in (-1, 1):
        p = cam_back + np.array([0, s * SCREW_PITCH / 2, 0])            # from the pocket floor: 5.5 mm under the head, as before
        body -= cyl_along(p + a * 2.0, -a, SCREW_D / 2, 60.0)
        body -= cyl_along(p - a * FLOOR, -a, HEAD_D / 2, 60.0)
        holes.append(p.round(2).tolist())
    # the camera's own volume + 1 mm is kept clear in both parts (the jaw blocks reached into its overhang by ~1 mm, 2026-11-27)
    # The D435 is not a box (user, 2026-11-27): seen from the front it is a stadium, 90 x 25 mm with 12.5 mm round ends, 25 mm deep.
    # Shape: the casing mesh of MuJoCo Menagerie's realsense_d435i (Apache-2.0; from Intel's realsense2_description d435.dae):
    # mesh x = length, y = height, z = depth with the glass at z = 0. Its convex hull, grown 1 mm, is the keep-out.
    D435_MESH = os.environ.get("D435_MESH", os.path.expanduser("~/Documents/Sonic_Training_G1/mujoco_menagerie/realsense_d435i/assets/d435i_8.obj"))
    if os.path.exists(D435_MESH):
        hv = np.asarray(trimesh.load(D435_MESH, force="mesh").convex_hull.vertices) * 1000.0
        hv[:, 2] -= hv[:, 2].min()                                          # back face at depth 0
        cmid = (hv.max(0) + hv.min(0)) / 2; ext = hv.max(0) - hv.min(0)
        hv[:, :2] = cmid[:2] + (hv[:, :2] - cmid[:2]) * (ext[:2] + 2.0) / ext[:2]   # grown ~1 mm along the length and height
        hv[:, 2] = hv[:, 2] * (ext[2] + 1.0) / ext[2]                       # and 1 mm at the front; the back face is the pocket floor (2026-11-27:
                                                                            # growing the back too cut the seat 1 mm, moving the camera back)
        cam_pts = cam_back + np.outer(hv[:, 0], [0.0, 1.0, 0.0]) + np.outer(hv[:, 1], u) + np.outer(hv[:, 2], a)
        cam = mf.Manifold.hull_points(cam_pts.tolist())
        env_ = cam_back + np.outer((hv[:, 0] - cmid[0]) * ext[0] / (ext[0] + 2.0) + cmid[0], [0.0, 1.0, 0.0]) \
               + np.outer((hv[:, 1] - cmid[1]) * ext[1] / (ext[1] + 2.0) + cmid[1], u) + np.outer(hv[:, 2] * ext[2] / (ext[2] + 1.0), a)
        trimesh.convex.convex_hull(env_).export(os.path.join(HERE, "d435_envelope_robot_frame.stl"))   # for the renders
    else:                                                                   # fallback: the 90 x 25 x 25 box
        cam_c = back_c + a * (CAM_D / 2 + 0.01)
        Rm_ = np.stack([a, np.array([0.0, 1.0, 0.0]), u], 1)
        cam = mf.Manifold.cube([CAM_D + 2.0, CAM_L + 2.0, CAM_H + 2.0], True).transform(np.c_[Rm_, cam_c].tolist())
    body -= cam; loose -= cam
    assert body.status() == mf.Error.NoError
    mesh = body.to_mesh(); tm = trimesh.Trimesh(np.asarray(mesh.vert_properties)[:, :3], np.asarray(mesh.tri_verts), process=True)
    assert tm.is_watertight, "not watertight"
    # fit check against the measured ring: no point of a part inside the ring's surface
    M = np.load(os.path.join(HERE, "ring_map.npz")); Rm, angs, zs = M["R"], M["angs"], M["zs"]
    def check(part):
        P = part.sample(60000); r = np.hypot(P[:, 0], P[:, 1]); ang = np.degrees(np.arctan2(P[:, 1], P[:, 0]))
        ok = ~((np.abs(ang) > POCKET["a0"] - 0.6) & (np.abs(ang) < POCKET["a0"] + 0.6))      # the map's 0.5 deg cells straddle the pocket wall
        surf = Rm[np.clip(np.round((P[:, 2] - zs[0]) / 0.5).astype(int), 0, len(zs) - 1), np.clip(np.round((ang - angs[0]) / 0.5).astype(int), 0, len(angs) - 1)]
        g = (r - surf)[ok]
        if os.environ.get("FITDBG"):
            Pk = P[ok]; j = np.nanargmin(g); print("worst", Pk[j].round(1), "ang %.1f r %.1f surf %.1f" % (ang[ok][j], r[ok][j], surf[ok][j]))
        return float(g[np.isfinite(g)].min())
    gap_body = check(tm); assert gap_body > 0.15, "the body cuts into the ring by %.2f mm" % -gap_body
    lm_ = loose.to_mesh(); lt = trimesh.Trimesh(np.asarray(lm_.vert_properties)[:, :3], np.asarray(lm_.tri_verts), process=True)
    assert lt.is_watertight and check(lt) > 0.15, "loose jaw: %.2f" % check(lt)
    tm.export(os.path.join(HERE, "waist_mount_body_robot_frame.stl")); lt.export(os.path.join(HERE, "waist_mount_jaw_robot_frame.stl"))
    trimesh.util.concatenate([tm, lt]).export(os.path.join(HERE, "waist_mount_robot_frame.stl"))      # both, as fitted (for renders)
    for nm, part in (("body", tm), ("jaw", lt)):
        # print orientation (2026-11-27): the body upside down (its flat 18.5 cm2 top face on the bed: 1.1 cm2 needs support
        # instead of 14.3 as it sits); the jaw as it sits (0.56 cm2; its best alternative, on its side, puts the clamp load across layers)
        pr = part.copy()
        # 2026-11-27 orientation study (print_orient.py, 27 orientations): both parts upside down, top face on the bed. Body: 19.2 cm2
        # on the bed, 1.1 cm2 to support (the fingers' top ledges, two small steps); jaw: 1.8 cm2 on the bed, 0.7 cm2 to support
        # (was 1.4 / 1.3 as it sits); the clamp screw pulls along the layers in both
        pr.apply_transform(trimesh.transformations.rotation_matrix(math.pi, [1, 0, 0]))
        pr.apply_translation([0, 0, -pr.bounds[0][2]]); pr.export(os.path.join(HERE, "waist_mount_%s_print.stl" % nm))
    open_frac = 1 - (JAW["a1"] - POCKET["a0"]) / (POCKET["a1"] - POCKET["a0"])
    summ = dict(frame="waist_yaw_link (turns with the waist yaw joint); origin 67.1 mm above the pelvis origin", pitch_deg=PITCH,
                depth_origin_waist_yaw_mm=origin.round(2).tolist(), depth_origin_pelvis_mm_at_zero_yaw=(origin + [0, 0, 67.1]).round(2).tolist(),
                camera_back_centre_mm=cam_back.round(2).tolist(), seat_pocket_mm=SEAT_POCKET, screw_holes_on_seat_mm=holes,
                screw="2 x M3 x 8 socket head from behind the seat, fitted before the part goes on the ring; %.1f mm of plastic under the head" % FLOOR,
                clamp="1 x M3 x 8 socket head through the loose right jaw into an M3 x 5.7 x 4.6 heat-set insert in the body (hole 4.0 x 6.5 mm), driven from the robot's right", pocket_left_open=round(open_frac, 2),
                volume_cm3=round((tm.volume + lt.volume) / 1000, 1), mass_g_pla_100pct=round((tm.volume + lt.volume) / 1000 * 1.24, 0),
                size_mm=(tm.bounds[1] - tm.bounds[0]).round(1).tolist(), z_range_mm=[Z0, Z1], land_half_angle_deg=LAND,
                fit_gap_mm=TAPE, clearance_min_mm=round(gap_body, 2), pockets=POCKET, jaws=JAW, clamp_screw=CLAMP,
                camera_axis=a.round(5).tolist(), screw_d=SCREW_D, head_d=HEAD_D, seat_floor_mm=FLOOR, flank_y_mm=round(yb, 2))
    json.dump(summ, open(os.path.join(HERE, "waist_mount_summary.json"), "w"), indent=1); print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
