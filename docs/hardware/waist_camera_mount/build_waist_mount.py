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
Z0, Z1 = 22.0, 46.5                 # saddle: from below the pockets to under the lip (lip from z = 47, radius 69.5)
LAND = 22.5                         # the body covers the land between the pockets to this half angle, deg
POCKET = dict(a0=24.0, a1=54.0, z0=30.0, z1=42.5, floor=48.1)      # measured (measure_ring.py)
JAW = dict(a0=24.0, a1=28.5, z0=31.3, z1=41.2, r_in=53.0, wall_gap=0.25)   # a jaw: against the pocket's near wall, 10 mm deep, clear of its floor and corners
CLAMP = dict(x=67.5, z=26.3, pilot_d=2.6, clear_d=3.4, head_d=6.2, gap=1.2)   # the loose jaw's M3 x 16 self-tapping into the body, along y
CAM_L, CAM_H, CAM_D = 90.0, 25.0, 25.0
ORIGIN_BEHIND_GLASS, IMAGER_OFF = 4.2, 17.5
SCREW_PITCH, SCREW_D, HEAD_D, FLOOR = 45.0, 3.4, 6.6, 5.5
SEAT_ZC, SEAT_GAP = 36.0, 5.0       # z of the camera back face's centre; plastic between the saddle and the seat's lower edge
Y_BLOCK = 30.0                      # half width of the seat block (between the pockets; the camera overhangs it to +-45)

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
    finger = (cyl(R + TAPE + 1.0, JAW["z0"], JAW["z1"]) - cyl(JAW["r_in"], JAW["z0"] - 1, JAW["z1"] + 1)) ^ w(a0, a1, JAW["z0"], JAW["z1"])
    plate = (cyl(R + TAPE + 14.0, Z0, Z1) - cyl(R + TAPE, Z0 - 1, Z1 + 1)) ^ w(LAND - 4.0, JAW["a1"], Z0, Z1)
    return finger + plate


def main():
    seat_z0 = SEAT_ZC - u[2] * CAM_H / 2                 # lower edge of the camera's back face
    seat_x0 = R + TAPE + WALL + SEAT_GAP
    seat_x = lambda z: seat_x0 + math.tan(t) * (z - seat_z0)
    yb = (R + TAPE) * math.sin(math.radians(LAND))       # the body's flanks: flat, at y = +-yb
    block = prism([(40.0, Z0), (seat_x0, Z0), (seat_x0, seat_z0), (seat_x(Z1), Z1), (40.0, Z1)], -yb, yb) - cyl(R + TAPE, Z0 - 1, Z1 + 1)
    x_cap = seat_x(seat_z0 + u[2] * CAM_H) + 3.0         # no further forward than the camera's back face needs (a steep tilt made a long nose)
    block = block ^ mf.Manifold.cube([x_cap, 200.0, 200.0]).translate([0.0, -100.0, -50.0])
    body = block + jaw(+1)                               # the left jaw is part of the body
    loose = jaw(-1) - mf.Manifold.cube([200.0, 200.0, 200.0]).translate([0.0, -yb - CLAMP["gap"], -50.0])   # the right jaw stops short of the flank
    cy = lambda y0, y1, r: mf.Manifold.cylinder(abs(y1 - y0), r, r, 48).rotate([-90.0, 0.0, 0.0]).translate([CLAMP["x"], min(y0, y1), CLAMP["z"]])
    ymin = float(np.asarray(loose.to_mesh().vert_properties)[:, 1].min())
    loose -= cy(ymin - 1, -yb + 1, CLAMP["clear_d"] / 2)                         # clearance hole through the loose jaw
    body -= cy(-yb - 0.1, -yb + 11.0, CLAMP["pilot_d"] / 2)                      # pilot hole in the body's right flank
    back_c = np.array([seat_x0, 0.0, seat_z0]) + u * CAM_H / 2
    origin = np.array([back_c[0], IMAGER_OFF, back_c[2]]) + a * (CAM_D - ORIGIN_BEHIND_GLASS)
    holes = []
    for s in (-1, 1):
        p = back_c + np.array([0, s * SCREW_PITCH / 2, 0])
        body -= cyl_along(p + a * 2.0, -a, SCREW_D / 2, 60.0)
        body -= cyl_along(p - a * FLOOR, -a, HEAD_D / 2, 60.0)
        holes.append(p.round(2).tolist())
    assert body.status() == mf.Error.NoError
    mesh = body.to_mesh(); tm = trimesh.Trimesh(np.asarray(mesh.vert_properties)[:, :3], np.asarray(mesh.tri_verts), process=True)
    assert tm.is_watertight, "not watertight"
    # fit check against the measured ring: no point of a part inside the ring's surface
    M = np.load(os.path.join(HERE, "ring_map.npz")); Rm, angs, zs = M["R"], M["angs"], M["zs"]
    def check(part):
        P = part.sample(60000); r = np.hypot(P[:, 0], P[:, 1]); ang = np.degrees(np.arctan2(P[:, 1], P[:, 0]))
        ok = ~((np.abs(ang) > POCKET["a0"] - 0.6) & (np.abs(ang) < POCKET["a0"] + 0.6))      # the map's 0.5 deg cells straddle the pocket wall
        surf = Rm[np.clip(np.round((P[:, 2] - zs[0]) / 0.5).astype(int), 0, len(zs) - 1), np.clip(np.round((ang - angs[0]) / 0.5).astype(int), 0, len(angs) - 1)]
        g = (r - surf)[ok]; return float(g[np.isfinite(g)].min())
    gap_body = check(tm); assert gap_body > 0.15, "the body cuts into the ring by %.2f mm" % -gap_body
    lm_ = loose.to_mesh(); lt = trimesh.Trimesh(np.asarray(lm_.vert_properties)[:, :3], np.asarray(lm_.tri_verts), process=True)
    assert lt.is_watertight and check(lt) > 0.15, "loose jaw: %.2f" % check(lt)
    tm.export(os.path.join(HERE, "waist_mount_body_robot_frame.stl")); lt.export(os.path.join(HERE, "waist_mount_jaw_robot_frame.stl"))
    trimesh.util.concatenate([tm, lt]).export(os.path.join(HERE, "waist_mount_robot_frame.stl"))      # both, as fitted (for renders)
    for nm, part in (("body", tm), ("jaw", lt)):
        # print orientation (2026-11-27): the body upside down (its flat 18.5 cm2 top face on the bed: 1.1 cm2 needs support
        # instead of 14.3 as it sits); the jaw as it sits (0.56 cm2; its best alternative, on its side, puts the clamp load across layers)
        pr = part.copy()
        if nm == "body": pr.apply_transform(trimesh.transformations.rotation_matrix(math.pi, [1, 0, 0]))
        pr.apply_translation([0, 0, -pr.bounds[0][2]]); pr.export(os.path.join(HERE, "waist_mount_%s_print.stl" % nm))
    open_frac = 1 - (JAW["a1"] - POCKET["a0"]) / (POCKET["a1"] - POCKET["a0"])
    summ = dict(frame="waist_yaw_link (turns with the waist yaw joint); origin 67.1 mm above the pelvis origin", pitch_deg=PITCH,
                depth_origin_waist_yaw_mm=origin.round(2).tolist(), depth_origin_pelvis_mm_at_zero_yaw=(origin + [0, 0, 67.1]).round(2).tolist(),
                camera_back_centre_mm=back_c.round(2).tolist(), screw_holes_on_seat_mm=holes,
                screw="2 x M3 x 8 socket head from behind the seat, fitted before the part goes on the ring; %.1f mm of plastic under the head" % FLOOR,
                clamp="1 x M3 x 16 self-tapping (or a heat-set insert) through the loose right jaw into the body, driven from the robot's right", pocket_left_open=round(open_frac, 2),
                volume_cm3=round((tm.volume + lt.volume) / 1000, 1), mass_g_pla_100pct=round((tm.volume + lt.volume) / 1000 * 1.24, 0),
                size_mm=(tm.bounds[1] - tm.bounds[0]).round(1).tolist(), z_range_mm=[Z0, Z1], land_half_angle_deg=LAND,
                fit_gap_mm=TAPE, clearance_min_mm=round(gap_body, 2), pockets=POCKET, jaws=JAW, clamp_screw=CLAMP)
    json.dump(summ, open(os.path.join(HERE, "waist_mount_summary.json"), "w"), indent=1); print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
