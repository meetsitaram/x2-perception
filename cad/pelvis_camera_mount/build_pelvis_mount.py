"""Pelvis-front mount for the Intel RealSense D435 on the AgiBot X2 Ultra (user, 2026-11-26: a lower camera, as the SSR paper's
waist camera: closer to the ground, and not blocked by things the robot carries).

One printed block. Its back follows the pelvis front shell below the panel seam (taped, 3M VHB 1.1 mm); its front is a flat seat
for the camera's back face, which screws on with two M3 screws from the block's top face. Camera pose (pelvis frame, x forward,
y left, z up): camera body on the centreline, depth origin (left imager) 17.5 mm to the robot's left at O, optical axis PITCH deg below horizontal, no roll or yaw.

    PYTHONPATH=<dir with manifold3d> python build_pelvis_mount.py      # writes the STLs and pelvis_mount_summary.json here

Shell shape: pelvis_shell_map.npz, the front surface x(y, z) of the pelvis visual mesh at 1 mm (ray cast in MuJoCo).
On that mesh: panel seam (a groove) at z = 0; lowest vent holes from z = +6; slots in the lower panel at y = +-16 and +-56
below z = -19. The block stays between: top face at z = -2, feet between the slots.
"""
import json, math, os
import numpy as np
import trimesh
import manifold3d as mf

HERE = os.path.dirname(os.path.abspath(__file__))
PITCH = 60.0                    # deg below horizontal (docs/findings: best coverage of ACP's scans from this height)
TAPE = 1.1                      # mm, VHB thickness left between the block and the shell
Z_TOP, Z_BAND, Z_FOOT = -2.0, -18.0, -40.0      # block top; bottom of the full-width band; bottom of the feet
Y_MIN, Y_MAX = -52.0, 52.0                      # block width (the camera body spans y -45 .. 45)
BODY_Y = 0.0                                    # camera body centred: 38 mm or more to the thighs in normal motion (offset to the
                                                # right as on the chest, a raised right thigh hit it); the depth origin is then at y = +17.5
FEET = [(-47.0, -25.0), (-9.0, 9.0), (25.0, 47.0)]   # y ranges of the feet, between the slots
SEAT_Z0, SEAT_GAP = -17.0, 6.0                  # z of the camera back face's lower edge; block thickness there
CAM_L, CAM_H, CAM_D = 90.0, 25.0, 25.0          # D435 body
ORIGIN_BEHIND_GLASS, IMAGER_OFF = 4.2, 17.5     # depth origin 4.2 mm behind the front glass; left imager 17.5 mm from the body centre
SCREW_PITCH, SCREW_D, HEAD_D, FLOOR = 45.0, 3.4, 6.6, 5.5   # two M3 on the camera back; material left under the screw head

t = math.radians(PITCH)
a = np.array([math.cos(t), 0.0, -math.sin(t)])          # optical axis
u = np.array([math.sin(t), 0.0, math.cos(t)])           # image up


def shell():
    d = np.load(os.path.join(HERE, "pelvis_shell_map.npz")); X, ys, zs = d["X"].copy(), d["ys"], d["zs"]
    X[X < 40] = np.nan                                   # rays that went through a vent hole
    for i in range(len(zs)):                             # fill gaps along y
        ok = ~np.isnan(X[i])
        if ok.sum() >= 2: X[i] = np.interp(ys, ys[ok], X[i][ok])
    return X, ys, zs


def shell_solid(X, ys, zs, gap):
    """Everything behind the shell surface moved out by the tape gap, as a closed solid (to cut the block's back with)."""
    nz, ny = X.shape
    F = np.stack((X + gap, np.broadcast_to(ys, X.shape), np.broadcast_to(zs[:, None], X.shape)), -1).reshape(-1, 3)
    B = F.copy(); B[:, 0] = 20.0
    V = np.concatenate((F, B)); f = lambda i, j: i * ny + j; b = lambda i, j: nz * ny + i * ny + j
    T = []
    for i in range(nz - 1):
        for j in range(ny - 1):
            T += [(f(i, j), f(i, j + 1), f(i + 1, j + 1)), (f(i, j), f(i + 1, j + 1), f(i + 1, j)),
                  (b(i, j), b(i + 1, j + 1), b(i, j + 1)), (b(i, j), b(i + 1, j), b(i + 1, j + 1))]
    for j in range(ny - 1):
        T += [(f(0, j), b(0, j), b(0, j + 1)), (f(0, j), b(0, j + 1), f(0, j + 1)),
              (f(nz - 1, j), b(nz - 1, j + 1), b(nz - 1, j)), (f(nz - 1, j), f(nz - 1, j + 1), b(nz - 1, j + 1))]
    for i in range(nz - 1):
        T += [(f(i, 0), f(i + 1, 0), b(i + 1, 0)), (f(i, 0), b(i + 1, 0), b(i, 0)),
              (f(i, ny - 1), b(i + 1, ny - 1), f(i + 1, ny - 1)), (f(i, ny - 1), b(i, ny - 1), b(i + 1, ny - 1))]
    m = mf.Manifold(mf.Mesh(vert_properties=V.astype(np.float32), tri_verts=np.array(T, np.uint32)))
    assert m.status() == mf.Error.NoError and m.volume() > 0, (m.status(), m.volume())
    return m


def prism(poly_xz, y0, y1):
    """(x, z) polygon, counter-clockwise, extruded from y0 to y1."""
    p = mf.CrossSection([np.array(poly_xz, np.float64)]).extrude(y1 - y0)
    return p.transform(np.array([[1, 0, 0, 0], [0, 0, -1, y1], [0, 1, 0, 0]], np.float64))   # (X, Y, Z) -> (X, y1 - Z, Y)


def cyl_along(p0, direction, r, length):
    c = mf.Manifold.cylinder(length, r, r, 48)                    # along +z from the origin
    k = np.array(direction, float); k /= np.linalg.norm(k)
    ang = math.degrees(math.atan2(k[0], k[2]))                    # rotate about y: z -> (sin, 0, cos)
    return c.rotate([0.0, ang, 0.0]).translate(list(map(float, p0)))


def main():
    X, ys, zs = shell()
    xs_band = float(np.nanmax(X[(zs >= SEAT_Z0 - 0.5) & (zs <= SEAT_Z0 + 0.5)][:, np.abs(ys) < 30]))
    seat_x0 = xs_band + TAPE + SEAT_GAP                                # x of the seat's lower edge
    seat_x = lambda z: seat_x0 + math.tan(t) * (z - SEAT_Z0)           # the seat plane (normal = a)
    body = prism([(40, Z_BAND), (seat_x0, Z_BAND), (seat_x0, SEAT_Z0), (seat_x(Z_TOP), Z_TOP), (40, Z_TOP)], Y_MIN, Y_MAX)
    for y0, y1 in FEET:
        body += prism([(40, Z_FOOT), (seat_x0 - 1.0, Z_FOOT), (seat_x0 - 1.0, Z_BAND), (40, Z_BAND)], y0, y1)
    body -= shell_solid(X, ys, zs, TAPE)
    # camera frame: back face centre, depth origin
    back_c = np.array([seat_x0, BODY_Y, SEAT_Z0]) + u * CAM_H / 2
    origin = np.array([back_c[0], BODY_Y + IMAGER_OFF, back_c[2]]) + a * (CAM_D - ORIGIN_BEHIND_GLASS)
    holes = []
    for s in (-1, 1):
        p = back_c + np.array([0, s * SCREW_PITCH / 2, 0])
        body -= cyl_along(p + a * 2.0, -a, SCREW_D / 2, 60.0)
        body -= cyl_along(p - a * FLOOR, -a, HEAD_D / 2, 60.0)
        holes.append(p.round(2).tolist())
    assert body.status() == mf.Error.NoError
    mesh = body.to_mesh(); tm = trimesh.Trimesh(np.asarray(mesh.vert_properties)[:, :3], np.asarray(mesh.tri_verts), process=True)
    assert tm.is_watertight, "not watertight"
    tm.export(os.path.join(HERE, "pelvis_mount_robot_frame.stl"))          # pelvis frame, mm
    pr = tm.copy(); pr.apply_transform(trimesh.transformations.rotation_matrix(math.pi, [1, 0, 0]))   # top face down
    pr.apply_translation([-pr.bounds[0][0], -pr.bounds[0][1], -pr.bounds[0][2]])
    pr.export(os.path.join(HERE, "pelvis_mount_print.stl"))
    n = pr.face_normals; down = n[:, 2] < -0.01; ang = np.degrees(np.arccos(np.clip(-n[down, 2], -1, 1)))   # 0 = facing straight down
    onbed = pr.triangles_center[down][:, 2] < 0.05
    over = float(pr.area_faces[down][(~onbed) & (ang < 45)].sum())           # faces off the bed that are flatter than 45 deg from horizontal
    # taped area: block faces within 0.3 mm of the shell + tape surface
    c = tm.triangles_center; ji = np.clip(np.searchsorted(ys, c[:, 1]), 0, len(ys) - 1); ii = np.clip(np.searchsorted(zs, c[:, 2]), 0, len(zs) - 1)
    pad = float(tm.area_faces[np.abs(c[:, 0] - (X[ii, ji] + TAPE)) < 0.4].sum())
    summ = dict(pitch_deg=PITCH, depth_origin_pelvis_mm=origin.round(2).tolist(), camera_back_centre_mm=back_c.round(2).tolist(),
                screw_holes_on_seat_mm=holes, screw="2 x M3 x 8 socket head from the top face; %.1f mm of plastic under the head" % FLOOR,
                volume_cm3=round(tm.volume / 1000, 1), mass_g_pla_100pct=round(tm.volume / 1000 * 1.24, 0),
                size_robot_frame_mm=(tm.bounds[1] - tm.bounds[0]).round(1).tolist(), print_size_mm=(pr.bounds[1] - pr.bounds[0]).round(1).tolist(),
                bed_contact_cm2=round(float(pr.area_faces[down][onbed].sum()) / 100, 1), overhang_needing_support_cm2=round(over / 100, 2),
                tape_area_cm2=round(pad / 100, 1), block_z_range_mm=[Z_FOOT, Z_TOP], block_y_range_mm=[Y_MIN, Y_MAX], feet_y_mm=FEET,
                seat_lower_edge_x_mm=round(seat_x0, 2), tape_mm=TAPE)
    json.dump(summ, open(os.path.join(HERE, "pelvis_mount_summary.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
