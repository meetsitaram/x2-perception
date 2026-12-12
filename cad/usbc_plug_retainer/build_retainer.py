"""USB-C plug retainer for the Intel RealSense D435 on the waist mount (user, 2026-12-08: "make a 3d print piece for me to fit
in usbc snugly into the camera connector"; photos: the D435's end face has a threaded hole each side of the USB-C port, the
USB Type-C screw-lock holes).

What it does: a U-shaped plate screws into those two holes (2 x M2 x 5 assumed, see HOLE_SPACING / M2_CLEAR); a tongue runs
out under the plug along its axis with a ladder of zip-tie slots. A zip tie through the slot just behind the plug's overmold,
around the cable neck, stops the plug from backing out and from rocking; the plate's U is open on the side towards the mount's
seat (only ~2-3 mm of camera face there in the photos). Works with any cable whose plug body (overmold) is at most
OVERMOLD_MAX_W wide and OVERMOLD_MAX_T thick.

Frame (mm): x along the line through the two holes, y up the end face (+y = towards the mount seat / the camera's back),
z out of the camera along the plug. The camera's end face is z = 0; the port centre is the origin.
Measure before printing: hole spacing centre to centre (assumed 15.0, the USB-C locking spec), the screw thread (M2 assumed),
the plug body's width / thickness / length.

    PYTHONPATH=<manifold3d, trimesh> python build_retainer.py
"""
import json, os
import numpy as np
import manifold3d as mf
import trimesh

P = dict(
    HOLE_SPACING=float(os.environ.get("HOLE_SPACING", 15.0)),   # centre to centre of the two screw-lock holes
    M2_CLEAR=2.4,            # M2 clearance hole
    PAD_R=2.4,               # pad radius around each hole (screw head M2: ~3.8 mm across)
    PLATE_T=2.2,             # plate thickness (between camera face and screw head; the plug's body sits in the opening, not on it)
    OVERMOLD_MAX_W=float(os.environ.get("OVERMOLD_MAX_W", 10.8)),  # widest plug body that fits between the screw heads
    OVERMOLD_MAX_T=float(os.environ.get("OVERMOLD_MAX_T", 7.0)),
    BAR_H=2.0,               # bar under the opening
    TONGUE_L=30.0, TONGUE_W=10.0, TONGUE_T=2.6,
    SLOT_W=3.2, SLOT_D=1.7,  # zip-tie slot (ties up to 2.8 mm wide, 1.2 mm thick)
    SLOT_Z0=10.0, SLOT_PITCH=5.0, SLOT_N=4,
)


def box(x0, x1, y0, y1, z0, z1):
    return mf.Manifold.cube([x1 - x0, y1 - y0, z1 - z0]).translate([x0, y0, z0])


def cyl_z(x, y, r, z0, z1, n=48):
    return mf.Manifold.cylinder(z1 - z0, r, r, n).translate([x, y, z0])


def build(p):
    hx = p["HOLE_SPACING"] / 2
    half_w = p["OVERMOLD_MAX_W"] / 2 + 0.2           # opening for the plug body
    y_bot = -(p["OVERMOLD_MAX_T"] / 2 + 0.2)          # top of the bar = under the plug body
    y_bar0 = y_bot - p["BAR_H"]
    t = p["PLATE_T"]
    plate = box(-hx, hx, y_bar0, y_bot, 0, t)                                  # bar under the opening
    for s in (-1, 1):
        plate = plate + cyl_z(s * hx, 0, p["PAD_R"], 0, t)                     # pad round each hole
        x0, x1 = sorted((s * (hx - p["PAD_R"]), s * (hx + p["PAD_R"])))
        plate = plate + box(x0, x1, y_bar0, 0, 0, t)                           # pad down to the bar
    plate = plate - box(-half_w, half_w, y_bot, 20, -1, t + 1)                 # the U opening, open towards +y
    for s in (-1, 1):
        plate = plate - cyl_z(s * hx, 0, p["M2_CLEAR"] / 2, -1, t + 1)
    # tongue under the plug, along +z, its top face level with the bar's top (= just under the plug body)
    tw = p["TONGUE_W"] / 2
    tongue = box(-tw, tw, y_bot - p["TONGUE_T"], y_bot, 0, p["TONGUE_L"])
    part = plate + tongue
    if y_bot - p["TONGUE_T"] > y_bar0:                                         # gusset where the tongue meets the bar
        part = part + box(-tw, tw, y_bar0, y_bot, 0, 6.0)
    for k in range(p["SLOT_N"]):                                               # zip-tie slots through the tongue (along y)
        z = p["SLOT_Z0"] + k * p["SLOT_PITCH"]
        for x0 in (-tw + 1.5, tw - 1.5 - p["SLOT_D"]):
            part = part - box(x0, x0 + p["SLOT_D"], y_bot - p["TONGUE_T"] - 1, y_bot + 1, z, z + p["SLOT_W"])
    return part, dict(y_bot=y_bot, y_bar0=y_bar0, half_w=half_w)


def to_tm(m):
    g = m.to_mesh()
    return trimesh.Trimesh(np.asarray(g.vert_properties)[:, :3], np.asarray(g.tri_verts), process=True)


if __name__ == "__main__":
    out = os.path.dirname(os.path.abspath(__file__))
    part, info = build(P)
    tm = to_tm(part)
    tm.export(os.path.join(out, "usbc_retainer_camera_frame.stl"))
    # print orientation: tongue's underside on the bed (the bending load runs along the layers), plate standing up
    pr = tm.copy()
    pr.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))   # y -> z
    pr.apply_translation(-pr.bounds[0])
    pr.export(os.path.join(out, "usbc_retainer_print.stl"))
    s = dict(params=P, info=info, volume_cm3=round(tm.volume / 1000, 2), watertight=bool(tm.is_watertight),
             bounds_camera_frame=np.round(tm.bounds, 2).tolist(), print_size=np.round(pr.extents, 2).tolist())
    json.dump(s, open(os.path.join(out, "usbc_retainer_summary.json"), "w"), indent=1)
    print(json.dumps(s, indent=1))
