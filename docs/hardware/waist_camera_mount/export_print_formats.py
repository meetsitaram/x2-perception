"""Write the print files in three formats from build_waist_mount.py's print STLs (2026-11-27: a printer "unable to parse the file"):
binary STL with a text header, centred on the bed origin, plain-text STL, and a core-spec 3MF. Each is read back.
    PYTHONPATH=<trimesh> python export_print_formats.py [PART ...]     # default: v1's body jaw; v2: body_v2 jaw_left_v2 jaw_right_v2"""
import os, struct, sys, zipfile
import numpy as np, trimesh
HERE = os.path.dirname(os.path.abspath(__file__))
for part in (sys.argv[1:] or ("body", "jaw")):
    f = os.path.join(HERE, "waist_mount_%s_print" % part)
    m = trimesh.load(f + ".stl"); c = m.bounds.mean(0); m.apply_translation([-c[0], -c[1], -m.bounds[0][2]]); m.fix_normals(); m.merge_vertices()
    tri = m.triangles.astype("<f4"); rec = np.zeros(len(tri), dtype=np.dtype([("n", "<3f4"), ("v", "<9f4"), ("a", "<u2")]))
    rec["n"] = m.face_normals; rec["v"] = tri.reshape(-1, 9)
    open(f + ".stl", "wb").write(("X2 waist camera mount - %s - binary STL, mm, print orientation" % part).encode().ljust(80, b" ") + struct.pack("<I", len(tri)) + rec.tobytes())
    with open(f + "_ascii.stl", "w") as o:
        o.write("solid waist_mount_%s\n" % part)
        for n, t in zip(m.face_normals, m.triangles):
            o.write(" facet normal %.6e %.6e %.6e\n  outer loop\n" % tuple(n) + "".join("   vertex %.6f %.6f %.6f\n" % tuple(v) for v in t) + "  endloop\n endfacet\n")
        o.write("endsolid waist_mount_%s\n" % part)
    V = "".join('<vertex x="%.5f" y="%.5f" z="%.5f"/>' % tuple(v) for v in m.vertices); T = "".join('<triangle v1="%d" v2="%d" v3="%d"/>' % tuple(t) for t in m.faces)
    with zipfile.ZipFile(f + ".3mf", "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", '<?xml version="1.0" encoding="UTF-8"?>\n<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/></Types>')
        z.writestr("_rels/.rels", '<?xml version="1.0" encoding="UTF-8"?>\n<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>')
        z.writestr("3D/3dmodel.model", '<?xml version="1.0" encoding="UTF-8"?>\n<model unit="millimeter" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02"><resources><object id="1" type="model" name="waist_mount_%s"><mesh><vertices>%s</vertices><triangles>%s</triangles></mesh></object></resources><build><item objectid="1"/></build></model>' % (part, V, T))
    a = trimesh.load(f + "_ascii.stl"); b = trimesh.load(f + ".stl")
    print(part, len(m.faces), "faces; read back: binary", b.is_watertight, "ascii", a.is_watertight, "; size mm", (m.bounds[1] - m.bounds[0]).round(1))
