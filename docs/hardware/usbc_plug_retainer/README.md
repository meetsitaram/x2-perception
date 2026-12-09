# USB-C plug retainer for the D435 (waist mount)

Why: the D435's depth froze on the stairs because of USB errors (`docs/findings/D435_FREEZES_20261208.md`); the plug must not
rock or back out when the robot steps hard (user, 2026-12-08: "make a 3d print piece for me to fit in usbc snugly into the
camera connector").

How it works: a small U-shaped plate screws into the two threaded screw-lock holes either side of the D435's USB-C port. The
plug body sits in the U (open towards the mount seat, where the camera face has only ~2-3 mm). A tongue runs out under the plug
with 4 pairs of zip-tie slots (at 10, 15, 20, 25 mm from the camera face). A zip tie through the pair just behind the plug body,
around the cable neck, keeps the plug pushed in and stops it rocking. Works with any cable whose plug body is at most
10.8 x 7.0 mm (width x thickness); wider plug bodies hit the screw heads.

| File | What |
|---|---|
| `usbc_retainer_print.stl` | print this: tongue flat on the bed, plate standing up (19.8 x 30.0 x 8.7 mm, 0.8 cm3) |
| `usbc_retainer_camera_frame.stl` | the same part in the camera frame (end face at z = 0, port centre at the origin) |
| `usbc_retainer_sections.png` | dimensioned front and side sections |
| `build_retainer.py` | the parametric model (`HOLE_SPACING`, `OVERMOLD_MAX_W`, `OVERMOLD_MAX_T` from the environment) |

## Check before printing (assumed, not measured)

- Hole spacing centre to centre: **15.0 mm** (the USB Type-C locking standard). Measure it; rebuild with
  `HOLE_SPACING=<mm>` if different.
- Thread: **M2** (try an M2 screw by hand; it must start without force).
- Your plug body: width <= 10.8 mm, thickness <= 7.0 mm.

## Print and fit

- PETG or PLA, 0.2 mm layers, 100 % infill (small part), no supports in the given orientation.
- 2 x M2 x 5 screws (M2 x 4 if the holes are shallow; do not force a longer screw).
- Plug in the cable fully, put the plate over the plug body, screw it in, then a small zip tie (<= 2.8 mm wide) up through
  one slot of the pair just behind the plug body, over the cable neck, down the other slot, closed under the tongue. Snug,
  not crushing. Cut the tail.
