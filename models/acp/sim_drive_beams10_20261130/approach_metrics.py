"""The approach charts as numbers (user, 2026-11-30: "summarize those plots as numbers that you can evaluate on later").
Reads the approach_replay.npz that plot_approach.py writes next to its chart (same replay, checked against renders), plus the
recording for the pelvis speed. Per 4x4, per foot (lead = the foot whose toe front passes the far face first):

  hit_face        foot touched the 4x4's NEAR face (mostly horizontal normal, contact x < beam centre: walked into it)
  hit_before_lift it touched the near face before its crossing swing began (walked into the beam)
  hit_z_cm        lowest near-face contact height (cm above the floor)
  hit_far_face    foot touched the FAR (back) face (contact x > beam centre): it came down short behind the beam
  land_short_top  foot touched the far half of the top after its swing apex (coming down on the far edge)
  land_short      hit_far_face or land_short_top (2026-11-30: a different fault from walking into the near face; MIXED, not BAD)
  hit_face_any    any face contact, near or far (the pre-2026-11-30 meaning of hit_face)
  stance_gap_cm   toe-front-to-face distance of its last floor stance before it crossed (negative = toe past the face line)
  liftoff_gap_cm  toe-front-to-face distance where its crossing swing left the floor
  clear_cm        lowest point of the foot (collision spheres) over the beam top while above the beam's footprint
  top_touch       foot touched the 4x4's top other than a land-short far-edge touch (near-edge scrape, rising foot)
  land_cm         toe-front distance beyond the far face where it landed
  pen_mm          deepest penetration into the 4x4
Plus per beam: approach speed (pelvis, 0.8-0.2 m before the beam), clean (no contact by either foot).
Pass criteria used for summaries (the user's: no foot may touch the beam before lifting; the swing must start from well back):
  clean = no contact of any kind by either foot; ok_stance = stance_gap_cm >= 15 for both feet.
    python approach_metrics.py REC_DIR            (after plot_approach.py has written REC_DIR/approach_replay.npz)
Writes REC_DIR/approach_metrics.json and prints a table + summary."""
import glob
import json
import os
import sys

import numpy as np

BEAMS = [1.0 + 1.5 * k for k in range(10)]
HW, TOP = 0.0445, 0.089


def split_contacts(cx, ck, cs, bx, apex):
    """Contact classes for one foot at one beam (2026-11-30). cx / ck / cs: contact x, kind ('face' / 'top'), sample index; apex: sample
    of the foot's highest lowest-point in the beam window. Returns boolean masks (near_face, far_face, land_short_top, other_top).
    Near face = face contact with x < beam centre (normal facing the approach); far face = x >= centre; land-short top = a top
    contact on the far half (x >= centre) at or after the apex (the foot coming down onto the far edge)."""
    cx, ck, cs = np.asarray(cx, float), np.asarray(ck), np.asarray(cs)
    face, top, far = ck == "face", ck == "top", cx >= bx
    ls_top = top & far & (cs >= apex)
    return face & ~far, face & far, ls_top, top & ~ls_top


def main():
    rd = sys.argv[1]
    z = np.load(os.path.join(rd, "approach_replay.npz"))
    t, tip, heel, low, floor = z["t"], z["tip"], z["heel"], z["low"], z["floor"].astype(bool)
    cons, kind = z["cons"], z["cons_kind"]
    R = [np.load(f) for f in sorted(glob.glob(os.path.join(rd, "sim_record_*.npz")))]
    rt = np.concatenate([r["t"] for r in R]); rx = np.concatenate([r["qpos"][:, 0] for r in R]); o = np.argsort(rt); rt, rx = rt[o], rx[o]
    rows = []
    for k, bx in enumerate(BEAMS):
        face_x, far_x = bx - HW, bx + HW
        # this beam's samples: from both feet behind it (0.6 m) to both landed 0.6 m beyond
        sel = np.where((tip[:, :, 0].min(1) > face_x - 0.8) & (heel[:, :, 0].max(1) < far_x + 0.8))[0]
        if not len(sel):
            continue
        a, b = sel[0], sel[-1]
        cross = []
        for f in (0, 1):
            past = np.where(tip[a:b, f, 0] > far_x)[0]
            cross.append(a + past[0] if len(past) else None)
        if None in cross:
            continue
        lead = 0 if cross[0] <= cross[1] else 1
        r = dict(beam=k + 1)
        i = np.where((rx > bx - 0.8) & (rx < bx - 0.2))[0]
        r["approach_mps"] = round(float((rx[i[-1]] - rx[i[0]]) / (rt[i[-1]] - rt[i[0]])), 2) if len(i) > 10 else None
        for f, nm in ((lead, "lead"), (1 - lead, "trail")):
            c = cons[(cons[:, 1] == f) & (cons[:, 0] >= a) & (cons[:, 0] <= b) & (np.abs(cons[:, 2] - bx) < 0.15)]
            ck = kind[(cons[:, 1] == f) & (cons[:, 0] >= a) & (cons[:, 0] <= b) & (np.abs(cons[:, 2] - bx) < 0.15)]
            apex = a + int(np.argmax(low[a:b + 1, f]))
            nf, ff, lt, ot = split_contacts(c[:, 2], ck, c[:, 0], bx, apex)
            fc, tc = c[nf], c[ot]
            # crossing swing: the floor-off segment containing the moment the toe front passes the far face
            n = cross[f]
            s = n
            while s > a and not floor[s - 1, f]:
                s -= 1
            stance = np.where(floor[a:s, f])[0]
            st = a + stance[-1] if len(stance) else a
            e = n
            while e < b and not floor[e, f]:
                e += 1
            over = (tip[s:e, f, 0] > face_x) & (heel[s:e, f, 0] < far_x)
            r[nm] = dict(side="left" if f == 0 else "right",
                         hit_face=bool(len(fc)), hit_before_lift=bool(len(fc) and fc[:, 0].min() < s),
                         hit_z_cm=round(float(fc[:, 3].min()) * 100, 1) if len(fc) else None,
                         stance_gap_cm=round(float(face_x - tip[st, f, 0]) * 100, 1),
                         liftoff_gap_cm=round(float(face_x - tip[s, f, 0]) * 100, 1),
                         clear_cm=round(float((low[s:e, f][over].min() - TOP) * 100), 1) if over.any() else None,
                         top_touch=bool(len(tc)),
                         hit_far_face=bool(ff.any()), land_short_top=bool(lt.any()), land_short=bool(ff.any() or lt.any()),
                         land_short_z_cm=round(float(c[ff | lt, 3].min()) * 100, 1) if (ff | lt).any() else None,
                         hit_face_any=bool((nf | ff).any()),
                         land_cm=round(float(tip[min(e, b), f, 0] - far_x) * 100, 1),
                         pen_mm=round(float(-c[:, 4].min()) * 1000, 1) if len(c) else 0.0)
        r["clean"] = not any(r[x]["hit_face"] or r[x]["top_touch"] or r[x]["land_short"] for x in ("lead", "trail"))
        r["ok_stance"] = all(r[x]["stance_gap_cm"] >= 15 for x in ("lead", "trail"))
        rows.append(r)
    json.dump(rows, open(os.path.join(rd, "approach_metrics.json"), "w"), indent=1)
    h = "beam  v m/s | LEAD side stance lift-off clear  face(before lift) top short | TRAIL side stance lift-off clear  face(before lift) top short | clean"
    print(h)
    for r in rows:
        L, T = r["lead"], r["trail"]
        f = lambda d: "%-5s %6.1f %8.1f %6s  %-3s(%-3s) %-3s %-3s" % (d["side"], d["stance_gap_cm"], d["liftoff_gap_cm"], "-" if d["clear_cm"] is None else "%.1f" % d["clear_cm"],
                                                          "YES" if d["hit_face"] else "no", "yes" if d["hit_before_lift"] else "no", "YES" if d["top_touch"] else "no", "YES" if d["land_short"] else "no")
        print("%-4d  %5s | %s | %s | %s" % (r["beam"], r["approach_mps"], f(L), f(T), "YES" if r["clean"] else "no"))
    n = len(rows)
    med = lambda key, who: float(np.median([r[who][key] for r in rows if r[who][key] is not None]))
    print("SUMMARY (%d beams): clean %d/%d | lead near-face hits %d, before its lift %d | trail near-face hits %d, before its lift %d | land short lead %d trail %d | top touches %d | "
          "stance >= 15 cm both feet %d/%d | median stance gap lead %.1f trail %.1f cm | median lift-off gap lead %.1f trail %.1f cm | "
          "median clearance lead %.1f trail %.1f cm" % (
              n, sum(r["clean"] for r in rows), n, sum(r["lead"]["hit_face"] for r in rows), sum(r["lead"]["hit_before_lift"] for r in rows),
              sum(r["trail"]["hit_face"] for r in rows), sum(r["trail"]["hit_before_lift"] for r in rows),
              sum(r["lead"]["land_short"] for r in rows), sum(r["trail"]["land_short"] for r in rows),
              sum(r["lead"]["top_touch"] or r["trail"]["top_touch"] for r in rows), sum(r["ok_stance"] for r in rows), n,
              med("stance_gap_cm", "lead"), med("stance_gap_cm", "trail"), med("liftoff_gap_cm", "lead"), med("liftoff_gap_cm", "trail"),
              med("clear_cm", "lead"), med("clear_cm", "trail")))


if __name__ == "__main__":
    main()
