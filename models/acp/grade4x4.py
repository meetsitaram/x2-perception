"""Grade every 4x4 crossing of a deploy-sim walk GOOD / MIXED / BAD with fixed rules (user, 2026-11-30: "we should see improvements
at each checkpoint - more of the bad ones turn into good ones as we progress"; the user's examples: g0.9 beam 7 GOOD, s3_v6z4 35,500
beam 3 BAD). Input: <walk dir>/approach_metrics.json (sim_drive_beams10_20261130/approach_metrics.py: per beam, lead / trail foot).

  GOOD  no near-face and no far-face contact by either foot (no land-short), lead last stance >= 15 cm, trail last stance >= 10 cm (or the trail lifts off >= 4 cm before
        the face; literal rule 5), sole over the top with clearance > 0 and no top touch (literal rule >= 1 cm)
  BAD   a NEAR-face contact before that foot's lift-off, or a last stance within 3 cm of the face (either foot)
  MIXED everything else, including land-short (far-face contact or a far-edge top touch while coming down)

2026-11-30 (v2): face contacts are split by side (approach_metrics.py split_contacts). Near face (x < beam centre, the face the robot
walks into) keeps the old meaning and rules; far-face contacts and far-edge top touches after the swing apex are 'land_short' (the
foot comes down short behind the beam: a different fault). Progress tables graded with the old rule (any face contact = face hit)
are kept as *_v1.md.

    python models/acp/grade4x4.py <walk dir> [<walk dir> ...] [--beams 2-7]
"""
import json
import os
import sys

# Calibrated on the user's examples (2026-11-30): the literal rule (trail lift-off >= 5 cm, clearance >= 1 cm) grades g0.9 beams 2-7
# 3 GOOD / 3 MIXED, beam 7 (the user's GOOD example) MIXED: its trail lifts 4.4 cm from the face, beam 2's lead clears the top by
# 0.3 cm without touching. Calibrated: trail lift-off >= 4 cm, clearance > 0 (no top touch). GRADE_LITERAL=1: the literal values.
LITERAL = os.environ.get("GRADE_LITERAL", "0") == "1"
LEAD_GOOD, TRAIL_GOOD, NEAR_BAD = 15.0, 10.0, 3.0
TRAIL_LIFT, CLEAR_GOOD = (5.0, 1.0) if LITERAL else (4.0, 0.0)


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def grade(row):
    L, T = row["lead"], row["trail"]
    sg = [_num(L.get("stance_gap_cm")), _num(T.get("stance_gap_cm"))]
    if L.get("hit_before_lift") or T.get("hit_before_lift") or any(s is not None and s < NEAR_BAD for s in sg):
        return "BAD"
    cl = [_num(L.get("clear_cm")), _num(T.get("clear_cm"))]
    tl = _num(T.get("liftoff_gap_cm"))
    good = (not L.get("hit_face") and not T.get("hit_face") and not L.get("land_short") and not T.get("land_short")
            and sg[0] is not None and sg[0] >= LEAD_GOOD
            and ((sg[1] is not None and sg[1] >= TRAIL_GOOD) or (tl is not None and tl >= TRAIL_LIFT))
            and all(c is not None and (c >= CLEAR_GOOD if LITERAL else c > CLEAR_GOOD) for c in cl)
            and not L.get("top_touch") and not T.get("top_touch"))
    return "GOOD" if good else "MIXED"


def grade_dir(d):
    rows = json.load(open(os.path.join(d, "approach_metrics.json")))
    return [(int(r["beam"]), grade(r)) for r in rows]


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    rng = None
    if "--beams" in sys.argv:
        a, b = sys.argv[sys.argv.index("--beams") + 1].split("-"); rng = range(int(a), int(b) + 1)
        args = [x for x in args if x != sys.argv[sys.argv.index("--beams") + 1]]
    for d in args:
        g = [(b, s) for b, s in grade_dir(d) if rng is None or b in rng]
        n = {k: sum(s == k for _, s in g) for k in ("GOOD", "MIXED", "BAD")}
        print("%-60s good %d mixed %d bad %d | %s" % (d[-60:], n["GOOD"], n["MIXED"], n["BAD"], " ".join("%d:%s" % (b, s[0]) for b, s in g)))


if __name__ == "__main__":
    main()
