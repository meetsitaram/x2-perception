"""S5 extra NIST r3 training routes (2026-12-07, coordinator: wedges + B1/B2 stations at a fair share in S5's DAgger data).
Adds to kit_S/nist_routes_r1.json (80 stairs / 20 curbs / 20 wedges):
  wedges   k 020..   : the same random crossings as nist_routes.make("wedges") (new seed)
  wstation k 000..   : a B1- or B2-like station on the ramps with a turn in place (3 x ~44 deg, +-8 deg jitter, 70 % the eval's turn
                       direction), positions jittered +-0.12 / +-0.08 m, heading +-20 deg, then off the ramps to a station.
                       Own route files, seeds 7000+; never the eval waypoint list or seeds 2000-2049.
    python nist_routes_s5.py N_WEDGES N_STATIONS SEED OUT_DIR  -> prints the list as JSON
"""
import copy, json, math, pathlib, random, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import nist_routes as NR  # noqa: E402

wp, yaw_to = NR.wp, NR.yaw_to


def station(rng):
    b1 = rng.random() < 0.5
    if b1:   # B1 region (ramps' far end, back side); eval: heading 2, turn right
        sx, sy = rng.uniform(3.9, 4.3), rng.uniform(1.55, 2.0)
        px, py = 5.58 + rng.uniform(-0.12, 0.12), 1.87 + rng.uniform(-0.08, 0.08)
        h0 = 2.0 + rng.uniform(-20, 20); d = -1 if rng.random() < 0.7 else 1
        mid = (5.0 + rng.uniform(-0.2, 0.2), 1.85 + rng.uniform(-0.1, 0.1))
        exit_ = [wp("ramps, diagonal", 5.0 + rng.uniform(-0.2, 0.2), 1.2 + rng.uniform(-0.2, 0.2), "ramps"),
                 wp("off the ramps", rng.uniform(3.8, 4.1), rng.uniform(0.6, 1.0), "ramps", hold=0.5, kind="station")]
    else:    # B2 region (ramps' start, front side); eval: heading -136.7, turn left
        sx, sy = rng.uniform(5.3, 5.8), rng.uniform(1.0, 1.5)
        px, py = 4.49 + rng.uniform(-0.12, 0.12), 0.72 + rng.uniform(-0.08, 0.08)
        h0 = -136.7 + rng.uniform(-20, 20); d = 1 if rng.random() < 0.7 else -1
        mid = ((sx + px) / 2 + rng.uniform(-0.15, 0.15), (sy + py) / 2 + rng.uniform(-0.15, 0.15))
        exit_ = [wp("ramps, front side", 5.45 + rng.uniform(-0.2, 0.2), 0.62 + rng.uniform(-0.1, 0.1), "ramps", hold=0.5, kind="station")]
    spawn = [sx, sy, yaw_to((sx, sy), mid) + rng.uniform(-15, 15)]
    W = [wp("ramps, toward the station", mid[0], mid[1], "ramps"), wp("ramp station", px, py, "ramps", heading=round(h0, 1), hold=1.0, kind="station")]
    h = h0
    for i in range(3):
        h += d * (44.0 + rng.uniform(-8, 8))
        t = wp("ramp station, turn %d/3" % (i + 1), px, py, "ramps", heading=round((h + 180) % 360 - 180, 1), hold=0.3, kind="turn")
        t["heading_tol_deg"] = 20.0; W.append(t)
    return [round(v, 3) for v in spawn], W + exit_


def main():
    nw, nst, seed, out = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), pathlib.Path(sys.argv[4])
    base = json.load(open(out / "route.json")); rng = random.Random(seed); names = []
    for fam, n, k0 in (("wedges", nw, 20), ("wstation", nst, 0)):
        for k in range(k0, k0 + n):
            r = copy.deepcopy(base)
            r["name"] = "student training route %s %d (seed %d; not the eval route)" % (fam, k, seed)
            r["spawn"], r["waypoints"] = NR.make("wedges", rng) if fam == "wedges" else station(rng)
            used = [w["section"] for w in r["waypoints"]]
            r["sections"] = [x for x in base["sections"] if x in used]
            if "headline_sections" in r:
                r["headline_sections"] = [x for x in r["headline_sections"] if x in used]
            for key in ("vary", "zones", "beams"):
                r.pop(key, None)
            f = "route_stu_%s_%03d.json" % (fam, k)
            assert not (out / f).exists(), f
            json.dump(r, open(out / f, "w"), indent=1); names.append([fam, f])
    print(json.dumps(names))


if __name__ == "__main__":
    main()
