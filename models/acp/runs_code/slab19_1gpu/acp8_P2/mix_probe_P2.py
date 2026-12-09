"""slab19P2 mix probe (CPU, no simulator): MIX_PROBE_P2 FLAGS_ENV DATA_CFG. For every family with weight > 0 in the final ACP_GOAL_FAM_W:
routes in the goal tiles (must be > 0), share of goal episodes (w / sum), and whether it is a foothold-cleanup family (ACP_SLAB_JITTER_FAMS),
a top-support family, an open-riser family, a pad family; families in the goal tiles with weight 0 listed. Prints MIX_P2_OK."""
import collections, json, re, sys
f = open(sys.argv[1]).read()
last = lambda k: (re.findall(r"(?:^|\s)%s=([^\s]*)" % k, f) or [""])[-1]   # noqa: E731
W = {a: float(b) for a, b in (x.split(":") for x in last("ACP_GOAL_FAM_W").split(",") if x)}
cfg = json.load(open(sys.argv[2])); gt = json.load(open(cfg["goal_tiles"]["file"]))
n = collections.Counter(t["family"] for t in gt["tiles"])
cl, ts, op = (set(last(k).split(",")) for k in ("ACP_SLAB_JITTER_FAMS", "ACP_SLAB_TOPSUP_FAMS", "ACP_SLAB_OPEN_FAMS"))
S = sum(v for v in W.values() if v > 0); bad = []
print("| family | weight | share % | tiles (routes) | cleanup | top support | open riser |\n|---|---|---|---|---|---|---|")
for k, v in sorted(W.items(), key=lambda x: -x[1]):
    if v <= 0:
        continue
    print("| %s | %g | %.1f | %d | %s | %s | %s |" % (k, v, 100 * v / S, n.get(k, 0), k in cl, k in ts, k in op))
    if n.get(k, 0) == 0:
        bad.append(k)
print("weight 0 with tiles:", sorted(k for k in n if W.get(k, 0) <= 0))
print("groups %:", {g: round(100 * sum(W.get(k, 0) for k in ks) / S, 1) for g, ks in dict(
    stairs_slab=("slab19", "slab19_stairs", "slab19_stairs_down", "nist_stairs", "garage_up", "garage_down"),
    beams_blocks=("ext_single_beams", "ext_beam_fields", "ext_blocks"), apparatus=("ext_app_nist", "ext_app_ours", "nist_curved"),
    wedges_ramps=("ext_wedges", "ext_wedge_field", "ext_rs_wedges", "ext_rs_slopes", "ext_slopes"), turns_flat=("turn180", "flat_turns", "flat_walk")).items()})
print("MIX_P2 FAILED: no tiles for " + ", ".join(bad) if bad else "MIX_P2_OK")
sys.exit(1 if bad else 0)
