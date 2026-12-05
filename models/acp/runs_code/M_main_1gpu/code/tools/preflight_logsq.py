"""Preflight of the straight-4x4 goal tiles (2026-11-30): refuse to start unless every tile is family logs_sq with exactly one 8.9 cm
4x4 MuJoCo box (LOG4, solid by construction: no heightfield obstacle), crossed square-on (|yaw - 90 deg| <= 10 deg), and the file
holds no other family (no raster-only obstacle tiles).   python tools/preflight_logsq.py <goal tiles json>"""
import json, math, sys
d = json.load(open(sys.argv[1])); bad = []
if d["families"] != ["logs_sq"]:
    bad.append("families %s" % d["families"])
for t in d["tiles"]:
    b = t["boxes"]
    if t["family"] != "logs_sq" or len(b) != 1 or [round(x, 3) for x in b[0]["half"]] != [1.219, 0.044, 0.044] \
            or abs(math.degrees(b[0]["yaw"]) - 90) > 10.0001 or not (0.1 < float(t["v_max"]) <= 0.5):   # speed cap 0.5 m/s (2026-11-30)
        bad.append(t["name"])
lv = sorted({t["level"] for t in d["tiles"]})
print("tiles %d, levels %s, v_max %s, bad %d %s" % (len(d["tiles"]), lv, sorted({t["v_max"] for t in d["tiles"]}), len(bad), bad[:5]))
sys.exit(1 if bad or lv != list(range(10)) else 0)
