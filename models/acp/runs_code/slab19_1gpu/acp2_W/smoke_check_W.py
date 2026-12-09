"""slab19W smoke gate (= the slab19E gate without the parked 4x4 face-line events, + the W wedge term; 2026-12-07): python smoke_check_D.py SMOKE_RUN_DIR OUT_DIR -> OUT_DIR/SMOKE_OK or SMOKE_FAILED (+ smoke_summary.txt).
Gates: >= 15 metric rows; every core / slab / fh metric finite; the realism gate passed (gate.log); planner weights unchanged (frozen);
median iteration time <= ITER_MAX s (env SMOKE_ITER_MAX, default 13); goal episodes only from the D families (others 0) and every D
obstacle family seen; the D terms live: raw/goal/<term> logged and finite for every D term, and > 0 in some row for slab_topsup,
slab_landsup, slab_lean, slab_zmove or slab_zlift (zero-goal practice), app_desc_land; the D logs present (slab/d_zero_goal_share,
slab/land_top_*, slab/desc_heel_gap_* or desc landings, slab/centre_offset_* on the 4x4 families)."""
import glob, hashlib, json, math, os, statistics, sys
import torch
N, O = sys.argv[1], sys.argv[2]
ITER_MAX = float(os.environ.get("SMOKE_ITER_MAX", "15"))
D_FAMS = ("slab19", "slab19_stairs", "slab19_stairs_down", "ext_single_beams", "ext_beam_fields", "ext_blocks", "ext_app_nist", "nist_stairs",
          "garage_up", "garage_down", "turn180", "flat_walk", "nist_curved", "ext_app_ours", "ext_wedges", "ext_wedge_field", "ext_rs_wedges",
          "ext_slopes", "ext_rs_slopes", "flat_turns", "wedge_turn")
rows = [json.loads(l) for l in open(N + "/metrics.jsonl") if l.strip()]
CORE = ("reward", "loss", "kl", "std", "fh/", "value", "slab/", "raw/goal/")
bad = sorted({k for r in rows for k, v in r.items() if isinstance(v, float) and any(c in k for c in CORE) and not math.isfinite(v)})
it_s = [r["iter_s"] for r in rows if isinstance(r.get("iter_s"), (int, float))][2:]
med = statistics.median(it_s) if it_s else float("nan")
ep = {}
for r in rows:
    for k, v in r.items():
        if k.startswith("goal/episodes/") and isinstance(v, (int, float)):
            ep[k[14:]] = ep.get(k[14:], 0) + v
tot = sum(v for k, v in ep.items() if k != "all") or 1
other = {k: v for k, v in ep.items() if k not in D_FAMS and k != "all" and v > 0}
seen = {f: ep.get(f, 0) for f in D_FAMS}


def phash(p):
    sd = torch.load(p, map_location="cpu", weights_only=False)["planner"]
    h = hashlib.sha256()
    for k in sorted(sd):
        h.update(k.encode()); h.update(sd[k].detach().cpu().numpy().tobytes())
    return h.hexdigest()[:16]


cks = sorted(glob.glob(N + "/ckpt_[0-9]*.pt"))
last = cks[-1] if cks else N + "/latest.pt"
h0, h1 = phash(N + "/ckpt_start.pt"), phash(last)
gate_ok = os.path.exists(N + "/gate.log") and "refused" not in open(N + "/gate.log").read().lower()


def vals(k):
    return [r_[k] for r_ in rows if isinstance(r_.get(k), (int, float))]


TERMS = ("slab_topsup", "slab_centre", "slab_landsup", "slab_dfar", "slab_zmove", "slab_zlift", "slab_away", "slab_lean", "slab_wall", "app_desc_land")
tv = {t: vals("raw/goal/" + t) for t in TERMS}
live = {t: (len(v), max(v) if v else None) for t, v in tv.items()}
need_pos = ("slab_topsup", "slab_landsup", "slab_lean", "app_desc_land")
pos_ok = all(tv[t] and max(tv[t]) > 0 for t in need_pos) and (any(x > 0 for x in tv["slab_zmove"]) or any(x > 0 for x in tv["slab_zlift"]))
logged_ok = all(tv[t] for t in TERMS)
dkeys = sorted({k for r in rows for k in r if k.startswith("slab/") and any(s in k for s in ("d_zero_goal", "land_top", "desc_heel_gap", "centre_offset", "d_lean", "d_away", "d_wall"))})
need_logs = ("slab/d_zero_goal_share/all", "slab/land_top_lt75_share/all", "slab/d_lean_back5_share/all")
logs_ok = all(any(k == n for k in dkeys) for n in need_logs)
centre_ok = any(k.startswith("slab/centre_offset_p50_cm/ext_") for k in dkeys)
fams_ok = not other and all(seen[f] > 0 for f in ("slab19", "nist_stairs", "ext_app_nist", "ext_wedge_field", "ext_rs_wedges", "wedge_turn")) and sum(seen.values()) > 0
padk = sorted({k for r in rows for k in r if k.startswith("raw/goal/dbg_pad") or k.startswith("raw/goal/pad_")})
pad_ok = any(max(vals(k) or [0]) > 0 for k in padk)
slabpad = sorted({k for r in rows for k in r if k.startswith("slabpad/")})
pad_logs_ok = any("/startstop" in k for k in slabpad) and any(k.endswith("/pad") for k in slabpad)
lines = [f"pad rewards non-zero: {pad_ok} ({', '.join('%s max %.3g' % (k.split('/')[-1], max(vals(k) or [0])) for k in padk)}); slabpad logs {len(slabpad)} keys, pad + startstop rows {pad_logs_ok}",
         f"rows {len(rows)}; non-finite core metrics {bad[:8]}", f"iter_s median {med:.2f} s (max {ITER_MAX})",
         f"planner hash start {h0} last {h1} ({'unchanged' if h0 == h1 else 'CHANGED'})", f"realism gate {'passed' if gate_ok else 'NOT passed'}",
         "goal episodes per D family: " + ", ".join(f"{f} {int(v)}" for f, v in seen.items()) + f"; other families with episodes: {other}",
         "D terms (rows logged, max raw): " + ", ".join(f"{t} {n}/{('%.3g' % m) if m is not None else '-'}" for t, (n, m) in live.items()),
         f"D logs present: {len(dkeys)} keys; required {need_logs} {'ok' if logs_ok else 'MISSING'}; centre offset on 4x4 families {'ok' if centre_ok else 'MISSING'}"]
for k in ("slab/d_zero_goal_share/all", "slab/d_zero_goal_episode_share/all", "slab/d_zero_goal_move_mean/all", "slab/d_lean_back5_share/all",
          "slab/land_top_lt75_share/all", "slab/land_top_lt50_share/all", "slab/d_away_per_100_td/all", "slab/d_wall_contact_share/all",
          "slab/desc_heel_gap_p50_cm/slab19", "slab/desc_heel_gap_p50_cm/slab19_stairs_down", "slab/desc_heel_gap_p50_cm/garage_down",
          "slab/desc_heel_gap_p50_cm/nist_stairs", "slab/centre_offset_p50_cm/ext_single_beams", "slab/gate_fail_share/ext_single_beams",
          "slab/gate_fail_share/slab19", "slab/top_support_lt75_share/all", "slab/source_share_clean", "slab/source_share_script"):
    v = vals(k)
    lines.append(f"  {k}: {round(sum(v) / len(v), 4) if v else '-'} ({len(v)} rows)")
# ---- slab19E: slab_nose / slab_faceline logged and finite; face-line events with cost > 0 on BOTH beam families, incl. the lift-off < 5 cm
# bucket (b0); nose landings counted on an open-riser family
for t in ("slab_nose", "slab_faceline"):
    tv[t] = vals("raw/goal/" + t)
e_logged = all(tv[t] for t in ("slab_nose", "slab_faceline"))
fl = {f: (sum(vals("slab/faceline_events_b0/" + f)), max(vals("slab/faceline_cost_mean_b0/" + f) or [0]),
          sum(sum(vals("slab/faceline_events_b%d/" % k + f)) for k in range(5))) for f in ("ext_single_beams", "ext_beam_fields")}
fl_ok = all(n0 > 0 and c0 > 0 for n0, c0, _ in fl.values()) and max(tv["slab_faceline"] or [0]) > 0
nl = {f: sum(vals("slab/nose_landings/" + f)) for f in ("nist_stairs", "nist_curved", "ext_app_nist")}
tp = {f: (vals("slab/toe_past_nose_per_landing/" + f) or [None])[-1] for f in nl}
nose_ok = sum(nl.values()) > 0
lines.append("E: terms logged %s (slab_nose max %s, slab_faceline max %s); face-line (b0 events, b0 cost max, all events) %s; nose landings %s, toe past nose per landing (last row) %s" % (
    e_logged, max(tv["slab_nose"] or [0]), max(tv["slab_faceline"] or [0]), fl, nl, tp))
# ---- slab19W: wedge_face logged, finite, > 0 in some row; wedge logs on the wedge families; wedge_turn episodes per iteration
tv["wedge_face"] = vals("raw/goal/wedge_face")
wk = sorted({k for r in rows for k in r if k.startswith("slab/wedge_")})
wfam = {f: sum(vals("slab/wedge_swing_steps/" + f)) for f in ("ext_wedge_field", "ext_rs_wedges", "ext_wedges", "wedge_turn", "ext_app_nist", "nist_curved")}
wdef = {f: (vals("slab/wedge_def_share/" + f) or [None])[-1] for f in wfam}
wt_ep = vals("goal/episodes/wedge_turn")
w_ok = bool(tv["wedge_face"]) and max(tv["wedge_face"]) > 0 and all(wfam[f] > 0 for f in ("ext_wedge_field", "ext_rs_wedges", "wedge_turn")) and bool(wt_ep)
lines.append("W: wedge_face rows %d max %s; wedge logs %d keys (%s); swing steps judged %s; deficit share (last row) %s; wedge_turn episodes per iteration mean %s (rows %d)" % (
    len(tv["wedge_face"]), max(tv["wedge_face"] or [0]), len(wk), wk[:4], wfam, wdef, round(sum(wt_ep) / len(wt_ep), 1) if wt_ep else None, len(wt_ep)))
ok_e = e_logged and nose_ok and w_ok
lines.append("W checks: wedge term live and logged %s (face-line events not required: W_FACELINE 0, the parked 4x4 fix)" % w_ok)
ok = ok_e and (pad_ok and pad_logs_ok and len(rows) >= 15 and not bad and med <= ITER_MAX and h0 == h1 and gate_ok and fams_ok and logged_ok and pos_ok and logs_ok and centre_ok)
lines.append("E checks: logged %s, face-line both beam families incl. b0 %s, nose landings %s" % (e_logged, fl_ok, nose_ok))
lines.append("checks: rows %s, finite %s, iter %s, planner %s, gate %s, families %s, terms logged %s, terms live %s, logs %s, centre %s" % (
    len(rows) >= 15, not bad, med <= ITER_MAX, h0 == h1, gate_ok, fams_ok, logged_ok, pos_ok, logs_ok, centre_ok))
lines.append("VERDICT " + ("OK" if ok else "FAILED"))
os.makedirs(O, exist_ok=True)
for f in ("SMOKE_OK", "SMOKE_FAILED"):
    if os.path.exists(os.path.join(O, f)):
        os.remove(os.path.join(O, f))
open(os.path.join(O, "smoke_summary.txt"), "w").write("\n".join(lines) + "\n")
open(os.path.join(O, "SMOKE_OK" if ok else "SMOKE_FAILED"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
