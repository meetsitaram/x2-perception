"""Data cfgs of the Nebius fresh run (stage 1 -> 2 -> 3 from random weights; LAUNCH agent, 2026-11-30 late).

    python make_cfgs.py <out dir> [--t /mnt/filesystem-g4/tracks/acp] [--ref3 fresh|v5u] [--harvest-share 0.6]

Writes <out>/fresh_s1_sets.json (stage 1 and stage 2: the same data from iteration 0, RECIPE section 3) and <out>/fresh_s3_sets.json
(stage 3), plus fresh_cfgs_report.json (sets, weights, clip / family counts). Inputs on the shared filesystem:
- data/harvested-motions/reference_all/: the release pair's clean walks on all routes of the 19 kept families (5,068 clips, s01
  filter), props with full rotation (harvest_release_props_quat.json), manifest.json (family per clip), load_test_cfg.json (raster
  v5u, hmap_phys, prop_world_slots, props_goal_tiles). The harvest becomes ONE SET PER FAMILY with equal shares ("include_family",
  acp/data.py), so the 1,000-clip slope family does not drown the 4x4s (user 2026-11-30 late: every family a fair share).
- our own Pico sets in data/clips (the 2026-11-28 sets, the terrain-park stair / 4x4 / ramp captures with mirrors, the 2x2 set),
  entries copied from data/cfg/stage3v5u_sets.json (same raster, shifts and clip exclusions). Left out: stepping-stone captures
  (family skipped this run), sets built from third-party clips, and sets derived from them (turn-in-place cut, edge stands).
- stage 3: data/cfg/stage3v5u_sets.json (raster v5u, hmap_phys, wall_slots 373, goal tiles v5u = the 19 families) with its
  reference half replaced by the stage-1 sets (--ref3 fresh, default: the fresh model never saw the old reference sets, and stage 3
  keeps training on them); --ref3 v5u keeps v5u's own reference sets (its armfix file matches only those).
Share: harvest 0.60 / Pico 0.40 by default (the harvest covers every family and route; Pico carries the human arm and foot style,
turns in place and real 4x4 / stair / ramp steps). ACP_SET_W_MULT must be empty for these cfgs (weights already final; the fresh
launcher clears it).
"""
from __future__ import annotations

import argparse
import collections
import copy
import json
import os

# Pico sets (relative to data/clips) and their share of the Pico part (sum 1.0); props / shift / exclusions come from stage3v5u
PICO = {
    "pico1128_cross_flat.pkl": 0.10, "pico1128c_cross_flat.pkl": 0.05,
    "pico1128_turns_flat.pkl": 0.10, "pico1128c_turns_flat.pkl": 0.05,
    "pico1128_turns_4x4.pkl": 0.10, "pico1128c_turns_4x4.pkl": 0.05,
    "pico1128_turns_2x2.pkl": 0.075, "pico1128c_turns_2x2.pkl": 0.0375,
    "tp_t4x4u_y20_hs.pkl": 0.075, "tp_t4x4u_y20_mir_hs.pkl": 0.0375,
    "tp_stairs_x10_sh2_hs.pkl": 0.05, "tp_stairs_all_v1_1_hs.pkl": 0.0625, "tp_stairs_all_v1_1_mir_hs.pkl": 0.0375,
    "tp_stairs_turn_v1_1_hs.pkl": 0.025,
    "tp_ramp_sh2_hs.pkl": 0.05, "tp_ramp_base_x30_mir_hs.pkl": 0.025,
    "pico_2026-10-29_2x2_train_v1_1_hold.pkl": 0.05, "pico_2026-10-29_2x2_train_v1_1_mir_hold.pkl": 0.025,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--t", default="/mnt/filesystem-g4/tracks/acp")
    ap.add_argument("--ref3", default="fresh", choices=["fresh", "v5u"])
    ap.add_argument("--harvest-share", type=float, default=0.60)
    ap.add_argument("--finetune", action="store_true", help="MODE=finetune: stage-3 cfgs only (ft_s3_v5u.json, ft_s3_mix.json)")
    ap.add_argument("--ft-harvest-share", type=float, default=0.5, help="finetune: harvest share of the reference half")
    ap.add_argument("--set-w-mult", default="pico1128:3,turn_place:3", help="finetune: ACP_SET_W_MULT baked into the v5u weights")
    ap.add_argument("--v5u", default="", help="stage3v5u cfg (default <t>/data/cfg/stage3v5u_sets.json)")
    ap.add_argument("--harvest", default="", help="reference_all dir (default <t>/data/harvested-motions/reference_all)")
    a = ap.parse_args()
    if a.finetune:
        return finetune(a)
    H = os.path.join(a.t, "data/harvested-motions/reference_all")
    lt = json.load(open(os.path.join(H, "load_test_cfg.json")))
    v5u = json.load(open(os.path.join(a.t, "data/cfg/stage3v5u_sets.json")))
    man = json.load(open(os.path.join(H, "manifest.json")))
    hset = next(s for s in lt["sets"] if "harvest_release" in s["pkl"])
    fams = collections.Counter(c["family"] for c in man["clips"])
    secs = collections.Counter()
    for c in man["clips"]:
        secs[c["family"]] += float(c.get("seconds", 0.0))
    assert abs(sum(PICO.values()) - 1.0) < 1e-6, sum(PICO.values())
    sets = []
    for f in sorted(fams):                                 # one set per harvested family, equal shares
        s = dict(pkl=hset["pkl"], props=hset["props"], manifest=os.path.join(H, "manifest.json"), include_family=[f],
                 weight=round(a.harvest_share / len(fams), 6))
        sets.append(s)
    by_pkl = {s["pkl"]: s for s in v5u["sets"]}
    missing = [p for p in PICO if p not in by_pkl]
    assert not missing, "Pico sets not in stage3v5u_sets.json: %s" % missing
    for p, w in PICO.items():
        s = copy.deepcopy(by_pkl[p]); s["weight"] = round((1.0 - a.harvest_share) * w, 6)
        sets.append(s)
    s1 = {k: lt[k] for k in ("dir", "hmap", "hmap_phys", "prop_world_slots", "props_goal_tiles") if k in lt}
    s1["dir"] = v5u["dir"]                                 # Pico pickles live in data/clips (the harvest paths are absolute)
    s1["wall_slots"] = 0                                   # stage 1-2: reference envs only; route solids come with the clip props
    s1["note"] = ("fresh run stage 1-2 (LAUNCH agent 2026-11-30): harvested-motions/reference_all one set per family (%d families, "
                  "share %.2f) + own Pico sets (share %.2f); built by ops_g8/fresh/make_cfgs.py") % (len(fams), a.harvest_share, 1 - a.harvest_share)
    s1["sets"] = sets
    s3 = {k: v for k, v in v5u.items() if k not in ("sets", "note", "armfix")}
    s3["prop_world_slots"] = bool(lt.get("prop_world_slots", False))
    s3["props_goal_tiles"] = lt.get("props_goal_tiles")
    if a.ref3 == "v5u":
        s3["sets"] = v5u["sets"]
        if v5u.get("armfix"):
            s3["armfix"] = v5u["armfix"]
    else:
        s3["sets"] = sets
    s3["note"] = "fresh run stage 3 (LAUNCH agent 2026-11-30): stage3v5u goal tiles / raster / wall_slots %s, reference sets: %s" % (
        s3.get("wall_slots"), "stage-1 sets" if a.ref3 == "fresh" else "v5u's own")
    os.makedirs(a.out, exist_ok=True)
    json.dump(s1, open(os.path.join(a.out, "fresh_s1_sets.json"), "w"), indent=1)
    json.dump(s3, open(os.path.join(a.out, "fresh_s3_sets.json"), "w"), indent=1)
    rep = dict(harvest_families={f: dict(clips=fams[f], minutes=round(secs[f] / 60, 1)) for f in sorted(fams)},
               weights={(s["pkl"].split("/")[-1] + ("@" + s["include_family"][0] if s.get("include_family") else "")): s["weight"] for s in sets},
               weight_sum=round(sum(s["weight"] for s in sets), 6), ref3=a.ref3, wall_slots_s3=s3.get("wall_slots"))
    json.dump(rep, open(os.path.join(a.out, "fresh_cfgs_report.json"), "w"), indent=1)
    print("families", len(fams), "clips", sum(fams.values()), "sets", len(sets), "weight sum", rep["weight_sum"])


def finetune(a):
    """MODE=finetune (user 2026-12-01: stage-3 fine-tune of the release s3_v2 23,000; "delicate and minute alterations").
    ft_s3_v5u.json: stage3v5u as is (raster v5u, hmap_phys, wall_slots 373, goal tiles v5u = 19 families equal shares, armfix) with
    ACP_SET_W_MULT baked into the set weights (the launcher then clears ACP_SET_W_MULT, so both cfgs mean the same thing).
    ft_s3_mix.json: the same, reference half = v5u's own sets x (1 - h) + harvested-motions/reference_all one set per family x h
    (harvest sets appended after the v5u sets, so the armfix file still covers the first clips; props_goal_tiles / prop_world_slots
    from the harvest's load_test_cfg). Built only when the harvest's raster is v5u's; the launcher's realism gate decides which runs."""
    v5p = a.v5u or os.path.join(a.t, "data/cfg/stage3v5u_sets.json")
    H = a.harvest or os.path.join(a.t, "data/harvested-motions/reference_all")
    v5u = json.load(open(v5p))
    mult = {kv.split(":")[0]: float(kv.split(":")[1]) for kv in a.set_w_mult.split(",") if kv}
    base = {k: v for k, v in v5u.items() if k not in ("sets", "note")}
    if base.get("armfix") and not os.path.isabs(base["armfix"]):
        base["armfix"] = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(v5p)), base["armfix"]))
    own = copy.deepcopy(v5u["sets"])
    for s in own:
        m = 1.0
        for k, f in mult.items():                          # same rule as acp/data.py (last matching entry wins)
            if k in s["pkl"]:
                m = f
        s["weight"] = float(s["weight"]) * m
    tot = sum(s["weight"] for s in own)
    for s in own:
        s["weight"] = round(s["weight"] / tot, 6)
    os.makedirs(a.out, exist_ok=True)
    c1 = dict(base, sets=own, note="finetune stage 3 (fresh_run.sh MODE=finetune): stage3v5u reference sets, ACP_SET_W_MULT %s baked in" % a.set_w_mult)
    json.dump(c1, open(os.path.join(a.out, "ft_s3_v5u.json"), "w"), indent=1)
    rep = dict(v5u=v5p, set_w_mult=a.set_w_mult, v5u_sets={s["pkl"]: s["weight"] for s in own}, wall_slots=base.get("wall_slots"), mix=None)
    why = ""
    try:
        lt = json.load(open(os.path.join(H, "load_test_cfg.json")))
        man = json.load(open(os.path.join(H, "manifest.json")))
        hset = next(s for s in lt["sets"] if "harvest_release" in s["pkl"])
        if lt.get("hmap") != base.get("hmap"):
            why = "harvest raster %s != v5u raster %s (old harvest copy)" % (lt.get("hmap"), base.get("hmap"))
        elif not lt.get("props_goal_tiles"):
            why = "harvest load_test_cfg has no props_goal_tiles (old harvest copy)"
    except (OSError, StopIteration, ValueError) as e:
        why = "harvest not readable: %s" % e
    if why:
        rep["mix_skipped"] = why
        print("mix cfg NOT built:", why)
    else:
        fams = sorted(collections.Counter(c["family"] for c in man["clips"]))
        h = a.ft_harvest_share
        sets = [dict(s, weight=round(s["weight"] * (1 - h), 6)) for s in own]
        for f in fams:
            # props_as_walls (2026-12-01, user): the harvest's route solids use the routes' storage (per-world wall slots, heights from
            # the scan raster), not per-clip Terrain props (K 365: 7x slower steps); so no prop_world_slots
            sets.append(dict(pkl=hset["pkl"], props=hset["props"], manifest=os.path.join(H, "manifest.json"), include_family=[f],
                             weight=round(h / len(fams), 6), props_as_walls=True))
        c2 = dict(base, sets=sets, prop_world_slots=False, props_goal_tiles=lt.get("props_goal_tiles"),
                  note="finetune stage 3 (fresh_run.sh MODE=finetune): stage3v5u reference sets x %.2f + harvest reference_all %d families x %.2f "
                       "(equal shares), ACP_SET_W_MULT %s baked in" % (1 - h, len(fams), h, a.set_w_mult))
        json.dump(c2, open(os.path.join(a.out, "ft_s3_mix.json"), "w"), indent=1)
        rep["mix"] = dict(harvest=H, families=len(fams), harvest_share=h, props=hset["props"], weight_sum=round(sum(s["weight"] for s in sets), 6))
        print("mix cfg built: v5u sets x %.2f + %d harvest families x %.2f" % (1 - h, len(fams), h))
    json.dump(rep, open(os.path.join(a.out, "ft_cfgs_report.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
