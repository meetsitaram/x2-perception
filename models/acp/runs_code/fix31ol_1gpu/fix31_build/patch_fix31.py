"""fix31 (2026-12-02; user: restart from the 31,000 baseline with the fixes). In-place patches on a code dir that already has
patch_ontop.py (ACP_PQ3_TOP_OK) and patch_stairland.py (ACP_PQ3_STAIR_LAND) applied. Every switch default off (flags unset = no code
path change). Usage: python3 patch_fix31.py CODE_DIR [--dry-run]. Idempotent (an edit whose tag is present is skipped).

Switches:
  ACP_FIX_TOP_EDGE_W=<w>      Fix A: tracker penalty of w per EDGE landing on a 4x4 / log / block top (approach event term "top_edge";
                              an on-top landing of a non-stair family that is not stable by pq3.top_stable: support < 75 % or a tip
                              within 3 cm of an edge / past it). Stable top landings cost nothing (user rule). Needs ACP_PQ3_TOP_OK=1.
  ACP_FIX_STAIR_MASK=1        Fix B: stair families (zones PQ_STAIR_FAMS) masked out of stance_near_face, planned_near_face,
                              liftoff_distance and the stance-gap constraint rate (that rate then counts non-stair crossings only:
                              app_counts slots 13-14). face_contact_any_phase, strike, clearance and the face-before-lift rate stay.
  ACP_PQ3_STAIR_LAND_UP_ONLY=1  stair_land pays up landings only (down keeps the desc_* terms; no double pay).
  ACP_FT_STD_MULT=<k>         std ceiling = k x the start checkpoint's per-joint std (with ACP_FT_STD_CAP=1 and no anchor ckpt).
"""
import os
import sys

code, dry = sys.argv[1], "--dry-run" in sys.argv
A = os.path.join(code, "acp")
N_EDIT = [0]


def edit(path, anchor, new, mode, tag):
    s = open(path).read()
    if tag in s:
        print("skip", os.path.basename(path), tag[:50]); return
    n = s.count(anchor)
    if n != 1:
        sys.exit(f"FAIL anchor count {n} in {path} for {tag}")
    s2 = s.replace(anchor, anchor + new if mode == "after" else (new + anchor if mode == "before" else new))
    print("edit", os.path.basename(path), tag[:50]); N_EDIT[0] += 1
    if not dry:
        open(path, "w").write(s2)


# ---------------- pq3.py: switches
edit(f"{A}/pq3.py", 'TOP_OK = os.environ.get("ACP_PQ3_TOP_OK", "0") == "1"\n',
     '# fix31 A (2026-12-02): tracker penalty per edge landing on a 4x4 / log / block top (approach event term top_edge); needs TOP_OK\n'
     'TOP_PEN_W = float(os.environ.get("ACP_FIX_TOP_EDGE_W", "0") or 0)\n'
     'TOP_PEN = TOP_PEN_W > 0\n'
     'if TOP_PEN and not TOP_OK:\n'
     '    raise SystemExit("ACP_FIX_TOP_EDGE_W needs ACP_PQ3_TOP_OK=1 (the edge test lives in the top-landing grade)")\n'
     '# fix31 B (2026-12-02): stair families out of stance_near_face / planned_near_face / liftoff_distance / stance-gap rate\n'
     'STAIR_MASK = os.environ.get("ACP_FIX_STAIR_MASK", "0") == "1"\n',
     "after", "fix31 A (2026-12-02)")
edit(f"{A}/pq3.py", 'STAIR_LAND = os.environ.get("ACP_PQ3_STAIR_LAND", "0") == "1"\n',
     '# fix31 B: stair_land on up landings only (down keeps desc_land / desc_support / desc_nosing)\n'
     'LAND_UP_ONLY = os.environ.get("ACP_PQ3_STAIR_LAND_UP_ONLY", "0") == "1"\n',
     "after", "LAND_UP_ONLY = os.environ")

# ---------------- approach_terms.py: top_edge term
edit(f"{A}/approach_terms.py",
     '    TERMS = TERMS + ("stair_land",); SIGN["stair_land"] = 1; EVENT["stair_land"] = True\n',
     '# fix31 A (2026-12-02): top_edge (event penalty per edge landing on a 4x4 / log / block top), only with ACP_FIX_TOP_EDGE_W > 0\n'
     'if float(_os.environ.get("ACP_FIX_TOP_EDGE_W", "0") or 0) > 0:\n'
     '    TERMS = TERMS + ("top_edge",); SIGN["top_edge"] = -1; EVENT["top_edge"] = True\n',
     "after", "fix31 A (2026-12-02): top_edge")
edit(f"{A}/approach_terms.py",
     'W_BASE.update(_json.loads(_os.environ.get("ACP_APPROACH_W", "{}") or "{}"))\n',
     'if "top_edge" in TERMS:                           # fix31 A: per edge landing on a top (~30: > 23.5 saved vs a 5 cm stance, < 1 s of stall)\n'
     '    W_BASE["top_edge"] = float(_os.environ.get("ACP_FIX_TOP_EDGE_W"))\n',
     "before", 'W_BASE["top_edge"]')

# ---------------- zones.py
Z = f"{A}/zones.py"
edit(Z, "        self.app_counts = torch.zeros(13, device=dev)",
     "        self.app_counts = torch.zeros(15 if PQ3.STAIR_MASK else 13, device=dev)",   # fix31 B: 13-14 = non-stair crossings, gap < 15 cm
     "replace", "15 if PQ3.STAIR_MASK")
edit(Z, "            lf_ = torch.where(ct_ & (self.df_lift_a[gi] < INF), AT.liftoff_distance(self.df_lift_a[gi].clamp(max=1.0)), torch.zeros_like(dft))\n",
     "            if PQ3.STAIR_MASK:                                              # fix31 B: no stance / plan / lift-off shaping on stair risers\n"
     "                if getattr(self, \"fam_stairB\", None) is None:\n"
     "                    fams_ = list(getattr(getattr(self.env, \"data\", None), \"goal_families\", []) or [])\n"
     "                    self.fam_stairB = torch.tensor([f_ in PQ_STAIR_FAMS for f_ in fams_] or [False], device=self.dev)\n"
     "                smB_ = self.fam_stairB[fam[gi].clamp(max=len(self.fam_stairB) - 1)].unsqueeze(-1)       # (n, 1)\n"
     "                st_ = torch.where(smB_, torch.zeros_like(st_), st_)\n"
     "                pl_ = torch.where(smB_, torch.zeros_like(pl_), pl_)\n"
     "                lf_ = torch.where(smB_, torch.zeros_like(lf_), lf_)\n",
     "after", "fix31 B: no stance / plan / lift-off")
edit(Z, "            self.app_counts[:3] += torch.stack((cnt_.float().sum(), (cnt_ & (self.df_lift_a[gi] < 0.15)).float().sum(), (cnt_ & fsn).float().sum()))\n",
     "            if PQ3.STAIR_MASK:                                              # fix31 B: stance-gap rate over non-stair crossings (train.py)\n"
     "                cB_ = cnt_ & ~smB_\n"
     "                self.app_counts[13:15] += torch.stack((cB_.float().sum(), (cB_ & (self.df_lift_a[gi] < 0.15)).float().sum()))\n",
     "after", "fix31 B: stance-gap rate over non-stair")
edit(Z, "                full = torch.zeros(N, device=self.dev); full[gi] = v_; self.app_raw[k_] = full\n",
     "            if PQ3.TOP_PEN:                                                 # fix31 A: filled at the top-landing grade below\n"
     "                self.app_raw[\"top_edge\"] = torch.zeros(N, device=self.dev)\n",
     "after", "fix31 A: filled at the top-landing grade")
edit(Z, "                    PQ3.TOP[2] = PQ3.TOP[2] + (land_g & ~stf_).sum()\n",
     "                    if PQ3.TOP_PEN:                                         # fix31 A: one event per edge landing (foot) on a top\n"
     "                        self.app_raw[\"top_edge\"][gi] = (tl_ & ~ok_top_).float().sum(-1)\n",
     "after", "fix31 A: one event per edge landing")
edit(Z, "            if PQ3.STAIR_LAND:                                         # smpf r7: pay once per settled landing on a new tread (executed pose)\n",
     "            if PQ3.STAIR_LAND and (isup or not PQ3.LAND_UP_ONLY):         # smpf r7: pay once per settled landing on a new tread (executed pose); fix31 B up-only\n",
     "replace", "fix31 B up-only")

# ---------------- train.py: stance-gap rate (non-stair) and std ceiling multiplier
T_ = f"{A}/train.py"
edit(T_, "                rates = dict(stance_gap=c_[1] / c_[0], face_before_lift=c_[2] / c_[0], swing_brush=c_[6] / c_[0]) if c_[0] > 0 else {}\n",
     "                if os.environ.get(\"ACP_FIX_STAIR_MASK\", \"0\") == \"1\" and len(c_) > 14 and rates:   # fix31 B: stance gap over non-stair crossings\n"
     "                    mrow[\"approach/crossings_nonstair\"] = int(c_[13])\n"
     "                    if c_[13] > 0:\n"
     "                        rates[\"stance_gap\"] = c_[14] / c_[13]\n"
     "                    else:\n"
     "                        rates.pop(\"stance_gap\", None)\n",
     "after", "fix31 B: stance gap over non-stair")
edit(T_, "        ft_lstd = ft_ref.log_std.detach().clone()\n",
     "        if float(_fe(\"ACP_FT_STD_MULT\") or 0) > 0:                  # fix31: ceiling = k x the start / anchor per-joint std\n"
     "            ft_lstd = ft_lstd + __import__(\"math\").log(float(_fe(\"ACP_FT_STD_MULT\")))\n",
     "after", "fix31: ceiling = k x")
edit(T_, "                if getattr(env, \"alt\", None) is not None:              # partc:rows Part C metrics (acp/pq3_alt.py, per log window)\n",
     "                zl_ = getattr(env.zones, \"sl_stats\", None)                  # fix31: stair_land per log window (ACP_PQ3_STAIR_LAND only)\n"
     "                if zl_ is not None:                                       # settled landings paid-eligible, still, paid, value sum\n"
     "                    s_ = [float(x) for x in (D._ar(zl_.clone()) if D.ON else zl_)]; zl_.zero_()\n"
     "                    if s_[0] > 0:\n"
     "                        mrow.update({\"stairland/settled\": int(s_[0]), \"stairland/paid_share\": round(s_[2] / s_[0], 4),\n"
     "                                     \"stairland/value_mean\": round(s_[3] / s_[0], 4)})\n",
     "before", "fix31: stair_land per log window")
print(f"done ({N_EDIT[0]} edits)" + (" (dry run)" if dry else ""))
