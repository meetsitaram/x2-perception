"""fix31ol (2026-12-03, user: "add the mild overlift penalty - add it and restart"): overlift penalty on the fix31_1gpu code folder,
in place, every switch default off. Design: docs/HANDOFF_20261203_fix31.md section 4; the rule itself is documented in acp/overlift.py.
  ACP_OVERLIFT=1      per swing, per foot: peak height of the TRUE sole's lowest point above the reference surface (lift-off foothold,
                      terrain under the sole, 0.25 m lookahead along the swing capped at the planned landing, look-back toward the
                      lift-off; privileged height field + solid boxes via zones._height); cost W x Huber(peak - M), f(10 cm) = 1,
                      paid at the touchdown as the EVENT term "overlift" of acp/approach_terms.py (sign -1).
  ACP_OVERLIFT_W      weight W (default 3.0; 0 = metric only, no term)
  ACP_OVERLIFT_M      threshold M (default 0.10 m)
  ACP_OVERLIFT_LOOK   lookahead / look-back length (default 0.25 m)
Built on the zones.py swing state (lift = c_prev & ~contact, contact onset = touchdown, fresh / reset latches, sole points wp_ and
centre line lw, direction of travel u, _height = height field + boxes) - no second swing detector. Metrics: train.py "overlift/*"
(swings, share, excess_mean, cost_per_swing, flat_share, per family share_ / excess_ / swings_).
Files copied in: acp/overlift.py, acp/overlift_test.py, acp/overlift_sim_smoke.py (from this folder).
Usage: python3 patch_fix31ol.py CODE_DIR [--dry-run]  (idempotent)."""
import os
import shutil
import sys

code, dry = sys.argv[1], "--dry-run" in sys.argv
HERE = os.path.dirname(os.path.abspath(__file__))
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


for f in ("overlift.py", "overlift_test.py", "overlift_sim_smoke.py"):
    print("copy", f)
    if not dry:
        shutil.copy2(os.path.join(HERE, f), os.path.join(code, "acp", f))

# ---------------- acp/zones.py
ZN = f"{code}/acp/zones.py"
edit(ZN, "from acp import next_terms as NT  # noqa: E402\n",
     "from acp import overlift as OL  # noqa: E402   fix31ol: overlift penalty / metric (ACP_OVERLIFT, default off)\n",
     "after", "fix31ol: overlift penalty / metric")
edit(ZN, "        self.since_cross[gi] = torch.where(cross.any(-1), 0, (self.since_cross[gi] + 1).clamp(max=99))\n",
     "        ol_c_ = OL.zones_step(self, gi, n, N, F, fam, clip, P, wp_, lw, u, contact, lift, fr) if OL.ON else None   # fix31ol: true-sole swing peak\n",
     "after", "fix31ol: true-sole swing peak")
edit(ZN, '            if PQ3.SO_ON:                                                   # fix31b: filled at the crossing grade below\n'
         '                self.app_raw["step_over"] = torch.zeros(N, device=self.dev)\n',
     '            if ol_c_ is not None and "overlift" in AT.TERMS:              # fix31ol: overlift event (cost units; G weight -W / dt)\n'
     '                self.app_raw["overlift"] = torch.zeros(N, device=self.dev); self.app_raw["overlift"][gi] = ol_c_\n',
     "after", "fix31ol: overlift event (cost units")
edit(ZN, '        if getattr(self, "m_age", None) is not None:                  # fix31m: true-size latches per episode\n',
     '        OL.reset(self, ids)                                             # fix31ol: swing latches per episode (no-op when off)\n',
     "before", "fix31ol: swing latches per episode")

# ---------------- acp/approach_terms.py
AN = f"{code}/acp/approach_terms.py"
edit(AN, '    TERMS = TERMS + ("step_over",); SIGN["step_over"] = 1; EVENT["step_over"] = True\n',
     '# fix31ol (2026-12-03): overlift (event penalty per swing: W x Huber(true-sole peak over the reference - M), acp/overlift.py), only\n'
     '# with ACP_OVERLIFT=1 and ACP_OVERLIFT_W > 0 (W = 0: metric only)\n'
     'if _os.environ.get("ACP_OVERLIFT", "0") == "1" and float(_os.environ.get("ACP_OVERLIFT_W", "") or 3.0) > 0:\n'
     '    TERMS = TERMS + ("overlift",); SIGN["overlift"] = -1; EVENT["overlift"] = True\n',
     "after", "fix31ol (2026-12-03): overlift (event penalty")
edit(AN, '    W_BASE["step_over"] = float(_os.environ.get("ACP_FIX_STEP_OVER_W"))\n',
     'if "overlift" in TERMS:                           # fix31ol: 10 cm of excess = W (3: about one light padded face touch)\n'
     '    W_BASE["overlift"] = float(_os.environ.get("ACP_OVERLIFT_W", "") or 3.0)\n',
     "after", "fix31ol: 10 cm of excess = W")

# ---------------- acp/train.py: metrics per log window
TR = f"{code}/acp/train.py"
edit(TR, '                zl_ = getattr(env.zones, "sl_stats", None)                  # fix31: stair_land per log window (ACP_PQ3_STAIR_LAND only)\n',
     '                f31ol_ = getattr(env.zones, "ol_stats", None)              # fix31ol: overlift (true sole) per goal family\n'
     '                if f31ol_ is not None:\n'
     '                    f31v_ = (D._ar(f31ol_.clone()) if D.ON else f31ol_.clone()); f31ol_.zero_()\n'
     '                    f31t_ = f31v_.sum(0)\n'
     '                    if float(f31t_[0]) > 0:\n'
     '                        mrow.update({"overlift/swings": int(f31t_[0]), "overlift/share": round(float(f31t_[1] / f31t_[0]), 4),\n'
     '                                     "overlift/excess_mean": round(float(f31t_[2] / f31t_[1]), 4) if float(f31t_[1]) > 0 else 0.0,\n'
     '                                     "overlift/cost_per_swing": round(float(f31t_[3] / f31t_[0]), 4),\n'
     '                                     "overlift/flat_share": round(float(f31t_[5] / f31t_[4]), 4) if float(f31t_[4]) > 0 else 0.0})\n'
     '                    for f31i_, f31n_ in enumerate(env.data.goal_families):\n'
     '                        if f31i_ < f31v_.shape[0] and float(f31v_[f31i_, 0]) > 0:\n'
     '                            mrow["overlift/swings_" + f31n_] = int(f31v_[f31i_, 0])\n'
     '                            mrow["overlift/share_" + f31n_] = round(float(f31v_[f31i_, 1] / f31v_[f31i_, 0]), 4)\n'
     '                            mrow["overlift/excess_" + f31n_] = round(float(f31v_[f31i_, 2] / f31v_[f31i_, 1]), 4) if float(f31v_[f31i_, 1]) > 0 else 0.0\n',
     "before", "fix31ol: overlift (true sole) per goal family")
print(f"done ({N_EDIT[0]} edits)" + (" (dry run)" if dry else ""))
