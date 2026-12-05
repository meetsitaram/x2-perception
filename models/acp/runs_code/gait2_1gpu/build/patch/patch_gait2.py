"""gait2_1gpu build (2026-12-03): the parked fix31g patch (fix31_1gpu/fix31_build/fix31g_parked, copied read-only) with a
quoting fix, the zones face-ahead distance for the level rule, and the extra tests. Original header: fix31g (2026-12-03, user: "Yes, one restart" from ckpt_031000 with the overlift penalty and the gait / arm fixes of
docs/findings/ARMS_FLAT_STEPS_20261203.md): in place on the run's code folder, every switch default off.
  ACP_GAIT_STRIDE / ACP_PQ_SHORT / ACP_ARM_SWING   acp/gait.py (level-ground stride reward, planner short-step part, arm-swing reward)
  ACP_FT_STD_MULT_ARM / ACP_FT_STD_MULT_LEG        per-group action-std ceiling (arm = shoulder / elbow / wrist joints; leg = every other
                                                   joint incl. waist / head); unset = ACP_FT_STD_MULT for that group (old behaviour)
Metrics: raw/goal/gait_stride, raw/goal/arm_swing, raw/goal/dbg_gait_* (G weight 0), ppo/action_std_arm, ppo/action_std_leg (only when
a group multiplier is set), planner q_short / n_short_n / n_short_td (pool parts, only with ACP_PQ_SHORT).
Usage: python3 patch_fix31g.py CODE_DIR [--dry-run]  (idempotent)."""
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
    if path.endswith('/env.py'):                     # gait2: house style, env.py additions inside '# POOL>' / '# <POOL' (pad_routes_test strips them)
        ind = new[:len(new) - len(new.lstrip())]
        new = ind + '# POOL>\n' + new + ind + '# <POOL\n'
    n = s.count(anchor)
    if n != 1:
        sys.exit(f"FAIL anchor count {n} in {path} for {tag}")
    s2 = s.replace(anchor, anchor + new if mode == "after" else (new + anchor if mode == "before" else new))
    print("edit", os.path.basename(path), tag[:50]); N_EDIT[0] += 1
    if not dry:
        open(path, "w").write(s2)


for f in ("gait.py", "gait_test.py", "gait2_extra_test.py", "gait2_slope_test.py", "gait_sim_smoke.py"):
    print("copy", f)
    if not dry:
        shutil.copy2(os.path.join(HERE, f), os.path.join(code, "acp", f))

# ---------------- acp/env.py
EN = f"{code}/acp/env.py"
edit(EN, "from acp import zones as ZONES      # privileged approach-side buffer zones (reward and metrics only; ACP_ZONE)\n",
     "from acp import gait as GAIT        # fix31g: level-ground stride / arm-swing rewards, planner short steps (default off)\n",
     "after", "fix31g: level-ground stride / arm-swing rewards")
edit(EN, 'if NT.ARM_WALL:\n    G["arm_wall"] = -float(os.environ.get("ACP_ARM_WALL_W", "0.5"))\n',
     'G.update(GAIT.G_terms())                        # fix31g: gait_stride (8 / s), arm_swing (4 / s), dbg_gait_* (0); empty when off\n',
     "after", "fix31g: gait_stride (8 / s)")
edit(EN, "        self.zones = ZONES.Zones(self) if ZONES.ON else None          # never an input: reward and metrics of goal envs only\n",
     "        self.gait = GAIT.Gait(self, x2.joint_names, N, dev) if GAIT.ON else None   # fix31g: never an input\n",
     "after", "fix31g: never an input")
edit(EN, "        if self.zones is not None:\n            self.zones.reset(ids)\n",
     "        if getattr(self, 'gait', None) is not None:                  # fix31g\n            self.gait.reset(ids)\n",
     "before", "self.gait.reset(ids)")
edit(EN, "            r = torch.where(gm, DT * sum(G[k] * NT.ft_w(k) * x for k, x in tg.items()), r)   # FT: ft_w = 1 unless ACP_FT_RAMP\n",
     "            if self.gait is not None:                                 # fix31g: stride / arm swing on level ground (acp/gait.py)\n"
     "                self.gait.step(tg, gm, p, q, P9, c_meas[:, :2] > 0.5, self.c_prev[:, :2], g_v, (g_xy < 0.5) & (dist > 0.3),\n"
     "                               lambda x_, y_, gi_: self.zones._height(x_, y_, self.motion.clip_id[self.f[gi_]]) if self.zones is not None\n"
     "                               else self.terrain.height(x_, y_, self.motion.clip_id[self.f[gi_]]))\n",
     "before", "fix31g: stride / arm swing on level ground")

# ---------------- acp/zones.py: two pq_step columns for the planner's short-step part
ZN = f"{code}/acp/zones.py"
edit(ZN, "PQ_COLS = 43                                 # + planned vs executed stance gap per crossing (13-16, logged only, not scored)\n",
     "if os.environ.get(\"ACP_PQ_SHORT\", \"0\") == \"1\":   # fix31g: 43 short level touchdowns, 44 level touchdowns (filled by acp/gait.py)\n"
     "    PQ_COLS += 2\n",
     "after", "fix31g: 43 short level touchdowns")

# gait2: the exact face-ahead distance of the pelvis ray (pace_near_obstacle's dpv) kept for acp/gait.py's level rule
edit(ZN, "            pc_ = AT.pace_near_obstacle(speed[gi], dpv[:, 0])\n",
     "            if GAIT_DPV:                                                  # gait2: face-ahead distance per env for acp/gait.py (INF = none)\n"
     "                if getattr(self, 'gait_dpv', None) is None or self.gait_dpv.shape[0] != p.shape[0]:\n"
     "                    self.gait_dpv = torch.full((p.shape[0],), INF, device=p.device)\n"
     "                self.gait_dpv.fill_(INF)\n"
     "                self.gait_dpv[gi] = dpv[:, 0]\n"
     "                if getattr(self, 'gait_hpv', None) is None or self.gait_hpv.shape[0] != p.shape[0]:   # gait2 ramps: ray heights\n"
     "                    self.gait_hpv = torch.zeros(p.shape[0], hpv.shape[-1], device=p.device)\n"
     "                self.gait_hpv.zero_()\n"
     "                self.gait_hpv[gi] = hpv.reshape(len(gi), -1)[:, :hpv.shape[-1]]\n",
     "after", "gait2: face-ahead distance per env")
edit(ZN, "PQ_COLS = 43                                 # + planned vs executed stance gap per crossing (13-16, logged only, not scored)\n",
     "GAIT_DPV = any(os.environ.get(k_, \"0\") == \"1\" for k_ in (\"ACP_GAIT_STRIDE\", \"ACP_ARM_SWING\", \"ACP_PQ_SHORT\"))   # gait2 (acp/gait.py)\n",
     "before", "GAIT_DPV = any(")

# ---------------- acp/pool.py: the short-step part of the v2 walk score
PO = f"{code}/acp/pool.py"
edit(PO, '            "su_narrow_n", "su_narrow_unsafe_exec")                          # stair landings UP\n',
     'if os.environ.get("ACP_PQ_SHORT", "0") == "1":     # fix31g: level touchdowns with stride < ACP_PQ_SHORT_M, level touchdowns (acp/gait.py)\n'
     '    PQ_PARTS = PQ_PARTS + ("short_n", "short_td")\n'
     '    PQ_W.setdefault("short", float(os.environ.get("ACP_PQ_SHORT_W", "") or 0.25))\n',
     "after", "fix31g: level touchdowns with stride < ACP_PQ_SHORT_M")
edit(PO, '                 giant=w["giant"] * giant, stab=w["stab"] * S, stand=w["stand"] * stand, retry=w["retry"] * P["retry"])\n',
     '    if "short_n" in P:                                                 # fix31g: share of level steps shorter than ACP_PQ_SHORT_M\n'
     '        parts["short"] = w["short"] * P["short_n"] / P["short_td"].clamp(min=1.0)\n',
     "after", "fix31g: share of level steps shorter")

# ---------------- acp/train.py: per-group std ceiling and its metrics
TR = f"{code}/acp/train.py"
edit(TR, '            ft_lstd = ft_lstd + __import__("math").log(float(_fe("ACP_FT_STD_MULT")))\n',
     '        ft_grp = None\n'
     '        if _fe("ACP_FT_STD_MULT_ARM") or _fe("ACP_FT_STD_MULT_LEG"):   # fix31g: ceiling per group (arms 1.0 x, legs 1.2 x the start std)\n'
     '            ft_grp = torch.tensor([any(k_ in n_ for k_ in ("shoulder", "elbow", "wrist")) for n_ in env.x2.joint_names], device=ft_lstd.device)\n'
     '            _ma = float(_fe("ACP_FT_STD_MULT_ARM") or _fe("ACP_FT_STD_MULT") or 1.0); _ml = float(_fe("ACP_FT_STD_MULT_LEG") or _fe("ACP_FT_STD_MULT") or 1.0)\n'
     '            ft_lstd = ft_ref.log_std.detach().clone() + torch.where(ft_grp, __import__("math").log(_ma), __import__("math").log(_ml))\n'
     '            print(f"[ft] std ceiling per group: arms x{_ma:g} (mean {float(ft_lstd[ft_grp].exp().mean()):.4f}, {int(ft_grp.sum())} joints), "\n'
     '                  f"legs / waist / head x{_ml:g} (mean {float(ft_lstd[~ft_grp].exp().mean()):.4f})", flush=True)\n',
     "after", "fix31g: ceiling per group")
edit(TR, '"ppo/action_std": round(float(ac.log_std.exp().mean()), 4),',
     ' **({"ppo/action_std_arm": round(float(ac.log_std.exp()[ft_grp].mean()), 4), "ppo/action_std_leg": round(float(ac.log_std.exp()[~ft_grp].mean()), 4)} if (ft_lstd is not None and ft_grp is not None) else {}),',
     "after", '"ppo/action_std_arm"')
print(f"done ({N_EDIT[0]} edits)" + (" (dry run)" if dry else ""))
