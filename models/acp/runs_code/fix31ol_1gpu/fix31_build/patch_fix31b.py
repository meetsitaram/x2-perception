"""fix31b (2026-12-02, user decisions relayed by the coordinator): applied after patch_fix31.py. Every switch default off / unchanged.
  ACP_PQ3_TOP_W=s,e           Fix A as a PREFERENCE ("a step over the beam is cleaner than stepping on it"): planner weight s for a
                              stable top landing (code 4), e for an edge top landing (code 5) instead of 1 / 0; strikes, grazes, trips,
                              toe on the face, giant steps keep weight 0. Needs ACP_PQ3_TOP_OK=1. Metrics: code 4 counts clean, 5 bad.
  ACP_FIX_STEP_OVER_W=w       tracker bonus w per CLEAN STEP-OVER (approach event term step_over): a 4x4 / log / block crossing landing
                              with the heel past the face line, not on the top, crossing grade clean (no face contact before lift-off, no
                              strike / graze / trip, clearance >= 3 cm, no swing brush, not giant, not an edge top), at most one per env
                              and step, and only when the distance to the current waypoint is >= ACP_FIX_STEP_OVER_DMIN (0.2 m) below the
                              last paid one (progress latch; reset at a waypoint switch or episode reset): stepping back and forth pays once.
  ACP_AT_D_STANCE / ACP_AT_D_PLAN   stance_near_face / planned_near_face distance D (default 0.15); the stance-gap rate counts lift-offs
                              within D_STANCE (was a literal 0.15).
  ACP_AT_GAP_TARGET=t,b       stance-gap constraint target / band (default 0.20 / 0.05).
  ACP_AT_LIFT_NEAR=a,b,c      liftoff_distance: 0 at <= a, full at b, linear down to 0 at c (user: "the closer from object, the better reward
                              as long as it is not within 2 cm"); unset = the 5 / 15 / 30 / 45 cm trapezoid.
  ACP_FIX_LIFTBIN=1           metrics: 4x4 crossings and strike / graze / trip share by executed lift-off distance bin (liftbin/*).
Usage: python3 patch_fix31b.py CODE_DIR [--dry-run]  (idempotent)."""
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


# ---------------- pq3.py
Q = f"{A}/pq3.py"
edit(Q, 'STAIR_MASK = os.environ.get("ACP_FIX_STAIR_MASK", "0") == "1"\n',
     '# fix31b A2 (user 2026-12-02: "a step over the beam is cleaner than stepping on it"): graded planner weights of top landings\n'
     '_tw = os.environ.get("ACP_PQ3_TOP_W", "")\n'
     'TOP_GRADED = bool(_tw)\n'
     'TW_S, TW_E = (tuple(float(x) for x in _tw.split(","))[:2] if _tw else (1.0, 0.0))\n'
     'if TOP_GRADED and not TOP_OK:\n'
     '    raise SystemExit("ACP_PQ3_TOP_W needs ACP_PQ3_TOP_OK=1")\n'
     '# fix31b: clean step-over bonus (approach event term step_over) and lift-off-bin strike metrics\n'
     'SO_W = float(os.environ.get("ACP_FIX_STEP_OVER_W", "0") or 0)\n'
     'SO_ON = SO_W > 0\n'
     'SO_DMIN = float(os.environ.get("ACP_FIX_STEP_OVER_DMIN", "0.2"))\n'
     'if SO_ON and not EV_ON:\n'
     '    raise SystemExit("ACP_FIX_STEP_OVER_W needs the crossing grades (ACP_PQ3_FHW or ACP_PQ3_LOG)")\n'
     'LB_ON = os.environ.get("ACP_FIX_LIFTBIN", "0") == "1"\n'
     'LB_EDGES = (0.02, 0.04, 0.07, 0.10, 0.15, 0.20)\n'
     'LB_LABELS = ("0_2", "2_4", "4_7", "7_10", "10_15", "15_20", "20p")\n',
     "after", "fix31b A2 (user 2026-12-02")
edit(Q, "        w_ = torch.where(g_ == 1, torch.full(g_.shape, W_BAD, device=dev), torch.full(g_.shape, W_GOOD, device=dev))\n",
     "        if TOP_GRADED:                                              # fix31b A2: stable top TW_S, edge top TW_E\n"
     "            w_ = torch.where(g_ == 4, torch.full_like(w_, TW_S), torch.where(g_ == 5, torch.full_like(w_, TW_E), w_))\n",
     "after", "fix31b A2: stable top TW_S")
edit(Q, "        g_ = torch.where(g_ == 3, torch.ones_like(g_), g_)              # metrics: code 3 counts as BAD (weight already W_GOOD above)\n",
     "        g_ = torch.where(g_ == 4, torch.full_like(g_, 2), torch.where(g_ == 5, torch.ones_like(g_), g_))   # fix31b: 4 clean, 5 bad (metrics)\n",
     "after", "fix31b: 4 clean, 5 bad")

# ---------------- approach_terms.py
T = f"{A}/approach_terms.py"
edit(T, "D_STANCE, F_CAP, D_PLAN = 0.15, 200.0, 0.15\n",
     "import os as _os0                                   # fix31b (user 2026-12-02: penalty only inside 2 cm of the face): D flags\n"
     "D_STANCE = float(_os0.environ.get(\"ACP_AT_D_STANCE\", \"\") or D_STANCE)\n"
     "D_PLAN = float(_os0.environ.get(\"ACP_AT_D_PLAN\", \"\") or D_PLAN)\n"
     "LIFT_NEAR = tuple(float(x) for x in _os0.environ[\"ACP_AT_LIFT_NEAR\"].split(\",\")) if _os0.environ.get(\"ACP_AT_LIFT_NEAR\") else None\n",
     "after", "fix31b (user 2026-12-02: penalty only inside 2 cm")
edit(T, "def liftoff_distance(d_lift):\n",
     "    if LIFT_NEAR is not None:                       # fix31b: 0 at <= a, full at b, linear down to 0 at c (closer = more, not < a)\n"
     "        a_, b_, c_ = LIFT_NEAR\n"
     "        return _clip((d_lift - a_) / (b_ - a_), 0.0, 1.0) * _clip((c_ - d_lift) / (c_ - b_), 0.0, 1.0) * _f(d_lift > a_) * _f(d_lift < c_)\n",
     "after", "fix31b: 0 at <= a, full at b")
edit(T, '    TERMS = TERMS + ("top_edge",); SIGN["top_edge"] = -1; EVENT["top_edge"] = True\n',
     '# fix31b: step_over (event bonus per clean step-over of a 4x4 / log / block), only with ACP_FIX_STEP_OVER_W > 0\n'
     'if float(_os.environ.get("ACP_FIX_STEP_OVER_W", "0") or 0) > 0:\n'
     '    TERMS = TERMS + ("step_over",); SIGN["step_over"] = 1; EVENT["step_over"] = True\n',
     "after", "fix31b: step_over (event bonus")
edit(T, 'W_BASE.update(_json.loads(_os.environ.get("ACP_APPROACH_W", "{}") or "{}"))\n',
     'if "step_over" in TERMS:                          # fix31b: per clean step-over (progress-latched)\n'
     '    W_BASE["step_over"] = float(_os.environ.get("ACP_FIX_STEP_OVER_W"))\n',
     "before", 'W_BASE["step_over"]')
edit(T, "# hi 1.0 -> 2.0 (user, 2026-11-30 restart: the stance-gap multiplier sat",
     "if _os.environ.get(\"ACP_AT_GAP_TARGET\"):           # fix31b: stance-gap target / band (rate counts lift-offs within D_STANCE)\n"
     "    _gt = [float(x) for x in _os.environ[\"ACP_AT_GAP_TARGET\"].split(\",\")]\n"
     "    CONSTRAINTS[\"stance_gap\"].update(target=_gt[0], band=_gt[1])\n",
     "before", "fix31b: stance-gap target / band")

# ---------------- zones.py
Z = f"{A}/zones.py"
edit(Z, "(cnt_ & (self.df_lift_a[gi] < 0.15))", "(cnt_ & (self.df_lift_a[gi] < AT.D_STANCE))", "replace", "(cnt_ & (self.df_lift_a[gi] < AT.D_STANCE))")
edit(Z, "(cB_ & (self.df_lift_a[gi] < 0.15))", "(cB_ & (self.df_lift_a[gi] < AT.D_STANCE))", "replace", "(cB_ & (self.df_lift_a[gi] < AT.D_STANCE))")
edit(Z, '                self.app_raw["top_edge"] = torch.zeros(N, device=self.dev)\n',
     '            if PQ3.SO_ON:                                                   # fix31b: filled at the crossing grade below\n'
     '                self.app_raw["step_over"] = torch.zeros(N, device=self.dev)\n',
     "after", "fix31b: filled at the crossing grade below")
edit(Z, "                self.pq3_gp[gi] = torch.where(nw_, pl3_, self.pq3_gp[gi])\n",
     "                if PQ3.LB_ON:                                              # fix31b: lift-off bin of this swing's first crossing\n"
     "                    if getattr(self, \"pq3_lb\", None) is None or self.pq3_lb.shape[0] != N:\n"
     "                        self.pq3_lb = torch.zeros(N, 2, dtype=torch.long, device=self.dev)\n"
     "                        self.lb_edges = torch.tensor(PQ3.LB_EDGES, device=self.dev)\n"
     "                        self.lb_stats = torch.zeros(2, len(PQ3.LB_LABELS), device=self.dev)\n"
     "                    self.pq3_lb[gi] = torch.where(nw_, torch.bucketize(self.df_lift_a[gi].clamp(max=9.0).contiguous(), self.lb_edges), self.pq3_lb[gi])\n",
     "after", "fix31b: lift-off bin of this swing")
edit(Z, "                self.pq3_k[gi] = torch.where(land_g, torch.where(stf_, 3, 0), 0)\n",
     "                # fix31b A2: graded planner weight of a top landing (4 stable, 5 edge) unless a weight-0 clause applies\n"
     "                if PQ3.TOP_GRADED:\n"
     "                    fsx_ = fs_ if PQ3.STANCE_W0 else (ct_ & fsn_q)\n"
     "                    tg_ = land_g & on_top & ~stf_ & ~(hs | giant_ | close_ | fsx_)\n"
     "                    self.pq3_g[gi] = torch.where(tg_, torch.where(ok_top_, 4, 5), self.pq3_g[gi])\n"
     "                # fix31b: clean step-over (heel past the face line, not on the top, grade clean incl. not giant), progress-latched\n"
     "                if PQ3.SO_ON:\n"
     "                    so_ = land_g & ~stf_ & ~on_top & ~g_bad & (pc[..., 1] > self.pq3_line[gi])\n"
     "                    if getattr(self, \"so_d\", None) is None or self.so_d.shape[0] != N:\n"
     "                        self.so_d = torch.full((N,), INF, device=self.dev); self.so_dp = torch.full((N,), INF, device=self.dev)\n"
     "                        self.so_stats = torch.zeros(2, device=self.dev)\n"
     "                    sod_ = torch.where(dist > self.so_dp[gi] + 0.5, torch.full_like(dist, INF), self.so_d[gi])   # waypoint switch: new latch\n"
     "                    pay_ = so_.any(-1) & (dist < sod_ - PQ3.SO_DMIN)\n"
     "                    self.so_d[gi] = torch.where(pay_, dist, sod_); self.so_dp[gi] = dist\n"
     "                    self.app_raw[\"step_over\"][gi] = pay_.float()\n"
     "                    self.so_stats += torch.stack((so_.any(-1).float().sum(), pay_.float().sum()))\n"
     "                if PQ3.LB_ON:                                              # fix31b: crossings / hits by lift-off bin (4x4 families)\n"
     "                    lg_ = land_g & ~stf_\n"
     "                    self.lb_stats[0].index_add_(0, self.pq3_lb[gi][lg_], torch.ones(int(lg_.sum()), device=self.dev))\n"
     "                    self.lb_stats[1].index_add_(0, self.pq3_lb[gi][lg_ & hs], torch.ones(int((lg_ & hs).sum()), device=self.dev))\n",
     "before", "fix31b A2: graded planner weight of a top")
edit(Z, '        if getattr(self, "sl_up", None) is not None:                   # smpf r7: stair-landing latch per episode\n',
     '        if getattr(self, "so_d", None) is not None:                   # fix31b: step-over progress latch per episode\n'
     '            self.so_d[ids] = INF; self.so_dp[ids] = INF\n',
     "before", "fix31b: step-over progress latch")

# ---------------- train.py: step-over and lift-off-bin metrics per log window
R = f"{A}/train.py"
edit(R, '                zl_ = getattr(env.zones, "sl_stats", None)',
     '                f31so_ = getattr(env.zones, "so_stats", None)              # fix31b: clean step-overs seen / paid\n'
     '                if f31so_ is not None:\n'
     '                    f31v_ = (D._ar(f31so_.clone()) if D.ON else f31so_.clone()).tolist(); f31so_.zero_()\n'
     '                    mrow.update({"stepover/clean_landings": int(f31v_[0]), "stepover/paid": int(f31v_[1])})\n'
     '                f31lb_ = getattr(env.zones, "lb_stats", None)              # fix31b: crossings and hit share by lift-off bin\n'
     '                if f31lb_ is not None:\n'
     '                    f31v_ = (D._ar(f31lb_.clone()) if D.ON else f31lb_.clone()); f31lb_.zero_()\n'
     '                    for f31i_, f31l_ in enumerate(P.POOL.PQ3.LB_LABELS):\n'
     '                        if float(f31v_[0, f31i_]) > 0:\n'
     '                            mrow["liftbin/n_" + f31l_] = int(f31v_[0, f31i_]); mrow["liftbin/hit_" + f31l_] = round(float(f31v_[1, f31i_] / f31v_[0, f31i_]), 4)\n',
     "before", "fix31b: clean step-overs seen / paid")
print(f"done ({N_EDIT[0]} edits)" + (" (dry run)" if dry else ""))
