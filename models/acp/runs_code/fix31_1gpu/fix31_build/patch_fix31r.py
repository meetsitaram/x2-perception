"""fix31r (2026-12-02, user via the coordinator: "switch the build to the simple padded-ring design ... and let's turn off the
perturbation as well for this run"). Applied after patch_fix31.py / patch_fix31b.py. Every switch default off.
  ACP_RING_PAD=1          TRAINING ONLY padded foot ring: each of the 10 ring spheres per foot (toe 3 / heel 3 / side 4) gets the
                          radius and the place given by config/sim_realism.yaml foot_ring_pad (r 2.0 cm, centred ON the foot outline
                          point: toe x 0.148, heel x -0.072, sides y +-0.065, ring height 3.0 cm above the sole's lowest point), so it
                          reaches 2 cm beyond the outline and its bottom is 1.0 cm above the sole. Same names, contype / conaffinity
                          (props + tile_walls only, never hmap_phys), massless. The eval keeps the true ring (eval/x2.py, its own
                          sim_realism copy). The 12th vendor sole sphere is unchanged. The realism gate compares the built ring with
                          the config (keys training_ring_r_m / training_beyond_outline_m / training_ring_z_above_sole_m) and
                          check_contact_model expects the padded geometry when the flag is on.
  ACP_RING_FACE_ALL=1     face_contact_any_phase charges the horizontal force on ALL ring spheres of the foot (toe, heel, side), no
                          toe-near-face gate (a ring sphere only ever touches an obstacle), over the same 20 N threshold, capped at
                          F_CAP 200 N; off = the toe-only force with the toe-within-3-cm gate (ACP_TOE_ONLY).
Usage: python3 patch_fix31r.py CODE_DIR [--dry-run]  (idempotent)."""
import os
import sys

code, dry = sys.argv[1], "--dry-run" in sys.argv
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


# ---------------- gear_sonic/supermimic/assets.py: ring geometry as built (true or training pad)
AS = f"{code}/gear_sonic/supermimic/assets.py"
edit(AS, "def _add_foot_ring(spec: mujoco.MjSpec):\n",
     "def ring_pad_on() -> bool:                       # fix31r: training-only padded ring (config/sim_realism.yaml foot_ring_pad)\n"
     "    import os as _os\n"
     "    return _os.environ.get(\"ACP_RING_PAD\", \"0\") == \"1\"\n"
     "\n"
     "\n"
     "def ring_geometry():\n"
     "    \"\"\"fix31r: (radius, [(label, x, y, z)]) of the ring this process builds: FOOT_RING_R / FOOT_RING, or with ACP_RING_PAD=1 the\n"
     "    training pad of config/sim_realism.yaml foot_ring_pad: spheres of training_ring_r_m centred training_beyond_outline_m -\n"
     "    training_ring_r_m outside the foot outline point of each ring sphere (toe x 0.148, heel x -0.072, sides y +-0.065), at\n"
     "    training_ring_z_above_sole_m above the sole's lowest point (z -0.073).\"\"\"\n"
     "    if not ring_pad_on():\n"
     "        return FOOT_RING_R, FOOT_RING\n"
     "    from acp.realism_gate import _sr\n"
     "    cfg, _, p = _sr().load()\n"
     "    c = cfg.get(\"foot_ring_pad\")\n"
     "    if not isinstance(c, dict) or c.get(\"training_ring_r_m\") is None:\n"
     "        raise RuntimeError(f\"ACP_RING_PAD=1 but {p} has no foot_ring_pad section\")\n"
     "    r, b, zs = float(c[\"training_ring_r_m\"]), float(c[\"training_beyond_outline_m\"]), float(c[\"training_ring_z_above_sole_m\"])\n"
     "    o, z = b - r, -0.073 + zs\n"
     "    ring = ([(\"toe\", 0.148 + o, y, z) for y in (-0.05, 0.0, 0.05)] +\n"
     "            [(\"heel\", -0.072 - o, y, z) for y in (-0.05, 0.0, 0.05)] +\n"
     "            [(\"side\", x, sy * (0.065 + o), z) for x in (0.0063, 0.0697) for sy in (1.0, -1.0)])\n"
     "    return r, ring\n"
     "\n"
     "\n",
     "before", "fix31r: training-only padded ring")
edit(AS, "        for i, (lab, x, y, z) in enumerate(FOOT_RING):\n"
         "            g = bodies[f\"{side}_ankle_roll_link\"].add_geom(name=f\"{side}_ring_{lab}_{i}\", type=mujoco.mjtGeom.mjGEOM_SPHERE)\n"
         "            g.size, g.pos = [FOOT_RING_R, 0.0, 0.0], [x, y, z]\n",
     "        _rr, _ring = ring_geometry()                   # fix31r: true ring unless ACP_RING_PAD=1\n"
     "        for i, (lab, x, y, z) in enumerate(_ring):\n"
     "            g = bodies[f\"{side}_ankle_roll_link\"].add_geom(name=f\"{side}_ring_{lab}_{i}\", type=mujoco.mjtGeom.mjGEOM_SPHERE)\n"
     "            g.size, g.pos = [_rr, 0.0, 0.0], [x, y, z]\n",
     "replace", "fix31r: true ring unless ACP_RING_PAD=1")

# ---------------- config/sim_realism.py (this run's copy): the contact check expects the padded ring when ACP_RING_PAD=1
SR = f"{code}/config/sim_realism.py"
edit(SR, "def ring_geom_names(side):\n",
     "def training_ring(path=None):\n"
     "    \"\"\"fix31r: (radius, ring) the ACP training model must have: FOOT_RING_R / FOOT_RING, or with ACP_RING_PAD=1 the config's\n"
     "    foot_ring_pad (training only; eval / harvest / deploy sims keep the true ring).\"\"\"\n"
     "    if os.environ.get(\"ACP_RING_PAD\", \"0\") != \"1\":\n"
     "        return FOOT_RING_R, FOOT_RING\n"
     "    cfg, _, p = load(path)\n"
     "    c = cfg.get(\"foot_ring_pad\") or {}\n"
     "    r, b, zs = float(c[\"training_ring_r_m\"]), float(c[\"training_beyond_outline_m\"]), float(c[\"training_ring_z_above_sole_m\"])\n"
     "    o, z = b - r, -0.073 + zs\n"
     "    return r, ([(\"toe\", 0.148 + o, y, z) for y in (-0.05, 0.0, 0.05)] +\n"
     "               [(\"heel\", -0.072 - o, y, z) for y in (-0.05, 0.0, 0.05)] +\n"
     "               [(\"side\", x, sy * (0.065 + o), z) for x in (0.0063, 0.0697) for sy in (1.0, -1.0)])\n"
     "\n"
     "\n",
     "before", "fix31r: (radius, ring) the ACP training model")
edit(SR, "    for side in ((\"left\", \"right\") if robot else ()):\n"
         "        for nm, (lab, x, y, z) in zip(ring_geom_names(side), FOOT_RING):\n",
     "    _rr, _ring = training_ring(path)                   # fix31r: padded ring in training with ACP_RING_PAD=1\n"
     "    for side in ((\"left\", \"right\") if robot else ()):\n"
     "        for nm, (lab, x, y, z) in zip(ring_geom_names(side), _ring):\n",
     "replace", "fix31r: padded ring in training with ACP_RING_PAD=1")
edit(SR, "            elif ring and (abs(float(m.geom_size[gid][0]) - FOOT_RING_R) > 1e-6",
     "            elif ring and (abs(float(m.geom_size[gid][0]) - _rr) > 1e-6",
     "replace", "float(m.geom_size[gid][0]) - _rr)")

# ---------------- acp/realism_gate.py: the built ring against the config, stated in the gate's output
RG = f"{code}/acp/realism_gate.py"
edit(RG, "    r = SR.require(\"acp_training\", actual, record=rec)\n",
     "    from gear_sonic.supermimic.assets import ring_geometry      # fix31r: the ring training builds (true or the training pad)\n"
     "    rr_, ring_ = ring_geometry()\n"
     "    actual.update(training_ring_r_m=round(float(rr_), 6), training_beyond_outline_m=round(float(ring_[0][1] + rr_ - 0.148), 6),\n"
     "                  training_ring_z_above_sole_m=round(float(ring_[0][3] + 0.073), 6))\n",
     "before", "fix31r: the ring training builds")
edit(RG, "    if not quiet:\n        print(\"[realism] config %s sha256",
     "    if not quiet:                                                  # fix31r: foot ring and strike perturbation stated\n"
     "        print(\"[realism] foot ring: r %.1f cm, %.1f cm beyond the foot outline, centre %.1f cm above the sole (%s); strike perturbation %s, release %s\"\n"
     "              % (100 * actual[\"training_ring_r_m\"], 100 * actual[\"training_beyond_outline_m\"], 100 * actual[\"training_ring_z_above_sole_m\"],\n"
     "                 \"TRAINING PAD, eval keeps the true ring\" if actual[\"training_beyond_outline_m\"] > 1e-6 else \"true size\",\n"
     "                 \"ON\" if actual[\"training_enabled\"] else \"OFF\", \"ON\" if actual[\"training_release\"] else \"OFF\"), flush=True)\n",
     "before", "fix31r: foot ring and strike perturbation stated")

# ---------------- acp/env.py: horizontal force on all ring spheres per foot (ACP_RING_FACE_ALL)
EN = f"{code}/acp/env.py"
edit(EN, "        self.geom_part = gp\n",
     "        # POOL>\n"
     "        self.ring_all = os.environ.get(\"ACP_RING_FACE_ALL\", \"0\") == \"1\"     # fix31r: ring geoms (any label) -> foot 0 / 1\n"
     "        self.F_ring_xy = torch.zeros(N, 2, device=dev)\n"
     "        if self.ring_all:\n"
     "            gr_ = torch.full((m.ngeom,), -1, dtype=torch.long, device=dev)\n"
     "            for g_ in range(m.ngeom):\n"
     "                nm_ = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g_) or \"\"\n"
     "                if \"_ring_\" in nm_ and (nm_.startswith(\"left_\") or nm_.startswith(\"right_\")):\n"
     "                    gr_[g_] = 0 if nm_.startswith(\"left_\") else 1\n"
     "            if int((gr_ >= 0).sum()) != 20:\n"
     "                raise RuntimeError(f\"ACP_RING_FACE_ALL=1 needs the foot ring (ACP_FOOT_RING=1): {int((gr_ >= 0).sum())} ring geoms\")\n"
     "            self.geom_ring = gr_\n"
     "        # <POOL\n",
     "after", "fix31r: ring geoms (any label)")
edit(EN, "        if self.arm_terms and NT.ARM_POSE:                              # arm pressed to the body: forearm / hand vs torso / pelvis\n",
     "        # POOL>\n"
     "        if self.ring_all:                                               # fix31r: horizontal force on all ring spheres per foot\n"
     "            rg2_ = self.geom_ring[torch.where(env0, g[:, 1], g[:, 0])]\n"
     "            okr2_ = (ok & (rg2_ >= 0)).float()\n"
     "            self.F_ring_xy = torch.zeros(self.N * 2, device=self.dev).index_add_(0, w * 2 + rg2_.clamp(min=0), fxy * okr2_).view(self.N, 2)\n"
     "        # <POOL\n",
     "before", "fix31r: horizontal force on all ring spheres")

# ---------------- acp/zones.py: face force = all-ring horizontal force (ACP_RING_FACE_ALL)
ZN = f"{code}/acp/zones.py"
edit(ZN, "            fforce = NT.face_force(front_any, Fxy[gi, :2], f_toe, NT.TOE_ONLY)\n",
     "            if getattr(self.env, \"ring_all\", False):                    # fix31r: any ring sphere's horizontal force over 20 N\n"
     "                frx_ = self.env.F_ring_xy[gi]\n"
     "                fforce = torch.where(frx_ > NT.F_FACE, frx_, torch.zeros_like(frx_))\n",
     "after", "fix31r: any ring sphere's horizontal force")
# ---------------- acp/zones.py: stair_land pays only a FORWARD up-landing (ACP_FIX_STAIR_LAND_FWD)
# fix31 smoke at 31,000 (2026-12-02): up-only stair_land paid 3 landings on stairs_down goal envs = a foot stepping back UP onto the
# tread it came from (a down route has no forward up-landing); with the per-episode height latch that pays up to 8 per episode for a
# back step. Fix: the settled up-landing pays only when the foot's touchdown lies >= 5 cm ahead of its lift-off along the walking direction.
edit(ZN, "        lift = c_prev[gi, :2] & ~contact\n",
     "        if os.environ.get(\"ACP_FIX_STAIR_LAND_FWD\", \"0\") == \"1\":        # fix31r: lift-off xy per foot (stair_land forward rule)\n"
     "            if getattr(self, \"sl_lxy\", None) is None or self.sl_lxy.shape[0] != N:\n"
     "                self.sl_lxy = torch.full((N, 2, 2), INF, device=self.dev)\n"
     "            self.sl_lxy[gi] = torch.where(lift.unsqueeze(-1), P[gi, :2, :2], self.sl_lxy[gi])\n",
     "after", "fix31r: lift-off xy per foot (stair_land forward rule)")
edit(ZN, "                val_ = PQ3.land_value(sup_, hx, isup, hit_l) * still_\n",
     "                if isup and getattr(self, \"sl_lxy\", None) is not None:     # fix31r: forward up-landings only (no pay for a back step up)\n"
     "                    fwd_ = (((P[gi, :2, :2] - self.sl_lxy[gi]) * uu).sum(-1) > 0.05) & (self.sl_lxy[gi][..., 0] < INF)\n"
     "                    val_ = val_ * fwd_\n",
     "after", "fix31r: forward up-landings only")
# fix31r (ring smoke 2026-12-02): one down-route pay remained with the forward rule - a foot stepping back UP the stairs while the walking
# direction u pointed back up (heading fallback / waypoint behind). Also require the current waypoint's ground height to lie above the
# tread the foot left (climbing toward a higher target): down routes (waypoints on the floor) never pay.
edit(ZN, "                    val_ = val_ * fwd_\n",
     "                    wp_e = self.env.data.goal_wp[clip, self.env.g_wp[gi].clamp(max=self.env.data.goal_wp.shape[1] - 1)]   # fix31r: target above\n"
     "                    val_ = val_ * (wp_e[:, 2:3] > self.d_lift_h[gi] + NT.DROP).float()\n",
     "after", "fix31r: target above")
# fix31r: the remaining down-route pay came with u pointing back up the stairs = a pad-driven env (commanded back / side walk; its target
# replaces the route waypoint). Commanded side / back moves are not climbing: pad envs get no stair_land.
edit(ZN, "                    val_ = val_ * (wp_e[:, 2:3] > self.d_lift_h[gi] + NT.DROP).float()\n",
     "                    pad_e = getattr(self.env, \"pad\", None)                    # fix31r: no stair_land on pad-driven envs\n"
     "                    if pad_e is not None:\n"
     "                        val_ = val_ * (~pad_e.mask[gi]).float().unsqueeze(-1)\n",
     "after", "fix31r: no stair_land on pad-driven envs")
edit(ZN, "            self.sl_up[ids] = -INF; self.sl_dn[ids] = INF; self.sl_xy[ids] = INF\n",
     "            if getattr(self, \"sl_lxy\", None) is not None:             # fix31r: lift-off xy cleared at the episode reset\n"
     "                self.sl_lxy[ids] = INF\n",
     "after", "fix31r: lift-off xy cleared at the episode reset")

# ---------------- config/sim_realism.yaml (this run's copy = the config every sim of this run reads): pad + perturbation off
Y = f"{code}/config/sim_realism.yaml"
edit(Y, "  training_enabled: true\n",
     "  training_enabled: false                # fix31_1gpu ring run (user 2026-12-02: \"turn off the perturbation as well for this run\")\n",
     "replace", "turn off the perturbation as well for this run")
edit(Y, "  training_release: true\n",
     "  training_release: false                # fix31_1gpu ring run: the release only serves the perturbation (zones._apply_pert)\n",
     "replace", "the release only serves the perturbation")
edit(Y, "camera:\n",
     "foot_ring_pad:\n"
     "  # TRAINING ONLY (user 2026-12-02: \"switch the build to the simple padded-ring design\"): the 10 foot-ring spheres per foot become\n"
     "  # spheres of training_ring_r_m centred (training_beyond_outline_m - training_ring_r_m) outside the foot outline point of each\n"
     "  # ring sphere (toe x 0.148, heel x -0.072, sides y +-0.065; ankle_roll_link frame) at training_ring_z_above_sole_m above the\n"
     "  # sole's lowest point (z -0.073): reach 2 cm beyond the outline, bottom 1.0 cm above the sole. Same contype / conaffinity as\n"
     "  # the true ring (prop boxes + tile_walls only, never the physics raster), massless; the 12th vendor sole sphere unchanged.\n"
     "  # Built by assets.ring_geometry() with ACP_RING_PAD=1; the true ring is r 0.015, 0.0 beyond, 0.03 above the sole.\n"
     "  # The eval harness, harvest drive and deploy sim keep the TRUE foot size (their entries do not list this section).\n"
     "  training_ring_r_m: 0.02\n"
     "  training_beyond_outline_m: 0.02\n"
     "  training_ring_z_above_sole_m: 0.03\n"
     "\n",
     "before", "TRAINING ONLY (user 2026-12-02: \"switch the build")
edit(Y, "  acp_training: [solid_obstacles, strike_perturbation.training, speed, contact]\n",
     "  acp_training: [solid_obstacles, strike_perturbation.training, speed, contact, foot_ring_pad]\n",
     "replace", "speed, contact, foot_ring_pad]")
print(f"done ({N_EDIT[0]} edits)" + (" (dry run)" if dry else ""))
