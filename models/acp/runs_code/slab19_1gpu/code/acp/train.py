"""ACP stage 1 on the X2: PPO (Table S6) for the contact-conditioned tracker with oracle contacts.

    python -m acp.train --data cfg/stage1_sets.json --run runs/s1_v1 [--envs 12000] [--iters 30000] [--resume]

Writes ckpt_<it>.pt + latest.pt in the run folder, log.jsonl, and the heartbeat /mnt/filesystem-g4/status/acp.json.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import time
import faulthandler as _fh
import signal as _sig
_fh.register(_sig.SIGUSR1, all_threads=True)   # kill -USR1 <pid>: every thread's Python stack to stderr (hang diagnosis)

import torch
import torch.nn as nn

from acp.data import Dataset
from acp import planner as P
from acp import prof as PROF
from acp import arms as ARMS
from acp import dist as D                  # multi-GPU switch ACP_DIST=1 (acp/dist.py); off: every D call is the old expression
from acp import zones as ZONES
from acp import next_terms as NT          # FT> finetune ramp state (ACP_FT_RAMP; off: FT_R = 1) <FT
# POOL>
from acp import pool as POOL               # planner pool redesign ACP_POOL_Q / _BATCH / _ARCHIVE (acp/pool.py); off: old code path
# <POOL
from acp.env import DT, AcpEnv, G, W

# Table S6
STEPS, EPOCHS, MINIBATCHES, CLIP, VCOEF, GRADNORM, GAMMA, LAM = 24, 5, 8, 0.2, 1.0, 1.0, 0.99, 0.95
LR0, TARGET_KL, ENT = 1e-4, 0.02, 0.006
INIT_STD = 1.0          # paper-silent (rsl_rl default)


class Norm(nn.Module):
    """Running observation normalisation (paper-silent; rsl_rl's empirical normalisation)."""

    def __init__(self, dim):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(1e-4))

    @torch.no_grad()
    def update(self, x):
        b, xm, xv = D.moments(x)                                  # multi-GPU: moments of all ranks' rows
        tot = self.count + b
        d = xm - self.mean
        self.var.copy_((self.var * self.count + xv * b + d**2 * self.count * b / tot) / tot)
        self.mean.add_(d * b / tot)
        self.count.copy_(tot)

    def forward(self, x):
        return ((x - self.mean) / (self.var.sqrt() + 1e-5)).clamp(-10.0, 10.0)


def mlp(i, o):
    return nn.Sequential(nn.Linear(i, 512), nn.ELU(), nn.Linear(512, 256), nn.ELU(), nn.Linear(256, 128), nn.ELU(), nn.Linear(128, o))


class ActorCritic(nn.Module):
    def __init__(self, actor_dim, critic_dim, act_dim):
        super().__init__()
        self.actor, self.critic = mlp(actor_dim, act_dim), mlp(critic_dim, 1)     # 512-256-128 ELU (Table S3 text)
        self.log_std = nn.Parameter(torch.full((act_dim,), float(torch.tensor(INIT_STD).log())))
        self.an, self.cn = Norm(actor_dim), Norm(critic_dim)

    def dist(self, ao):
        return torch.distributions.Normal(self.actor(self.an(ao)), self.log_std.exp().expand(ao.shape[0], -1))

    def value(self, co):
        return self.critic(self.cn(co)).squeeze(-1)


import sys as _sys
_sys.path.insert(0, os.environ.get("ACP_TOOLS_DIR", "/mnt/filesystem-g4/tools"))
from simcheck import alarm as _alarm


def heartbeat(path, **kw):
    if not D.is_main(): return
    kw.update(track="acp", time=time.strftime("%Y-%m-%dT%H:%M:%S%z"), unix=time.time())
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(kw, fh)
    os.replace(tmp, path)


def approach_family_logs(env):
    """Per-family approach pace near faces and lead / trail rates (zones.app_fam, summed since the last call; zeroed here).
    Keys: approach/pace_speed_near_face, pace_mean, pace_over_v0_share, pace_over_050_share, rate_stance_gap_lead / _trail,
    rate_face_before_lift_lead / _trail, crossings_lead / _trail; each overall (cluttered families out, as the multiplier rates)
    and per family (suffix /<family>)."""
    af = getattr(env.zones, "app_fam", None)
    out = {}
    if af is None:
        return out
    a = af.detach().double().cpu(); af.zero_()
    fams = list(env.data.goal_families)
    clut = getattr(env.zones, "fam_clutter", None)
    clut = [bool(x) for x in clut.cpu()] if clut is not None and len(clut) == len(fams) else [False] * len(fams)

    def put(sfx, r):
        if r[0] > 0:
            out["approach/pace_speed_near_face" + sfx] = round(float(r[1] / r[0]), 4)
            out["approach/pace_mean" + sfx] = round(float(r[2] / r[0]), 4)
            out["approach/pace_over_v0_share" + sfx] = round(float(r[3] / r[0]), 4)
            out["approach/pace_over_050_share" + sfx] = round(float(r[4] / r[0]), 4)
        for nm, j in (("lead", 5), ("trail", 8)):
            if r[j] > 0:
                out["approach/crossings_" + nm + sfx] = int(r[j])
                out["approach/rate_stance_gap_" + nm + sfx] = round(float(r[j + 1] / r[j]), 4)
                out["approach/rate_face_before_lift_" + nm + sfx] = round(float(r[j + 2] / r[j]), 4)
    keep = [i for i in range(min(len(fams), a.shape[0])) if not clut[i]]
    if keep:
        put("", a[keep].sum(0))
    for i, f in enumerate(fams[:a.shape[0]]):
        if a[i, 0] > 0 or a[i, 5] + a[i, 8] > 0:
            put("/" + f, a[i])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--envs", type=int, default=12000)
    ap.add_argument("--iters", type=int, default=30000)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ckpt-every", type=int, default=250)
    ap.add_argument("--latest-minutes", type=float, default=20.0, help="also write latest.pt when this many minutes passed since the last save (backup rule: at least every 30 min); 0 = off")
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--njmax", type=int, default=300)
    ap.add_argument("--nconmax", type=int, default=64)
    ap.add_argument("--heartbeat", default="/mnt/filesystem-g4/status/acp.json")
    ap.add_argument("--stage", type=int, default=1)
    ap.add_argument("--init", default="", help="stage 2: the stage-1 checkpoint to start from (used when the run has no latest.pt)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--planner-arch", default="attn")
    ap.add_argument("--planner-init", default="", help="planner weights from acp.planner train (optional)")
    ap.add_argument("--rec-envs", type=int, default=3000)
    ap.add_argument("--replay", type=int, default=1500000)
    ap.add_argument("--eta-obs-max", type=float, default=1.0, help="ceiling of the planner-contact share: 1 - this = reference-contact floor (departure, 2026-11-12)")
    ap.add_argument("--ramp-gate", type=float, default=0.0, help="points: hold the eta ramp while a gated set's finish EMA is this far under its value at the ramp start; 0 = off")
    ap.add_argument("--freeze-planner", default="", help="checkpoint whose planner is loaded and kept fixed (no online updates; 2026-11-12)")
    ap.add_argument("--probe-envs", type=int, default=0, help="envs that always use planner contacts (planner-only finish per set is logged as probe/finish/<set>)")
    ap.add_argument("--gate-backoff", type=int, default=3, help="eta_hold added per iteration under base - 2 gate (probe signal); 1 = hold only, no back-off (2026-11-12)")
    ap.add_argument("--gate-rebase", action="store_true", help="drop the gate base carried in the checkpoint; it is re-learned after 100 updates (2026-11-12)")
    ap.add_argument("--gate-signal", default="train", choices=["train", "probe"], help="ramp gate signal: training finish (all envs) or the planner-only probe envs")
    ap.add_argument("--ramp-gate-sets", default="x2_loco_flat_train,x2_loco_blocks_train")
    ap.add_argument("--eta-anchor-it", type=int, default=-1, help="fixed schedule (2026-11-13): eta_x(it) = min(1, eta_x0 + (it - anchor) / N_ann); no gate, no hold, no ceiling; -1 = off")
    ap.add_argument("--eta-obs0", type=float, default=0.0); ap.add_argument("--eta-rew0", type=float, default=0.0)
    ap.add_argument("--replay-balance", default="none", choices=["none", "set_clip"], help="planner replay sampling: uniform over samples, or balanced data sets -> clips -> frames (2026-11-13)")
    ap.add_argument("--popt-reset", action="store_true", help="fresh planner Adam state (unfreezing a planner whose optimizer state belongs to other weights)")
    ap.add_argument("--u-obs", type=int, default=200); ap.add_argument("--u-rew", type=int, default=700); ap.add_argument("--n-ann", type=int, default=1000)
    ap.add_argument("--bench", type=int, default=0, help="only step the environment this many iterations and print the throughput")
    ap.add_argument("--goal-share", type=float, default=0.5, help="stage 3: share of goal environments (paper: not given)")
    ap.add_argument("--s3-warmup", type=int, default=500, help="stage 3: iterations with goal samples out of the actor loss (paper: 500)")
    ap.add_argument("--s3-paper", type=int, default=0, help="stage 3: the paper's rules (2026-11-13, state/acp.md 17k): success 0.5 m / 0.1 m, "
                    "0.2 m segment cut, per-tile replay with work-per-metre eviction and types -> tiles -> steps sampling, yaw +-0.4, phase 0, "
                    "Table 3 stumbling / slippage, qualifying demotion distance, V_fs value clipping off in the warm-up; 0 = previous behaviour")
    args = ap.parse_args()
    # sim realism (2026-11-30, user: "make it a hard requirement"): config/sim_realism.yaml settings + zero height-field-only obstacles
    # in every trained family of this data cfg, or no training (acp/realism_gate.py; SIM_REALISM_OVERRIDE / ACP_ALLOW_HEIGHTFIELD only)
    from acp import realism_gate as _RG
    try:
        _RG.check(args.data, args.run)
    except _RG._sr().RealismError as e:
        print("\033[1;31m%s\033[0m" % e, flush=True); raise SystemExit(3)
    D.init()
    dev = torch.device(args.device)
    target_kl, ent = {1: (TARGET_KL, ENT), 2: (0.01, 0.005), 3: (0.01, 0.002)}[args.stage]   # Table S6
    # FT> finetune switches (ops_g8/fresh_run.sh MODE=finetune; user 2026-12-01: "delicate and minute alterations"). Unset = unchanged.
    #   ACP_FT_KL / ACP_FT_ENT / ACP_FT_CLIP: target KL, entropy coefficient, PPO policy clip (value clip stays CLIP)
    #   ACP_FT_LR_MAX: ceiling of the adaptive actor LR;  ACP_FT_STD_CAP=1: action std never above the anchor's (or the start's)
    #   ACP_FT_ANCHOR_CKPT + ACP_FT_ANCHOR_W: KL(pi || frozen release actor) on the reference envs, weight W, added to the actor loss
    #   ACP_FT_PLR0: planner LR at the ramp start, linear to its own LR (1e-4, Table S5) at FT_R = 1
    _fe = os.environ.get
    target_kl = float(_fe("ACP_FT_KL") or target_kl); ent = float(_fe("ACP_FT_ENT") or ent)
    clip = float(_fe("ACP_FT_CLIP") or CLIP); ft_lr_max = float(_fe("ACP_FT_LR_MAX") or 0)
    ft_std_cap = _fe("ACP_FT_STD_CAP") == "1"; ft_anchor_w = float(_fe("ACP_FT_ANCHOR_W") or 0); ft_plr0 = float(_fe("ACP_FT_PLR0") or 0)
    if NT.FT_RAMP or ft_lr_max or ft_anchor_w or _fe("ACP_FT_KL"):
        print(f"[ft] target_kl {target_kl} ent {ent} clip {clip} lr_max {ft_lr_max or 'off'} std_cap {ft_std_cap} anchor_w {ft_anchor_w} "
              f"plr0 {ft_plr0 or 'off'} ramp {NT.FT_RAMP} from it {NT.FT_IT0}", flush=True)
    # <FT
    torch.manual_seed(D.seed(args.seed))
    os.makedirs(args.run, exist_ok=True)
    data = Dataset(args.data, dev, cache=os.path.join(os.path.dirname(args.data), "labels_" + os.path.basename(args.data) + ".pt"))
    try:                                                # obstacle contact = floor contact, foot collider (config contact; 2026-11-30 late)
        _RG.check_model(data.x2.model, args.run)
    except _RG._sr().RealismError as e:
        print("\033[1;31m%s\033[0m" % e, flush=True); raise SystemExit(3)
    m = data.motion
    print(f"[data] clips {len(m.names)} frames {m.num_frames} ({m.num_frames / 50 / 60:.1f} min) prop slots {data.terrain.num_slots} "
          f"contact frac per body {[round(float(x), 3) for x in data.contact.float().mean(0)]} occ {[round(float(x), 3) for x in data.occ.float().mean(0)]}", flush=True)
    env = AcpEnv(data, D.split(args.envs, exact=True), seed=D.seed(args.seed), njmax=args.njmax, nconmax=args.nconmax)
    N, A = D.split(args.envs, exact=True), env.NJ
    env.id0 = D.rank * N                                          # multi-GPU: this rank's envs are ids [id0, id0 + N) of the run
    ac = ActorCritic(env.actor_dim, env.critic_dim, A).to(dev)
    opt = torch.optim.Adam(ac.parameters(), lr=LR0)
    lr, it0 = LR0, 0
    latest = os.path.join(args.run, "latest.pt")
    ck = None
    if not (args.resume and os.path.exists(latest)) and args.init:
        latest_src = args.init
    else:
        latest_src = latest
    if (args.resume or args.init) and os.path.exists(latest_src):
        ck = D.shard_ckpt(torch.load(latest_src, map_location=dev), N)
        st = ck["model"]; wide = False
        for key, nm, dim in (("actor", "an", env.actor_dim), ("critic", "cn", env.critic_dim)):   # arm command: wider inputs
            pad = ARMS.widen(st, key, dim)
            if pad:
                wide = True
                st[nm + ".mean"] = torch.cat((st[nm + ".mean"], torch.zeros(pad, device=dev))); st[nm + ".var"] = torch.cat((st[nm + ".var"], torch.ones(pad, device=dev)))
        ac.load_state_dict(st)
        if wide:
            print(f"[resume] inputs widened to actor {env.actor_dim} / critic {env.critic_dim} (arm command, new columns zero); fresh Adam state", flush=True)
        else:
            opt.load_state_dict(ck["opt"])
        lr, it0 = ck["lr"], ck["it"]
        env.phase.copy_(ck["phase"]) if ck["phase"].shape == env.phase.shape else env.phase.fill_(float(ck["phase"].mean()))
        print(f"[resume] {latest_src} at iteration {it0}, lr {lr:.2e}, mean phase {float(env.phase.mean()):.3f}", flush=True)
    print(f"[env] envs {N} actor {env.actor_dim} critic {env.critic_dim} actions {A}", flush=True)
    pl = popt = replay = None
    # POOL>
    pool_arch = None                                             # per-route archive (ACP_POOL_ARCHIVE)
    # <POOL
    s2_start = it0
    if args.stage >= 2:
        env.csi = False                                           # Stage 2: initial phase U(0, 0.98)
        hd = 5 * env.PROP
        pl = P.build(args.planner_arch, hd).to(dev)
        if ck is not None and ck.get("planner") is not None:
            pl.load_state_dict(ck["planner"]); s2_start = ck.get("s2_start", it0)
        elif args.planner_init:
            pk = torch.load(args.planner_init, map_location=dev)
            assert pk["arch"] == args.planner_arch, (pk["arch"], args.planner_arch)
            pl.load_state_dict(pk["net"])
        else:                                                    # input statistics from the tracker's running normalisers
            pl.h_mu.copy_(ac.an.mean[:hd]); pl.h_sd.copy_(ac.an.var[:hd].sqrt().clamp(min=1e-3))
            sm, sv = ac.cn.mean[env.PROP:env.PROP + 187], ac.cn.var[env.PROP:env.PROP + 187]
            pl.s_mu.fill_(float(sm.mean())); pl.s_sd.fill_(float((sv.mean() + sm.var()).sqrt().clamp(min=1e-3)))
        popt = torch.optim.Adam(pl.parameters(), lr=1e-4)        # Table S5
        if ck is not None and ck.get("popt") is not None and not (args.popt_reset and latest_src != os.path.join(args.run, "latest.pt")):
            popt.load_state_dict(ck["popt"])                    # --popt-reset applies to the init checkpoint only, not to own resumes
        if args.freeze_planner:
            pl.load_state_dict(torch.load(args.freeze_planner, map_location=dev, weights_only=False)["planner"])
            print(f"[stage 2] planner frozen at {args.freeze_planner}", flush=True)
        pl.eval()
        env.planner = pl
        if os.environ.get("ACP_REC_MAXT") == "auto" and hasattr(data, "goal_T"):   # the recorder keeps the longest goal episode whole
            P.Recorder.MAXT = max(500, int(data.goal_T.max()))                   # (user, 2026-11-28: a successful walk on a long route
            print(f"[recorder] MAXT {P.Recorder.MAXT} steps ({P.Recorder.MAXT / 50:.0f} s)", flush=True)   # must not be cut or ignored)
        env.rec = P.Recorder(min(D.split(args.rec_envs), N), hd, dev)
        if args.stage == 3 and args.s3_paper:                    # paper stage-3 buffer: types = reference sets + goal families
            ns0 = len(data.set_names)
            clip_type = torch.where(data.is_goal, ns0 + data.goal_family.clamp(min=0), data.clip_set)
            # POOL>
            _TR = P.TileReplay                                   # ACP_POOL_Q: the next line builds a QTileReplay (no second buffer)
            if POOL.Q_ON:
                P.TileReplay = P.QTileReplay
            # <POOL
            replay = P.TileReplay(D.split(args.replay), hd, dev, clip_type)
            # POOL>
            P.TileReplay = _TR
            if POOL.Q_ON:                                        # per-route quality key, rank weights, target weights
                print(f"[pool] ACP_POOL_Q on: per-route Q = contacts + 0.2 x instability, keep {replay.keep} walks per route, "
                      f"sampling 2^-rank within a route, targets near contact events x{POOL.EV_W}", flush=True)
                if POOL.META_ON:
                    print(f"[pool] planner feedback: admit {'age (band ' + str(POOL.NEAR) + ' / same bucket)' if POOL.ADMIT_AGE else 'best'}, "
                          f"newest slot {int(POOL.NEWEST)}, rebalance {int(POOL.REBAL)}, score {'v2 ' + str(POOL.PQ_W) if POOL.QV2_ON else 'v1'}, "
                          f"weights {POOL.WMODE} (beta {POOL.BETA}, clip {POOL.ADV_CLIP})", flush=True)
                if POOL.ARCHIVE_ON:
                    pool_arch =POOL.RouteArchive(os.path.join(args.run, "pool_archive"), D.rank, D.world, clip_type, dev)
                    nl = pool_arch.load()
                    print(f"[pool] ACP_POOL_ARCHIVE on: best {POOL.ARCH_K} walks per route, rank-local, {nl} walks loaded "
                          f"({pool_arch.size} samples), archive share of planner samples {POOL.ARCH_SHARE}", flush=True)
            # <POOL
            replay_names = list(data.set_names) + ["goal_" + f for f in data.goal_families]
            env.paper_s3 = True
            print(f"[stage 3] paper rules on: TileReplay over {int(replay.n_sets)} types ({len(data.goal_families)} goal families), "
                  f"capacity {args.replay}", flush=True)
        else:
            replay = P.Replay(D.split(args.replay), hd, dev, clip_set=data.clip_set, balance=args.replay_balance)
            replay_names = list(data.set_names)
        if os.environ.get("ACP_SMOKE_PREFILL"):                  # CPU smoke only: random samples with real clip ids, so that a
            k = int(os.environ["ACP_SMOKE_PREFILL"])              # 3-iteration run reaches the 1,000-entry update threshold
            cl = torch.multinomial(data.clip_w, k, replacement=True).to(dev)
            smk = (torch.randn(k, hd, device=dev), torch.randn(k, P.NP, device=dev), torch.randn(k, 3, device=dev),
                   torch.randn(k, P.NB, 3, device=dev) * 0.3, torch.rand(k, P.NB, device=dev) < 0.5, cl)
            if getattr(replay, "episodic", False):                  # whole fake episodes of 50 samples, one clip each
                e = torch.arange(k, device=dev) // 50
                cl = cl[e * 50]; smk = smk[:5] + (cl,)
                replay.push_episodes(*smk, e, torch.rand(int(e.max()) + 1, device=dev))
            else:
                replay.push(*smk)
            print(f"[smoke] replay prefilled with {k} random samples (ACP_SMOKE_PREFILL; never set in training)", flush=True)
        if args.eta_anchor_it >= 0:
            # slab19 (ACP_SLAB_FREEZE=1): a frozen planner is allowed with the fixed schedule once eta is 1 (stage 3 from a stage-3 checkpoint)
            assert args.ramp_gate == 0 and (not args.freeze_planner or os.environ.get("ACP_SLAB_FREEZE", "0") == "1"), "fixed eta schedule: no ramp gate, planner co-trained"
            print(f"[schedule] FIXED: eta_obs = min(1, {args.eta_obs0} + (it - {args.eta_anchor_it}) / {args.n_ann}), "
                  f"eta_rew = min(1, {args.eta_rew0} + (it - {args.eta_anchor_it}) / {args.n_ann}); replay sampling {args.replay_balance}", flush=True)
        print(f"[stage 2] planner {args.planner_arch} ({sum(p.numel() for p in pl.parameters())} parameters), stage-2 start iteration {s2_start}, "
              f"u_obs {args.u_obs} u_rew {args.u_rew} N_ann {args.n_ann}, recorder envs {env.rec.n}", flush=True)
    vfs = vfs_n = vopt = None
    s3_start = it0
    gm = torch.zeros(N, dtype=torch.bool, device=dev)
    if args.stage == 3:                                           # goal environments, V_fs (fixed lr 1e-3), curriculum state
        env.setup_goals(args.goal_share)
        gm = env.goal_env
        vfs, vfs_n = mlp(env.goal_critic_dim, 1).to(dev), Norm(env.goal_critic_dim).to(dev)
        vopt = torch.optim.Adam(vfs.parameters(), lr=1e-3)
        if ck is not None and ck.get("vfs") is not None:
            vs, vn = dict(ck["vfs"]), dict(ck["vfs_norm"])
            pad = 0
            if vs["0.weight"].shape[1] < env.goal_critic_dim:            # arm command: wider V_fs input
                pad = env.goal_critic_dim - vs["0.weight"].shape[1]
                vs["0.weight"] = torch.cat((vs["0.weight"], torch.zeros(vs["0.weight"].shape[0], pad, device=dev)), 1)
                vn["mean"] = torch.cat((vn["mean"], torch.zeros(pad, device=dev))); vn["var"] = torch.cat((vn["var"], torch.ones(pad, device=dev)))
            vfs.load_state_dict(vs); vfs_n.load_state_dict(vn)
            if not pad:
                vopt.load_state_dict(ck["vopt"])
            s3_start = ck.get("s3_start", it0)
            if ck.get("g_level") is not None:
                fams = list(env.data.goal_families)
                old = ck.get("goal_families") or [f for f in fams if f not in ARMS.NEW_V5_FAMILIES]
                M = ck["g_level"].shape[0]                       # environment count of the checkpoint (2026-11-30, test_dist8: a 36,000-env
                if M == N:                                       # checkpoint into 96,000 envs used to drop every goal level to 0)
                    gm_old = gm
                else:                                            # the checkpoint's goal-env mask, rebuilt with env.setup_goals' formula
                    i_ = torch.arange(M, device=dev, dtype=torch.float64)
                    gm_old = torch.floor((i_ + 1) * args.goal_share) > torch.floor(i_ * args.goal_share)
                k = torch.cumsum(gm_old.long(), 0) - 1           # the checkpoint's env -> family layout: saved (g_fam), else round-robin
                gf_old = ck["g_fam"].to(dev) if ck.get("g_fam") is not None else torch.where(gm_old, k % len(old), torch.zeros_like(k))
                if M == N and old == fams and bool((gf_old == env.g_fam).all()):
                    env.g_level.copy_(ck["g_level"]); env.g_ema.copy_(ck["g_ema"])
                else:                                             # families changed (2026-11-27: extended_v5 added 8): per family by
                    # or the layout changed (ACP_GOAL_FAM_W): per family by name; new families start at level 0.
                    # Levels are spread as in the checkpoint (sampled from the family's old envs), not set to the mean.
                    lv0, em0 = ck["g_level"].to(dev).float(), ck["g_ema"].to(dev)
                    env.g_level.zero_(); env.g_ema.zero_()
                    for fi, fname in enumerate(fams):
                        if fname in old:
                            sel_o = gm_old & (gf_old == old.index(fname)); sel_n = gm & (env.g_fam == fi)
                            io, in_ = sel_o.nonzero().flatten(), sel_n.nonzero().flatten()
                            if len(io) and len(in_):                 # offset by the rank's first env id: ranks sample different old envs
                                pick = io[(torch.arange(len(in_), device=dev) + getattr(env, "id0", 0)) % len(io)]
                                env.g_level[in_] = lv0[pick].long(); env.g_ema[in_] = em0[pick]
                    print(f"[stage 3] goal families or env count changed ({len(old)} -> {len(fams)} families, {M} -> {N} envs): levels carried by name, new start at 0", flush=True)
        print(f"[stage 3] goal envs {int(gm.sum())} of {N}, families {env.data.goal_families}, stage-3 start iteration {s3_start}, "
              f"warm-up {args.s3_warmup}, V_fs input {env.goal_critic_dim}", flush=True)
    pstat = dict(aff=0.0, occ=0.0, new=0, updates=0)
    D.broadcast(ac, pl, vfs, vfs_n)                               # multi-GPU: every rank starts from rank 0's weights
    env.reset_all()
    ao, co = env.observe()
    B = N * STEPS
    gdim = env.goal_critic_dim if args.stage == 3 else 1
    buf = dict(ao=torch.zeros(STEPS, N, env.actor_dim, device=dev), co=torch.zeros(STEPS, N, env.critic_dim, device=dev),
               cg=torch.zeros(STEPS, N, gdim, device=dev),
               a=torch.zeros(STEPS, N, A, device=dev), logp=torch.zeros(STEPS, N, device=dev), r=torch.zeros(STEPS, N, device=dev),
               v=torch.zeros(STEPS, N, device=dev), done=torch.zeros(STEPS, N, device=dev), mu=torch.zeros(STEPS, N, A, device=dev),
               std=torch.zeros(STEPS, N, A, device=dev))
    acc, nacc = {}, 0
    ep = dict(done=0.0, term=0.0, fin=0.0, bad=0.0)
    nset = len(data.set_names)
    set_done, set_fin = torch.zeros(nset, device=dev), torch.zeros(nset, device=dev)
    t_log, steps_log = time.time(), 0
    logf = open(os.path.join(args.run, "log.jsonl") if D.is_main() else os.devnull, "a")
    metf = open(os.path.join(args.run, "metrics.jsonl") if D.is_main() else os.devnull, "a")
    # TensorBoard (user, 2026-11-30: "log them"): every metrics row of a log step, rank 0 only, into <run>/tb (acp/tblog.py, no
    # tensorboard package needed); plus rolling mean / slope / stable flag over the last 30 log points for the approach, zone, goal
    # and finish metrics. ACP_TB=0 turns it off.
    from acp import tblog as _TBL
    tbw = _TBL.TB(os.path.join(args.run, "tb")) if (D.is_main() and os.environ.get("ACP_TB", "1") == "1") else None
    tbroll = _TBL.Rolling(k=30)     # one row per iteration: every paper term, raw and weighted
    cnt, gpu = {}, {}
    t_it = time.time()
    t_saved = time.time()
    gate_ids = [i for i, nm in enumerate(data.set_names) if nm in args.ramp_gate_sets.split(",")]
    gate_ema = {g: None for g in gate_ids}; gate_n = {g: 0 for g in gate_ids}
    if args.stage >= 2 and args.probe_envs > 0:
        env.probe = torch.zeros(N, dtype=torch.bool, device=dev); env.probe[torch.randperm(N, device=dev)[:D.split(args.probe_envs)]] = True
        print(f"[stage 2] probe envs {args.probe_envs} (planner contacts always); gate signal {args.gate_signal}", flush=True)
    eta_hold = int(ck.get("eta_hold", 0)) if ck is not None else 0
    gate_base = {int(k): v for k, v in (ck.get("gate_base") or {}).items()} if ck is not None else {}
    if ck is not None and ck.get("gate_signal", "train") != args.gate_signal:
        gate_base = {}                                            # a base from another signal does not carry over
    if args.gate_rebase: gate_base = {}
    print(f"[schedule] eta_hold {eta_hold} carried from the checkpoint", flush=True)   # stage 3 continues the ramp
    zsched = ZONES.ZoneSchedule(args.run, env.zones, env.data.goal_families, it0) if (env.zones is not None and args.stage == 3) else None
    if getattr(env, "app_w", None) is not None and os.path.exists(os.path.join(args.run, "approach_state.json")):   # resume the multipliers
        _as = json.load(open(os.path.join(args.run, "approach_state.json")))
        env.app_w.lam.update(_as.get("lam", {})); env.app_w.ema.update(_as.get("ema", {}))
    if zsched is not None:
        print(f"[zone] stage {env.zones.stage} (SX {env.zones.SX}, SZ {env.zones.SZ}, W {env.zones.W}); stages {ZONES.STAGES}; auto {ZONES.AUTO}", flush=True)
    # POOL>
    if POOL.BATCH_ON and args.stage == 3:                         # route batches, rotated every POOL.ROTATE iterations (iteration-based)
        env.pool_batch = POOL.RouteBatch(env, seed=args.seed, rank=D.rank)
        print(f"[pool] ACP_POOL_BATCH on: rotate every {POOL.ROTATE} its, ~{POOL.ENVS_PER_ROUTE:g} envs per route, "
              f"{POOL.RANDOM_SHARE:g} of goal resets on random routes", flush=True)
    if POOL.ARCHIVE_ON and pool_arch is None:
        print("[pool] ACP_POOL_ARCHIVE needs ACP_POOL_Q and the stage-3 paper buffer: archive off", flush=True)
    # <POOL
    # FT> frozen release actor (anchor) and the std ceiling; LR ceiling applied to the resumed LR
    ft_ref, ft_lstd = None, None
    if ft_anchor_w > 0 or ft_std_cap:
        import copy as _copy
        ft_ref = _copy.deepcopy(ac)
        if _fe("ACP_FT_ANCHOR_CKPT"):
            _rs = torch.load(_fe("ACP_FT_ANCHOR_CKPT"), map_location=dev, weights_only=False)["model"]
            for key, nm, dim in (("actor", "an", env.actor_dim), ("critic", "cn", env.critic_dim)):
                pad = ARMS.widen(_rs, key, dim)
                if pad:
                    _rs[nm + ".mean"] = torch.cat((_rs[nm + ".mean"], torch.zeros(pad, device=dev))); _rs[nm + ".var"] = torch.cat((_rs[nm + ".var"], torch.ones(pad, device=dev)))
            ft_ref.load_state_dict(_rs)
        elif ft_anchor_w > 0:
            raise SystemExit("ACP_FT_ANCHOR_W needs ACP_FT_ANCHOR_CKPT (the release checkpoint; a resume must not re-anchor on itself)")
        for _p in ft_ref.parameters():
            _p.requires_grad_(False)
        ft_lstd = ft_ref.log_std.detach().clone()
        if float(_fe("ACP_FT_STD_MULT") or 0) > 0:                  # fix31: ceiling = k x the start / anchor per-joint std
            ft_lstd = ft_lstd + __import__("math").log(float(_fe("ACP_FT_STD_MULT")))
        ft_grp = None
        if _fe("ACP_FT_STD_MULT_ARM") or _fe("ACP_FT_STD_MULT_LEG"):   # fix31g: ceiling per group (arms 1.0 x, legs 1.2 x the start std)
            ft_grp = torch.tensor([any(k_ in n_ for k_ in ("shoulder", "elbow", "wrist")) for n_ in env.x2.joint_names], device=ft_lstd.device)
            _ma = float(_fe("ACP_FT_STD_MULT_ARM") or _fe("ACP_FT_STD_MULT") or 1.0); _ml = float(_fe("ACP_FT_STD_MULT_LEG") or _fe("ACP_FT_STD_MULT") or 1.0)
            ft_lstd = ft_ref.log_std.detach().clone() + torch.where(ft_grp, __import__("math").log(_ma), __import__("math").log(_ml))
            print(f"[ft] std ceiling per group: arms x{_ma:g} (mean {float(ft_lstd[ft_grp].exp().mean()):.4f}, {int(ft_grp.sum())} joints), "
                  f"legs / waist / head x{_ml:g} (mean {float(ft_lstd[~ft_grp].exp().mean()):.4f})", flush=True)
        print(f"[ft] anchor {_fe('ACP_FT_ANCHOR_CKPT') or '(start weights)'}: std {float(ft_lstd.exp().mean()):.4f}", flush=True)
    if ft_lr_max:
        lr = min(lr, ft_lr_max)
    if _fe("ACP_FT_LR0") and it0 == int(_fe("ACP_FT_LR0_IT") or -1):   # gaitall: start LR on the fresh start only (stage-3 adaptive after)
        print(f"[ft] actor lr at the start {lr:.2e} -> {float(_fe('ACP_FT_LR0')):.2e} (ACP_FT_LR0, iteration {it0})", flush=True)
        lr = float(_fe("ACP_FT_LR0"))
    ft_akl = []
    # <FT
    for it in range(it0, args.iters):
        _pt0 = PROF.begin(it)
        NT.ft_set(it)                                            # FT: ramp factor (1.0 unless ACP_FT_RAMP)
        P.POOL.PQ3.set_it(it)                                    # pqv3: swing_clear / bump ramp (acp/pq3.py)
        # POOL>
        from acp import pq3_alt as ALT_                          # partc:it Part C: bad spots expire by iteration
        ALT_.set_it(it)
        # <POOL
        if popt is not None and ft_plr0 > 0:                     # FT: gentle planner updates at the start
            for gp in popt.param_groups:
                gp["lr"] = ft_plr0 + (1e-4 - ft_plr0) * NT.FT_R
        # POOL>
        if (POOL.META_ON or POOL.QV2_ON) and getattr(replay, "it_now", None) is not None:
            replay.it_now = it                                    # age stamp of the walks flushed this iteration
            env.pool_it = it                                      # (probe / walk log stamps)
        if (env.pool_batch is not None or pool_arch is not None) and POOL.rotation_due(it, it0):
            if pool_arch is not None and it > it0:                # save each route's best walks before the batch changes
                if POOL.META_ON or POOL.QV2_ON:                   # per-rotation counters (deltas) + direct table counts
                    if not hasattr(pool_arch, "_rl_it"):
                        pool_arch._rl_it = it0
                    POOL.rot_log_begin(replay, pool_arch)
                pool_arch.merge(replay); pool_arch.save()
                if POOL.META_ON or POOL.QV2_ON:
                    POOL.rot_log_end(replay, pool_arch, it)
            if env.pool_batch is not None:
                env.pool_batch.rotate(it // POOL.ROTATE)
        # <POOL
        it_zf = it_zh = None
        it_acc = {}
        it_fam = None                                             # per goal family: episodes, successes, falls, progress, planned-target checks
        it_fh = None                                              # Q_stairs (ACP_FH_LOG): touchdown miss / support per family
        it_sl = None                                              # slab19 (ACP_SLAB): gate deficit, face hits, support, speeds
        if args.stage >= 2:                                       # Eq. 3: linear schedules, the reward one starts later
            if args.ramp_gate > 0 and it > it0:                       # per-set gate on the ramp (2026-11-12)
                sd, sf = (it_p_done, it_p_fin) if args.gate_signal == "probe" else (it_set_done, it_set_fin)
                for g in gate_ids:
                    if float(sd[g]) > 0:
                        r = float(sf[g] / sd[g]); gate_ema[g] = r if gate_ema[g] is None else 0.98 * gate_ema[g] + 0.02 * r; gate_n[g] += 1
                if args.gate_signal == "probe":                          # planner-only finish: base = best EMA seen after 100 updates;
                    ready = [g for g in gate_ids if gate_n[g] >= 100]      # hold the ramp under base - gate, back it off under base - 2 gate
                    for g in ready: gate_base[g] = max(gate_base.get(g, 0.0), gate_ema[g])
                    if any(gate_ema[g] < gate_base[g] - 2 * args.ramp_gate / 100 for g in ready): eta_hold += args.gate_backoff
                    elif any(gate_ema[g] < gate_base[g] - args.ramp_gate / 100 for g in ready): eta_hold += 1
                elif it - s2_start - eta_hold <= args.u_obs:
                    if all(gate_ema[g] is not None for g in gate_ids): gate_base = dict(gate_ema)
                elif gate_base and any(gate_ema[g] is not None and gate_ema[g] < gate_base[g] - args.ramp_gate / 100 for g in gate_ids):
                    eta_hold += 1
            if args.eta_anchor_it >= 0:                             # fixed linear schedule from the flags (2026-11-13, user):
                k = (it - args.eta_anchor_it) / args.n_ann               # both at slope 1 / N_ann from their anchor values, to 1
                env.eta_obs = min(1.0, max(0.0, args.eta_obs0 + k))
                env.eta_rew = min(1.0, max(0.0, args.eta_rew0 + k))
            else:
                u = it - s2_start - eta_hold
                env.eta_obs = min(args.eta_obs_max, max(0.0, (u - args.u_obs) / args.n_ann))
                env.eta_rew = min(1.0, max(0.0, (u - args.u_rew) / args.n_ann))
            env.plan_stats.zero_()
        it_set_done, it_set_fin = torch.zeros(nset, device=dev), torch.zeros(nset, device=dev)
        it_p_done, it_p_fin = torch.zeros(nset, device=dev), torch.zeros(nset, device=dev)
        with torch.no_grad():
            for s in range(STEPS):
                PROF.push("tracker/policy_forward")
                ac.an.update(ao)
                if args.stage == 3:
                    cg = env.critic_goal
                    if D.any_true(bool((~gm).any())):
                        ac.cn.update(co[~gm])
                    vfs_n.update(cg[gm])
                    buf["cg"][s] = cg
                else:
                    ac.cn.update(co)
                dist = ac.dist(ao)
                a = dist.sample()
                v = ac.value(co)
                if args.stage == 3:
                    v = torch.where(gm, vfs(vfs_n(cg)).squeeze(-1), v)
                buf["ao"][s], buf["co"][s], buf["a"][s], buf["v"][s] = ao, co, a, v
                buf["logp"][s], buf["mu"][s], buf["std"][s] = dist.log_prob(a).sum(-1), dist.mean, dist.stddev
                PROF.pop(); PROF.push("env/step_rewards_bookkeeping")
                r, term, timeout, info = env.step(a)
                PROF.pop(); PROF.push("env/observe_other")
                buf["r"][s] = r + GAMMA * v * timeout.float()            # bootstrap on time-outs (rsl_rl)
                buf["done"][s] = (term | timeout).float()
                ao, co = env.observe()
                PROF.pop(); PROF.push("other/rollout_stats")
                for k, x in info["terms"].items():
                    acc[k] = acc.get(k, 0.0) + x
                for k in ("e_pos", "e_rot", "e_joint", "e_contact_pos", "contact_match", "c_ref_frac", "c_meas_frac", "speed", "ref_speed"):
                    acc[k] = acc.get(k, 0.0) + info[k]
                acc["reward"] = acc.get("reward", 0.0) + r.mean()
                nacc += 1
                for k in ("term_pos", "term_rot", "timeout", "place_sum", "place_n"):
                    cnt[k] = cnt.get(k, 0.0) + info[k]
                for k, x in info["terms"].items():
                    it_acc[k] = it_acc.get(k, 0.0) + x
                for k in ("e_pos", "e_rot", "e_joint", "e_contact_pos", "contact_match", "c_ref_frac", "c_meas_frac", "speed", "ref_speed",
                          "done", "term", "finished", "bad", "term_pos", "term_rot", "timeout", "place_sum", "place_n"):
                    it_acc[k] = it_acc.get(k, 0.0) + info[k]
                it_acc["reward"] = it_acc.get("reward", 0.0) + r.mean()
                it_set_done.index_add_(0, info["set"], info["done_mask"].float()); it_set_fin.index_add_(0, info["set"], info["finished_mask"].float())
                if getattr(env, "probe", None) is not None:
                    it_p_done.index_add_(0, info["set"], (info["done_mask"] & env.probe).float()); it_p_fin.index_add_(0, info["set"], (info["finished_mask"] & env.probe).float())
                if args.stage == 3:
                    for k in ("goal_done", "goal_success", "goal_fall", "goal_wp"):
                        it_acc[k] = it_acc.get(k, 0.0) + info[k]
                    if "goal_fam" in info:
                        it_fam = info["goal_fam"] if it_fam is None else it_fam + info["goal_fam"]
                    if "fh_fam" in info:
                        it_fh = info["fh_fam"] if it_fh is None else it_fh + info["fh_fam"]
                    if "sl_fam" in info:                                  # slab19 (ACP_SLAB): quality sums per family
                        it_sl = info["sl_fam"] if it_sl is None else it_sl + info["sl_fam"]
                    if "zone_fam" in info:
                        it_zf = info["zone_fam"] if it_zf is None else it_zf + info["zone_fam"]
                        it_zh = info["zone_hist"] if it_zh is None else it_zh + info["zone_hist"]
                for k in ("hs_adm", "hs_clean"):                          # clean hindsight (ACP_CLEAN_HINDSIGHT): admitted vs successful
                    if k in info:
                        it_acc[k] = it_acc.get(k, 0.0) + info[k]
                ep["done"] += float(info["done"]); ep["term"] += float(info["term"]); ep["fin"] += float(info["finished"]); ep["bad"] += float(info["bad"])
                set_done.index_add_(0, info["set"], info["done_mask"].float()); set_fin.index_add_(0, info["set"], info["finished_mask"].float())
                PROF.pop()
            steps_log += B
            if args.bench:
                if it + 1 - it0 >= args.bench:
                    dt = time.time() - t_log
                    print(f"[bench] envs {N}: {steps_log / dt:.0f} env-steps/s ({dt / args.bench:.2f} s per {STEPS}-step rollout), "
                          f"GPU mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GB torch", flush=True)
                    return
                if it == it0:
                    t_log, steps_log = time.time(), 0                 # skip the compile
                continue
            PROF.push("tracker/ppo_update")
            last_v = ac.value(co)
            if args.stage == 3:
                last_v = torch.where(gm, vfs(vfs_n(env.critic_goal)).squeeze(-1), last_v)
            adv = torch.zeros_like(buf["r"])
            g = torch.zeros(N, device=dev)
            for s in reversed(range(STEPS)):
                nv = last_v if s == STEPS - 1 else buf["v"][s + 1]
                nd = 1.0 - buf["done"][s]
                delta = buf["r"][s] + GAMMA * nv * nd - buf["v"][s]
                g = delta + GAMMA * LAM * nd * g
                adv[s] = g
            ret = adv + buf["v"]
            if args.stage == 3:                                   # advantages normalised separately per environment type
                for msk in (gm, ~gm):
                    if D.any_true(bool(msk.any())):
                        adv[:, msk] = D.normalize(adv[:, msk])
            else:
                adv = D.normalize(adv)                            # multi-GPU: mean / std of all ranks
        flat = {k: x.reshape(B, *x.shape[2:]) for k, x in buf.items()}
        adv_f, ret_f = adv.reshape(B), ret.reshape(B)
        gm_f = gm.unsqueeze(0).expand(STEPS, -1).reshape(B)
        warm = args.stage == 3 and (it - s3_start) < args.s3_warmup
        vgl = []
        kls, vls, pls = [], [], []
        ft_akl.clear()                                            # FT
        for _ in range(EPOCHS):
            perm = torch.randperm(B, device=dev)
            for mb in perm.chunk(MINIBATCHES):
                dist = ac.dist(flat["ao"][mb])
                logp = dist.log_prob(flat["a"][mb]).sum(-1)
                v = ac.value(flat["co"][mb])
                with torch.no_grad():
                    mu0, s0 = flat["mu"][mb], flat["std"][mb]
                    kl = (torch.log(dist.stddev / s0) + (s0**2 + (mu0 - dist.mean) ** 2) / (2 * dist.stddev**2) - 0.5).sum(-1).mean()
                    kl = D.mean(kl)                               # multi-GPU: the adaptive LR sees the global KL
                    if kl > 2 * target_kl:
                        lr = max(min(1e-5, ft_lr_max or 1e-5), lr / 1.5)
                    elif kl < target_kl / 2 and kl > 0:
                        lr = min(ft_lr_max or 1e-2, lr * 1.5)       # FT: ceiling ACP_FT_LR_MAX
                    for gp in opt.param_groups:
                        gp["lr"] = lr
                ratio = (logp - flat["logp"][mb]).exp()
                a_ = adv_f[mb]
                pw = torch.ones_like(a_) if not warm else (~gm_f[mb]).float()   # warm-up: goal samples out of the actor loss
                if warm:                                          # stage-3 warm-up: goal samples out of the actor loss
                    pl_ = -(torch.min(ratio * a_, ratio.clamp(1 - clip, 1 + clip) * a_) * pw).sum() / D.count(pw.sum()).clamp(min=1.0)
                else:                                             # stages 1, 2 (unchanged) and stage 3 after the warm-up
                    pl_ = -torch.min(ratio * a_, ratio.clamp(1 - clip, 1 + clip) * a_).mean()
                v0 = flat["v"][mb]
                if args.stage == 3:
                    g_ = gm_f[mb]
                    v = torch.where(g_, vfs(vfs_n(flat["cg"][mb])).squeeze(-1), v)
                vc = v0 + (v - v0).clamp(-CLIP, CLIP)
                vle = torch.max((v - ret_f[mb]) ** 2, (vc - ret_f[mb]) ** 2)
                if warm and args.s3_paper:                        # Table S6: V_fs value clipping off during its warm-up
                    vle = torch.where(g_, (v - ret_f[mb]) ** 2, vle)
                if args.stage == 3:                               # each critic on its own environments
                    vl = (vle * (~g_).float()).sum() / D.count((~g_).float().sum()).clamp(min=1.0)
                    vlg = (vle * g_.float()).sum() / D.count(g_.float().sum()).clamp(min=1.0)
                    vgl.append(vlg.detach())
                else:
                    vl, vlg = vle.mean(), 0.0
                loss = (pl_ + VCOEF * (vl + vlg) if args.stage == 3 else pl_ + VCOEF * vl) - ent * dist.entropy().sum(-1).mean()
                if ft_anchor_w > 0:                               # FT> KL(pi || release) on the reference envs (goal envs free)
                    with torch.no_grad():
                        ao_ = flat["ao"][mb]; mr_ = ft_ref.actor(ft_ref.an(ao_)); sr_ = ft_ref.log_std.exp()
                    sd_ = dist.stddev
                    akl = (torch.log(sr_ / sd_) + (sd_ ** 2 + (dist.mean - mr_) ** 2) / (2 * sr_ ** 2) - 0.5).sum(-1)
                    rm_ = (~gm_f[mb]).float() if args.stage == 3 else torch.ones_like(akl)
                    akl = (akl * rm_).sum() / D.count(rm_.sum()).clamp(min=1.0)
                    loss = loss + ft_anchor_w * akl
                    ft_akl.append(akl.detach())                   # <FT
                opt.zero_grad(set_to_none=True)
                if vopt is not None:
                    vopt.zero_grad(set_to_none=True)
                loss.backward()
                D.allreduce_grads(list(ac.parameters()) + (list(vfs.parameters()) if vfs is not None else []))
                nn.utils.clip_grad_norm_(ac.parameters(), GRADNORM)
                opt.step()
                if ft_std_cap:                                    # FT: no std growth above the release's
                    with torch.no_grad():
                        ac.log_std.copy_(torch.minimum(ac.log_std, ft_lstd))
                if vopt is not None:
                    nn.utils.clip_grad_norm_(vfs.parameters(), GRADNORM)
                    vopt.step()
                kls.append(kl); vls.append(vl.detach()); pls.append(pl_.detach())
        PROF.pop(); PROF.push("planner/update")
        n = it + 1
        if args.stage >= 2:                                       # planner: hindsight samples in, ten updates of 4,096 (Table S5)
            with PROF.sec("planner/buffer_flush"):
                _new = env.rec.flush(replay)
            pstat = dict(aff=0.0, occ=0.0, new=_new, updates=0, upd_share=None)
            PB = D.split(4096)                                          # multi-GPU: 4096 / W per rank, gradients averaged
            if D.all_true(replay.size >= D.split(1000)) and not args.freeze_planner:
                pl.train()
                pidx = replay.indices(10 * PB)                           # one draw per iteration (balanced or uniform)
                # POOL>
                if isinstance(replay, P.QTileReplay):                   # live replay + archive share, per-target weights
                    pbat = POOL.planner_batch(replay, pool_arch, pidx)
                # <POOL
                pstat["upd_share"] = replay.set_share(pidx)
                for b in range(10):
                    lp, la, lo = P.planner_loss(pl, *replay.take(pidx[b * PB:(b + 1) * PB]))
                    # POOL>
                    if isinstance(replay, P.QTileReplay):                # the mixed batch with per-target weights (planner_batch);
                        sb = slice(b * PB, (b + 1) * PB)                 # replaces the loss above (one extra small forward, no backward)
                        lp, la, lo = P.planner_loss_w(pl, *(x[sb] for x in pbat[:5]), pbat[5][sb])
                    # <POOL
                    popt.zero_grad(set_to_none=True); lp.backward(); D.allreduce_grads(pl.parameters()); popt.step()
                    pstat["aff"] += float(la) / 10; pstat["occ"] += float(lo) / 10; pstat["updates"] += 1
                pl.eval()
            elif args.freeze_planner and os.environ.get("ACP_SLAB_PLOSS", "0") == "1" and D.all_true(replay.size >= D.split(1000)):
                with torch.no_grad():                                    # slab19: frozen planner, its loss on one batch (logged only)
                    _, la, lo = P.planner_loss(pl, *replay.take(replay.indices(PB)))
                pstat["aff"], pstat["occ"] = float(la), float(lo)
        PROF.pop(); PROF.push("other/logging")
        D.reduce_iter(it_acc, [it_set_done, it_set_fin, it_p_done, it_p_fin, env.plan_stats if args.stage >= 2 else None], [kls, vls, pls, vgl])
        if os.environ.get("ACP_DIST_DEBUG") == "1": print(f"[dbg] r{D.rank} it {n} kl {sum(float(k) for k in kls) / max(len(kls), 1):.8g} vl {sum(float(k) for k in vls) / max(len(vls), 1):.8g} wac {sum(float(q.double().sum()) for q in ac.parameters()):.12g} wpl {sum(float(q.double().sum()) for q in pl.parameters()) if pl is not None else 0:.12g} an {float(ac.an.mean.double().sum()):.12g} cn {float(ac.cn.var.double().sum()):.12g} rep {int(replay.size) if replay is not None else -1}", flush=True)   # test_dist8 debug
        if not torch.isfinite(torch.stack(vls)).all():
            raise RuntimeError(f"non-finite loss at iteration {n}")
        # ---- per-iteration metrics row (names as in the paper's Table 3; legend in state/acp.md)
        if D.is_main() and (n % args.log_every == 0 or not gpu):
            try:
                o = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                                   capture_output=True, text=True, timeout=10).stdout.split(",")
                gpu = dict(gpu_util_pct=float(o[0]), gpu_mem_gb=round(float(o[1]) / 1024, 1))
            except Exception:
                gpu = dict(gpu_util_pct=-1.0, gpu_mem_gb=-1.0)
        fa = {k: float(x) for k, x in it_acc.items()}
        dn = max(fa["done"], 1.0)
        now = time.time()
        wts = env.weights()
        mrow = dict(it=n, time=time.strftime("%Y-%m-%dT%H:%M:%S"), stage=args.stage, envs=N, env_steps=B, env_steps_total_this_process=(n - it0) * B,
                    iter_s=round(now - t_it, 3), env_steps_per_s=round(B / max(now - t_it, 1e-6)), **gpu,
                    reward_per_step=round(fa["reward"] / STEPS, 6), reward_max_per_step=round(float(info["reward_max"]), 4))
        if getattr(env, "gsty", None) is not None:
            mrow.update(env.gsty.log())
        if getattr(env, "tarm", None) is not None:
            mrow.update(env.tarm.log())
        for k in wts:
            mrow["raw/" + k] = round(fa[k] / STEPS, 6)                       # mean of r_i over envs and steps
            mrow["weighted/" + k] = round(DT * wts[k] * fa[k] / STEPS, 6)    # its share of the per-step reward: dt * w_i * r_i
            mrow["weight/" + k] = round(wts[k], 6)
        if args.stage == 3:
            gd = max(fa["goal_done"], 1.0)
            lv = env.g_level[gm].float()
            mrow.update({"stage3/iteration": n - s3_start, "stage3/warmup": int(warm), "goal/episodes": int(fa["goal_done"]),
                         "goal/success": round(fa["goal_success"] / gd, 4), "goal/fall": round(fa["goal_fall"] / gd, 4),
                         **({"hindsight/clean_share": round(fa["hs_clean"] / max(fa["hs_adm"], 1.0), 4), "hindsight/clean_episodes": int(fa["hs_clean"])} if "hs_adm" in fa else {}),
                         "goal/waypoint_index_mean": round(fa["goal_wp"] / STEPS, 3), "goal/level_mean": round(float(D.masked_mean(env.g_level, gm)), 3),
                         "ppo/value_loss_goal": round(float(torch.stack(vgl).mean()), 5) if vgl else None})
            if float(env.rt_stats[3]) > 0:                                # failure-weighted route picks (ACP_ROUTE_ADAPT)
                rs = [float(x) for x in env.rt_stats]; env.rt_stats.zero_()
                mrow.update({"adapt/route_pick_share": round(rs[0] / rs[3], 3), "adapt/picked_route_fail_rate": round(rs[1] / rs[3], 3),
                             "adapt/pool_mean_fail_rate": round(rs[2] / rs[3], 3),
                             "adapt/routes_given_up": int((env.rt_giveups > 0).sum()), "adapt/give_ups_total": int(env.rt_giveups.sum())})
            if getattr(env.rec, "fam_of", None) is None and hasattr(env.data, "goal_family"):
                env.rec.fam_of = env.data.goal_family                     # clip -> goal family (-1 = not a goal tile)
            fe, fs = getattr(env.rec, "fam_ep", None), getattr(env.rec, "fam_succ", None)
            for fi, fname in enumerate(env.data.goal_families):
                sel = gm & (env.g_fam == fi)
                mrow["goal/level/" + fname] = round(float(D.masked_mean(env.g_level, sel)), 3)
                if it_fam is not None:
                    e_ = max(float(it_fam[fi, 0]), 1.0); t_ = max(float(it_fam[fi, 4]), 1.0)
                    mrow["goal/episodes/" + fname] = int(it_fam[fi, 0]); mrow["goal/success_rate/" + fname] = round(float(it_fam[fi, 1]) / e_, 3)
                    mrow["goal/fall_rate/" + fname] = round(float(it_fam[fi, 2]) / e_, 3); mrow["goal/progress/" + fname] = round(float(it_fam[fi, 3]) / e_, 3)
                    mrow["planner/target_on_low_ground/" + fname] = round(float(it_fam[fi, 5]) / t_, 4); mrow["planner/target_in_air/" + fname] = round(float(it_fam[fi, 6]) / t_, 4)
                # successes handed to the planner's buffer (cumulative since start). Multi-GPU: every rank joins the sums (a rank whose
                # recorder has no per-family counters yet adds 0; 2026-11-30: the guarded sum deadlocked 2 ranks at iteration 2)
                has_ = fe is not None and fi < len(fe)
                if D.any_true(has_):
                    z_ = torch.zeros((), device=dev)
                    mrow["planner/recorded_successes/" + fname] = int(D.total(fs[fi] if has_ else z_)); mrow["planner/recorded_episodes/" + fname] = int(D.total(fe[fi] if has_ else z_))
            if it_sl is not None:                                         # slab19 (ACP_SLAB): quality metrics "slab/*"
                from acp import slab19 as SL_
                _sl = D._ar(it_sl.clone()) if D.ON else it_sl
                mrow.update(SL_.metrics(_sl, env.data.goal_families))
                if SL_.D_ON and getattr(getattr(env, "slq", None), "grp_acc", None) is not None:   # slab19D: pad / start-stop episodes
                    _g = D._ar(env.slq.grp_acc.clone()) if D.ON else env.slq.grp_acc
                    env.slq.grp_acc = None
                    mrow.update(SL_.metrics(_g, ["pad", "startstop"], prefix="slabpad/"))
                if SL_.CURR:                                              # r2: gate curriculum stage (advances on the miss share)
                    if getattr(env, "slab_curr", None) is None:
                        env.slab_curr = SL_.SlabCurr(args.run)
                    mrow.update(env.slab_curr.update(_sl, n))
            if it_fh is not None:                                         # Q_stairs (ACP_FH_LOG): log only
                from acp import fh_log as FH
                mrow.update(FH.fh_metrics(D._ar(it_fh.clone()) if D.ON else it_fh, env.data.goal_families))
            if D.ON and it_zf is not None:                                # multi-GPU: zone / approach counts are summed over the ranks
                it_zf, it_zh = D._ar(it_zf.clone()), D._ar(it_zh.clone())
                if it_fam is not None:
                    it_fam = D._ar(it_fam.clone())
                if getattr(env, "app_w", None) is not None:
                    env.zones.app_counts.copy_(D._ar(env.zones.app_counts.clone()))
                    if env.zones.app_fam is None:                         # every rank joins the sum (a rank without goal envs adds 0)
                        env.zones.app_fam = torch.zeros(len(env.data.goal_families), len(ZONES.APP_FAM_COLS), device=dev)
                    env.zones.app_fam = D._ar(env.zones.app_fam.clone())
            if getattr(env, "app_w", None) is not None:                   # approach terms: constraint rates, multipliers, reward shares
                c_ = [float(x) for x in env.zones.app_counts]; env.zones.app_counts.zero_()
                rates = dict(stance_gap=c_[1] / c_[0], face_before_lift=c_[2] / c_[0], swing_brush=c_[6] / c_[0]) if c_[0] > 0 else {}
                if os.environ.get("ACP_FIX_STAIR_MASK", "0") == "1" and len(c_) > 14 and rates:   # fix31 B: stance gap over non-stair crossings
                    mrow["approach/crossings_nonstair"] = int(c_[13])
                    if c_[13] > 0:
                        rates["stance_gap"] = c_[14] / c_[13]
                    else:
                        rates.pop("stance_gap", None)
                if len(c_) > 7 and c_[7] > 0:                             # stairs-down terms (ACP_DESCENT): rates per descent landing
                    mrow.update({"descent/landings": int(c_[7]), "descent/heel_gap_mean": round(c_[11] / c_[7], 4),
                                 "descent/support_mean": round(c_[12] / c_[7], 4)})
                    d_rates = dict(desc_far=c_[8] / c_[7], desc_short=c_[9] / c_[7], desc_nose=c_[10] / c_[7])
                    mrow.update({"descent/rate_" + k: round(v, 4) for k, v in d_rates.items()})
                    if c_[7] >= 20:                                       # too few landings: logged, multipliers not moved
                        rates.update(d_rates)
                # min-crossings guard (2026-11-30): right after a restart all goal envs are in step and an iteration may hold 1-4
                # crossings; such rates are logged but do not move the EMA / multipliers (ACP_APPROACH_MIN_CROSS, default 50)
                lam = env.app_w.update(rates if c_[0] >= int(os.environ.get("ACP_APPROACH_MIN_CROSS", "50")) else {})
                if c_[3] > 0:                                             # stall / in-place stepping share of eligible goal steps (must stay ~0)
                    mrow["approach/stall_rate"] = round(c_[4] / c_[3], 5); mrow["approach/inplace_rate"] = round(c_[5] / c_[3], 5)
                mrow.update({"approach/crossings": int(c_[0]), **{"approach/rate_" + k: round(v, 4) for k, v in rates.items()},
                             **{"approach/lambda_" + k: round(v, 4) for k, v in lam.items()},
                             **{"approach/rate_ema_" + k: round(v, 4) for k, v in env.app_w.ema.items()},
                             **{"approach/settled_" + k: int(v) for k, v in env.app_w.settled().items()}})
                tot_ = sum(abs(DT * G[k] * fa.get("goal/" + k, 0.0) / STEPS) for k in G) or 1.0
                for k in G:
                    if k.startswith("app_"):
                        mrow["approach/share_" + k[4:]] = round(DT * G[k] * fa.get("goal/" + k, 0.0) / STEPS / tot_, 5)
                mrow.update(approach_family_logs(env))
                if D.is_main():
                    json.dump(dict(it=n, lam=lam, rates=rates, ema=env.app_w.ema), open(os.path.join(args.run, "approach_state.json"), "w"))
            if getattr(env, "app_w", None) is not None:                   # reward per crossing by grade (clean / bumped / stalled)
                rg_ = D._ar(env.zones.rg.clone()) if D.ON else env.zones.rg.clone(); env.zones.rg.zero_()
                nt_ = max(float(rg_[:, 1].sum()), 1.0)
                for i_, nm_ in enumerate(("clean", "bumped", "stalled")):
                    if float(rg_[i_, 1]) > 0:
                        mrow["reward_by_grade/" + nm_] = round(float(rg_[i_, 0] / rg_[i_, 1]), 4)
                    mrow["reward_by_grade/share_" + nm_] = round(float(rg_[i_, 1]) / nt_, 4); mrow["reward_by_grade/n_" + nm_] = int(rg_[i_, 1])
            if zsched is not None and it_zf is not None:                  # buffer zones: stage, guards, geometry per family
                mrow.update(zsched.update(n, it_fam, it_zf, it_zh, fa["goal_done"], fa["goal_success"], env.g_level, env.g_fam, gm))
                if D.ON:                                                  # every rank takes rank 0's stage (its stairs-level reading is local)
                    stg = D._ar(torch.tensor(float(env.zones.stage if D.is_main() else 0), device=dev))
                    if int(stg) != env.zones.stage:
                        env.zones.set_stage(int(stg)); zsched.st["stage"] = int(stg)
                mrow.update(ZONES.family_logs(env.data.goal_families, it_zf, it_zh))
            for k in G:
                mrow["raw/goal/" + k] = round(fa.get("goal/" + k, 0.0) / STEPS, 6)
                mrow["weighted/goal/" + k] = round(DT * G[k] * fa.get("goal/" + k, 0.0) / STEPS, 6)
                mrow["weight/goal/" + k] = G[k]
        if args.stage >= 2:
            ps = [float(x) for x in env.plan_stats]
            mrow.update({"stage2/eta_obs": round(env.eta_obs, 4), "stage2/eta_rew": round(env.eta_rew, 4), "stage2/eta_hold": eta_hold, "stage2/iteration": n - s2_start,
                         "planner/loss_affordance": round(pstat["aff"], 5), "planner/loss_occupancy": round(pstat["occ"], 5),
                         "planner/updates": pstat["updates"], "planner/new_samples": D.total(pstat["new"]), "planner/replay_size": D.total(replay.size),
                         "planner/recorded_episodes": D.total(env.rec.episodes), "planner/recorded_successes": D.total(env.rec.successes),
                         "planner/fed_to_tracker_share": round(ps[2] / max(ps[3], 1.0), 4),
                         "planner/target_vs_reference_m": round(ps[0] / max(ps[1], 1.0), 4)})
            if getattr(env, "pad", None) is not None and env.rec is not None:   # PAD: pad-driven recorded episodes / successes (all ranks)
                mrow["planner/recorded_pad_episodes"] = D.total(getattr(env.rec, "pad_ep", 0))
                mrow["planner/recorded_pad_successes"] = D.total(getattr(env.rec, "pad_succ", 0))
        mrow.update({"err/base_pos_m": round(fa["e_pos"] / STEPS, 5), "err/base_rot_rad": round(fa["e_rot"] / STEPS, 5),
                     "err/joint_pos_rad_mean_abs": round(fa["e_joint"] / STEPS, 5), "err/contact_pos_base_m": round(fa["e_contact_pos"] / STEPS, 5),
                     "err/contact_placement_at_onset_m": round(fa["place_sum"] / max(fa["place_n"], 1.0), 5), "contact_onsets": int(fa["place_n"]),
                     "contact/label_agreement": round(fa["contact_match"] / STEPS, 5), "contact/feet_ref_frac": round(fa["c_ref_frac"] / STEPS, 4),
                     "contact/feet_measured_frac": round(fa["c_meas_frac"] / STEPS, 4), "speed/base_xy_mps": round(fa["speed"] / STEPS, 4),
                     "speed/ref_xy_mps": round(fa["ref_speed"] / STEPS, 4),
                     "episodes": int(fa["done"]), "end/finished_phase099": round(fa["finished"] / dn, 4),
                     "end/timeout_before_phase099": round((fa["timeout"] - fa["finished"]) / dn, 4),
                     "end/term_base_pos_gt_0.5m": round(fa["term_pos"] / dn, 4), "end/term_base_rot_gt_1rad": round(fa["term_rot"] / dn, 4),
                     "end/term_diverged": round(fa["bad"] / dn, 4),
                     "csi/phase_mean": round(float(env.phase.mean()), 4), "csi/phase_p10": round(float(env.phase.quantile(0.1)), 3),
                     "csi/phase_p50": round(float(env.phase.quantile(0.5)), 3), "csi/phase_p90": round(float(env.phase.quantile(0.9)), 3),
                     "ppo/lr": lr, "ft/ramp": round(NT.FT_R, 4), "ft/anchor_kl": round(float(torch.stack(ft_akl).mean()), 5) if ft_akl else 0.0, "ppo/kl": round(float(torch.stack(kls).mean()), 5), "ppo/value_loss": round(float(torch.stack(vls).mean()), 5),
                     "ppo/policy_loss": round(float(torch.stack(pls).mean()), 5), "ppo/action_std": round(float(ac.log_std.exp().mean()), 4), **({"ppo/action_std_arm": round(float(ac.log_std.exp()[ft_grp].mean()), 4), "ppo/action_std_leg": round(float(ac.log_std.exp()[~ft_grp].mean()), 4)} if (ft_lstd is not None and ft_grp is not None) else {}),
                     "ppo/value_mean": round(float(buf["v"].mean()), 4), "ppo/return_mean": round(float(ret.mean()), 4)})
        for i in range(nset):
            mrow["finish/" + data.set_names[i]] = round(float(it_set_fin[i] / it_set_done[i].clamp(min=1)), 3)
            if getattr(env, "probe", None) is not None:
                mrow["probe/finish/" + data.set_names[i]] = round(float(it_p_fin[i] / it_p_done[i].clamp(min=1)), 3); mrow["probe/episodes/" + data.set_names[i]] = int(it_p_done[i])
            mrow["episodes/" + data.set_names[i]] = int(it_set_done[i])
        if args.stage >= 2:                                           # per-set share of the replay content and of this iteration's
            rs = replay.set_share()                                   # planner update samples (balanced sampling check, 2026-11-13)
            for nm, sh in (("planner/replay_share/", rs), ("planner/update_share/", pstat["upd_share"])):
                if sh is not None:
                    for i in range(min(len(replay_names), len(sh))):
                        mrow[nm + replay_names[i]] = round(float(sh[i]), 4)
            if getattr(replay, "episodic", False):
                mrow.update({"planner/replay_" + k: v for k, v in replay.stats.items()})
            # POOL>
            plg_ = getattr(env.rec, "plog", None)
            if plg_ is not None and isinstance(replay, P.QTileReplay):   # this rank's pushed walks since start: mean Q, contacts, instability
                nw_ = max(float(plg_[0]), 1.0)
                mrow.update({"pool/walks": int(plg_[0]), "pool/q_mean": round(float(plg_[1]) / nw_, 4), "pool/contacts_mean": round(float(plg_[2]) / nw_, 4),
                             "pool/instability_mean": round(float(plg_[3]) / nw_, 4), "pool/routes_in_replay": len(replay.tile_eps)})
                if pool_arch is not None:
                    mrow.update({"pool/" + k: v for k, v in pool_arch.stats.items()})
                p2l_ = getattr(env.rec, "p2log", None)
                if p2l_:                                                  # ACP_POOL_QV2: per-walk score parts, means over pushed walks
                    n2_ = max(float(p2l_.get("n", 0)), 1.0)
                    mrow.update({"pool/" + k + "_mean": round(v / n2_, 4) for k, v in p2l_.items() if k != "n"})
                    t_ = lambda k: float(p2l_.get("n_" + k, 0.0))           # since process start (as pool/*): toe with toe, stair landings
                    if t_("pe_toe_n") > 0:
                        a_, b_ = t_("pe_plan_toe") / t_("pe_toe_n"), t_("pe_exec_toe") / t_("pe_toe_n")
                        mrow.update({"approach/plan_toe_gap": round(a_, 4), "approach/exec_toe_gap": round(b_, 4), "approach/exec_minus_plan_toe_gap": round(b_ - a_, 4)})
                    for d_, nm_ in (("sd", "down"), ("su", "up")):
                        nd_ = t_(d_ + "_n")
                        if nd_ > 0:
                            mrow.update({f"stairs/{nm_}_landings": int(nd_), f"stairs/{nm_}_heel_exec_mean": round(t_(d_ + "_heel_exec") / nd_, 4),
                                         f"stairs/{nm_}_heel_plan_mean": round(t_(d_ + "_heel_plan") / nd_, 4), f"stairs/{nm_}_toe_exec_mean": round(t_(d_ + "_toe_exec") / nd_, 4),
                                         f"stairs/{nm_}_toe_plan_mean": round(t_(d_ + "_toe_plan") / nd_, 4), f"stairs/{nm_}_yaw_mean_deg": round(t_(d_ + "_yaw") / nd_, 2),
                                         f"stairs/{nm_}_run_mean": round(t_(d_ + "_run") / nd_, 4), f"stairs/{nm_}_unsafe_exec_share": round(t_(d_ + "_unsafe_exec") / nd_, 4),
                                         f"stairs/{nm_}_unsafe_plan_share": round(t_(d_ + "_unsafe_plan") / nd_, 4), f"stairs/{nm_}_narrow_share": round(t_(d_ + "_narrow_n") / nd_, 4)})
                            if t_(d_ + "_narrow_n") > 0:
                                mrow[f"stairs/{nm_}_narrow_unsafe_exec_share"] = round(t_(d_ + "_narrow_unsafe_exec") / t_(d_ + "_narrow_n"), 4)
                p3l_ = getattr(env.rec, "p3log", None)
                if p3l_ is not None:                                      # pqv3 metrics (acp/pq3.py Log; since process start, this rank)
                    mrow.update(p3l_.rows())
                f31m_ = getattr(env.zones, "ring_pad_stats", None)         # fix31m: padded (reward / grades) vs true-size (metric) events
                if f31m_ is not None:
                    f31v_ = (D._ar(f31m_.clone()) if D.ON else f31m_.clone()).tolist(); f31m_.zero_()
                    mrow.update({"ring_pad/strikes": int(f31v_[0]), "ring_pad/grazes": int(f31v_[1]), "ring_pad/trips": int(f31v_[2]),
                                 "true/strikes": int(f31v_[3]), "true/grazes": int(f31v_[4]), "true/trips": int(f31v_[5])})
                f31c_ = getattr(env.zones, "m_counts", None)
                if f31c_ is not None:
                    f31v_ = (D._ar(f31c_.clone()) if D.ON else f31c_.clone()).tolist(); f31c_.zero_()
                    if f31v_[2] > 0:                                     # the logged rate = TRUE foot; lambda used the padded one
                        mrow["approach/rate_face_before_lift"] = round(f31v_[0] / f31v_[2], 4)
                        mrow["ring_pad/rate_face_before_lift"] = round(f31v_[1] / f31v_[2], 4)
                f31so_ = getattr(env.zones, "so_stats", None)              # fix31b: clean step-overs seen / paid
                if f31so_ is not None:
                    f31v_ = (D._ar(f31so_.clone()) if D.ON else f31so_.clone()).tolist(); f31so_.zero_()
                    mrow.update({"stepover/clean_landings": int(f31v_[0]), "stepover/paid": int(f31v_[1])})
                f31lb_ = getattr(env.zones, "lb_stats", None)              # fix31b: crossings and hit share by lift-off bin
                if f31lb_ is not None:
                    f31v_ = (D._ar(f31lb_.clone()) if D.ON else f31lb_.clone()); f31lb_.zero_()
                    for f31i_, f31l_ in enumerate(P.POOL.PQ3.LB_LABELS):
                        if float(f31v_[0, f31i_]) > 0:
                            mrow["liftbin/n_" + f31l_] = int(f31v_[0, f31i_]); mrow["liftbin/hit_" + f31l_] = round(float(f31v_[1, f31i_] / f31v_[0, f31i_]), 4)
                f31ol_ = getattr(env.zones, "ol_stats", None)              # fix31ol: overlift (true sole) per goal family
                if f31ol_ is not None:
                    f31v_ = (D._ar(f31ol_.clone()) if D.ON else f31ol_.clone()); f31ol_.zero_()
                    mrow.update(__import__('acp.overlift', fromlist=['summary']).summary(f31v_, env.data.goal_families))   # metrics_v2
                _g2 = getattr(env, "gait", None)                            # metrics_v2: level-stride distribution (metric only)
                if _g2 is not None and getattr(_g2, "st_hist", None) is not None:
                    mrow.update(__import__('acp.gait', fromlist=['summary']).summary(D._ar(_g2.st_hist.clone()) if D.ON else _g2.st_hist.clone()))
                    _g2.st_hist.zero_()
                zl_ = getattr(env.zones, "sl_stats", None)                  # fix31: stair_land per log window (ACP_PQ3_STAIR_LAND only)
                if zl_ is not None:                                       # settled landings paid-eligible, still, paid, value sum
                    s_ = [float(x) for x in (D._ar(zl_.clone()) if D.ON else zl_)]; zl_.zero_()
                    if s_[0] > 0:
                        mrow.update({"stairland/settled": int(s_[0]), "stairland/paid_share": round(s_[2] / s_[0], 4),
                                     "stairland/value_mean": round(s_[3] / s_[0], 4)})
                if getattr(env, "alt", None) is not None:              # partc:rows Part C metrics (acp/pq3_alt.py, per log window)
                    mrow.update(env.alt.rows())
                if getattr(pool_arch, "rot_log", None):                   # the last rotation's counts (not cumulative)
                    mrow.update({"pool/rot_" + k: v for k, v in pool_arch.rot_log.items()})
                if POOL.META_ON and replay.eq:                            # age of the kept walks (iterations)
                    bn_ = torch.tensor([float(m_["born"]) for m_ in replay.eq.values()])
                    mrow["pool/replay_age_median"] = round(float((it - bn_[bn_ >= 0]).median()), 1) if bool((bn_ >= 0).any()) else -1
                if env.pool_batch is not None:
                    mrow.update({"pool/batch_" + k: v for k, v in env.pool_batch.stats.items()})
            # <POOL
        PROF.pop(); mrow.update(PROF.end(_pt0))
        metf.write(json.dumps(D.fix_row(mrow)) + "\n"); metf.flush()
        if tbw is not None and n % args.log_every == 0:
            try:
                tr_ = {k: v for k, v in mrow.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
                if ZONES.ON:                                           # cluttered families under clutter/ (not in the headline curves)
                    tr_ = {("clutter/" + k if any(k.endswith("/" + f_) and any(c_ in f_ for c_ in ZONES.CLUTTER) for f_ in env.data.goal_families) else k): v
                           for k, v in tr_.items()}
                tr_["perf/iterations_per_hour"] = 3600.0 / max(float(mrow.get("iter_s") or 0.0), 1e-3)
                tr_.update(tbroll.add({k: v for k, v in tr_.items() if k.startswith(("approach/", "zone/", "goal/success", "finish/", "probe/finish/", "reward_by_grade/", "reward_per_step"))}))
                tbw.scalars(n, tr_)
            except Exception as e_:                                    # logging never stops training
                print("[tb] write failed:", e_, flush=True)
        t_it = now
        if n % args.log_every == 0 or n == args.iters:
            dt = time.time() - t_log
            D.reduce_log(acc, ep, set_done, set_fin)
            row = {k: round(float(x) / nacc, 5) for k, x in acc.items()}
            row.update(it=n, fps=round(steps_log / dt), lr=lr, kl=round(float(torch.stack(kls).mean()), 5),
                       value_loss=round(float(torch.stack(vls).mean()), 5), std=round(float(ac.log_std.exp().mean()), 4),
                       csi_phase=round(float(env.phase.mean()), 4), csi_p10=round(float(env.phase.quantile(0.1)), 3),
                       csi_p90=round(float(env.phase.quantile(0.9)), 3),
                       term_frac=round(ep["term"] / max(ep["done"], 1), 4), finish_frac=round(ep["fin"] / max(ep["done"], 1), 4),
                       episodes=int(ep["done"]), diverged=int(ep["bad"]),
                       finish_by_set={data.set_names[i]: round(float(set_fin[i] / set_done[i].clamp(min=1)), 3) for i in range(nset)},
                       time=time.strftime("%Y-%m-%dT%H:%M:%S"))
            logf.write(json.dumps(D.fix_row(row)) + "\n"); logf.flush()
            print(f"it {n} fps {row['fps']} rew {row['reward']:.4f} e_pos {row['e_pos']:.3f} e_joint {row['e_joint']:.3f} "
                  f"contact_match {row['contact_match']:.3f} term {row['term_frac']:.3f} finish {row['finish_frac']:.3f} "
                  f"csi {row['csi_phase']:.3f} kl {row['kl']:.4f} lr {lr:.1e} std {row['std']:.3f}", flush=True)
            cks = sorted(glob.glob(os.path.join(args.run, "ckpt_*.pt")))
            heartbeat(args.heartbeat, state="training", stage=args.stage, run=os.path.abspath(args.run), iteration=n, iterations=args.iters,
                      newest_checkpoint=os.path.abspath(cks[-1]) if cks else None, fps=row["fps"], reward=row["reward"],
                      csi_phase=row["csi_phase"], finish_frac=row["finish_frac"], term_frac=row["term_frac"], e_pos=row["e_pos"],
                      **_alarm.fields({"sim_fault": ep["bad"]}, total=ep["done"]))
            acc, nacc = {}, 0
            ep = dict(done=0.0, term=0.0, fin=0.0, bad=0.0)
            set_done.zero_(); set_fin.zero_()
            t_log, steps_log = time.time(), 0
        save_num = n % args.ckpt_every == 0 or n == args.iters
        save_latest = D.from_main(save_num or (args.latest_minutes > 0 and time.time() - t_saved >= 60.0 * args.latest_minutes))
        if save_latest:
            ck = dict(model=ac.state_dict(), opt=opt.state_dict(), lr=lr, it=n, phase=env.phase.clone(), actor_dim=env.actor_dim,
                      critic_dim=env.critic_dim, act_dim=A, data=args.data, joint_names=env.x2.joint_names, stage=args.stage,
                      planner=pl.state_dict() if pl is not None else None, popt=popt.state_dict() if popt is not None else None,
                      planner_arch=args.planner_arch if pl is not None else None, s2_start=s2_start, x2_exclude_pairs=os.environ.get("X2_EXCLUDE_PAIRS", ""), eta_hold=eta_hold, gate_base=gate_base, gate_signal=args.gate_signal,
                      vfs=vfs.state_dict() if vfs is not None else None, vfs_norm=vfs_n.state_dict() if vfs_n is not None else None,
                      vopt=vopt.state_dict() if vopt is not None else None, s3_start=s3_start,
                      g_level=env.g_level.clone() if args.stage == 3 else None, g_fam=env.g_fam.clone() if args.stage == 3 else None, g_ema=env.g_ema.clone() if args.stage == 3 else None, goal_families=list(env.data.goal_families) if args.stage == 3 else None,
                      goal_share=args.goal_share if args.stage == 3 else None)
            ck = D.full_ckpt(ck); D.in_sync(ac, pl, vfs, vfs_n)            # multi-GPU: per-env tensors of all ranks; weight check
            if save_num and D.is_main():
                path = os.path.join(args.run, f"ckpt_{n:06d}.pt")
                torch.save(ck, path + ".tmp"); os.replace(path + ".tmp", path)
            if D.is_main(): torch.save(ck, latest + ".tmp"); os.replace(latest + ".tmp", latest)
            t_saved = time.time()
            if not save_num:
                print(f"[save] latest.pt at iteration {n} (time-based, every {args.latest_minutes} min)", flush=True)
    heartbeat(args.heartbeat, state="finished", stage=args.stage, run=os.path.abspath(args.run), iteration=args.iters, iterations=args.iters,
              newest_checkpoint=os.path.abspath(os.path.join(args.run, f"ckpt_{args.iters:06d}.pt")))


if __name__ == "__main__":
    main()
