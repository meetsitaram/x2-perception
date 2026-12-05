# SSR and Hiking in the Wild: what they do about overlift, baby steps and arms (2026-12-03)

Question (user): do SSR (arXiv 2605.30770) and Hiking in the Wild (arXiv 2601.07718) do anything about ACP's three gait problems?
(1) overlift: swing sole more than 10 cm above 4x4 beams and stair steps; (2) baby steps on flat ground: 0.14 m at 5.6 steps/s;
(3) arms held back or out, no natural swing. Read-only study, no node access.

Sources and tags:
- **[paper]** = the paper. Hiking: `models/hiking/x2_port/paper_v2.txt` (arXiv HTML copy): Sec. 3.5, App. A.3 Table 5, A.9.
  SSR: arXiv HTML v2, read through Sec. 4.2 / Table 1 verbatim. Tables 6, 7, 11 come from a fetched summary, cross-checked against
  our port audit `docs/findings/ssr_paper_vs_code.md` section 4, which matched them line by line to Table 6 and Table 7 on 2026-11-13.
- **[official code]** = InstinctLab, https://github.com/project-instinct/InstinctLab: `tasks/parkour/config/parkour_env_cfg.py`
  (G1Rewards, ObservationsCfg) and `tasks/parkour/mdp/rewards.py`. SSR has no public code; the paper links only
  https://ssr-humanoid.github.io/.
- **[ours]** = our ports. Hiking: `models/hiking/x2_port/files_instinctlab/tasks/parkour/config/x2/` and `models/hiking/RECIPE.md`.
  SSR: `models/ssr/code/ssr/env.py` and `agentic/state/ssr.md`.
- Measured gaits: `docs/findings/gait_vs_reference.md` (2026-11-13; flat, MuJoCo, 0.3 / 0.5 / 0.7 m/s commands).

## Problem 1: overlift (swing height / clearance)

| Method | Mechanism | Formula, weight | Source |
|---|---|---|---|
| Hiking [paper] | none that caps swing height. "Feet Height Error" is a **stance** term (foot must sit flat on the ground under it), not a swing term | -0.1 x sum_f sum_p clip(h_f - h_terr,p - 0.035, 0, 0.3) x 1(c_f) | Table 5 (App. A.3); [official code] `feet_at_plane`, gated on contact force > 1 N, height_offset 0.035 (0.058 shoe variant) |
| Hiking [paper] | edge penalty: foot volume points inside terrain near edges, scaled by point speed. Punishes scraping edges; indirectly favours clearing them, never punishes lifting high | -4.0 x sum_i ‖d_i‖ (‖v_i‖ + eps) | Sec. 3.3.2, Table 5 |
| Hiking [paper] | AMP style reference (MPC walking + retargeted mocap); swing height comes only from the reference | style 0.25 x max[0, 1 - 0.25 (D(S_t) - 1)^2] | Sec. 3.5, A.9.2 Eq. 8, Table 5 |
| Hiking [ours] | `foot_clearance` (TACT-ful-style, one-sided: low swing foot only, high is free) | -0.5 x sum_f 1(swing) x clamp(0.06 - (sole - ground under foot), 0, 0.06) x ‖v_xy,f‖ | `x2/extended.py:160-215`; user rule "INCLUDE THEM" |
| SSR [paper] | none that caps swing height. Foothold reward pays full support under the landing (actual or predicted) foot | r^f = exp(-(sum_i rho~_i)^2 / sigma_f), sigma_f 0.0625; rho(p) = 1 - (1/n) sum 1{h^f(p) - h_k(p) < eps_h}; rho~ = c rho(p) + (1 - c) E_{p~q} rho(p) (imagined foothold during swing); term 1.0, group weight w_f 0.25, own critic | Sec. 3.2, Eq. 2-3, Table 6(b), Table 7 |
| SSR [paper] | impact velocity penalty (hard landings; high swings that slam down cost) | -1.3 x sum v_z^2 c | Table 6(a) |
| SSR [paper] | 5 per-terrain style discriminators (stairs, slope, discrete, gap, platform), each with its own terrain mocap: stair-specific swing height comes from the stairs clips | per discriminator max[0, 1 - 0.25 (D_i - 1)^2], w_s 0.2 | Sec. 3.4, Table 6(c), Table 11 |
| SSR [ours] | `swing_h` reward, positive only, saturating at 10 cm, x foot speed (v20: optionally x progress share `--swing_prog`). Pays up to 10 cm, nothing more above it: it does not penalise overlift | 0.5 x sum_f 1(swing) x clamp(h / 0.10, 0, 1) x min(‖v_xy,f‖, 1) | `ssr/env.py:1009-1015, 1058`; ssr.md 2026-11-12 "Change 1"; raised clearance 2.2 -> 3.9 cm at 0.5 m/s in 250 its |

Result: neither paper penalises lifting too high. Both rely on the style prior (reference swing about 7 cm Hiking, 10-14 cm SSR
on flat) plus energy / impact costs. The only clearance terms in our ports are lower bounds.

## Problem 2: baby steps (stride, cadence, air time)

| Method | Mechanism | Formula, weight | Source |
|---|---|---|---|
| Hiking [paper] | single-stance duration reward: pays the shorter of the stance foot's contact time and the swing foot's air time, every step, only in single support and only under a moving command. No threshold, never negative; short shuffles earn little, long single-stance phases earn more | 0.5 x min_f(t_phase,f) x 1(sum c_f = 1) x 1(‖v*‖ > 0.15) | Table 5; [official code] `mdp/rewards.py feet_air_time` (vel_threshold 0.15) |
| Hiking [paper] | AMP over a 10-frame (0.2 s) window; mode-separated datasets (walk vs run) because joint training gave "fast walking with long strides" | as above, 0.25 | Sec. 3.5, A.9.1 |
| Hiking [paper] | `feet_close_xy` (feet not closer than 0.12 m laterally), `feet_slide` -0.4, `stand_still` | 0.4 x (exp(-max(0, 0.12 - |y_L - y_R|)/0.05) - 1) | Table 5 |
| Hiking [paper] | no gait clock or phase in obs or reward | - | [official code] ObservationsCfg |
| Hiking [ours] option t | touchdown air-time reward. Pays per touchdown, so it set the cadence at about 2.9 steps/s at every speed; then capped at the reference cadence (`cap = 1/f_ref(|v_cmd|) - 0.05`, f_ref 1.4 / 1.9 / 2.0 steps/s at 0.3 / 0.5 / 0.7 m/s); removed in v9 (paper has none) | 140 x dt x sum_f clamp(air - 0.05, 0, cap) x 1(first contact), moving cmd | `x2/staged.py:183-220`, RECIPE.md; FINDINGS H8, H9 |
| SSR [paper] | air time **penalty above** 0.4 s (keeps steps from getting too long; nothing against short steps) | -2.0 x sum_i max(t_air,i - 0.4, 0) c_i^first | Table 6(a), Table 7 |
| SSR [paper] | single support bonus: one foot alone in the last 0.2 s, or standing command | 0.2 x 1[‖u‖ <= 0.15 or single support in [t - 0.2 s, t]] | Table 6(a) |
| SSR [paper] | feet lateral distance >= 0.22 m; contact slippage -0.2; 5-frame discriminators | 0.08 x exp(min(d_y - 0.22, 0)/0.03) | Table 6(a), Table 7, Sec. 3.4 |
| SSR [paper] | no cadence, period or phase term; no step length or cadence reported (only power and peak foot force as human-likeness proxies) | - | Table 1, Sec. 4.2 |
| SSR [ours] | `feet_air`, positive only (Isaac Lab's (air - threshold) form charges short steps, which pushed toward standing) | 20 x sum_f clamp(air - 0.10, 0, 0.30) x 1(first contact) x moving | `ssr/env.py:206, 1059`; ssr.md 2026-11-12 |

Measured on flat (gait_vs_reference.md): references step at 1.3-2.0 steps/s with 0.20-0.42 m steps. Our Hiking port stepped at
2.8-2.9 steps/s, 0.06-0.22 m (cause: option t, ours); our SSR port at 3.5-5.5 steps/s, 0.05-0.13 m (later runs 4.4-5.8 steps/s,
ssr.md). The papers' style priors did **not** prevent baby steps in either port: a 0.1-0.2 s discriminator window cannot see
cadence (same joint speeds for short-fast and long-slow steps). ACP pair 10,000 (no style prior) then walked 1.1 steps/s, 0.31 m.

## Problem 3: arms

| Method | Mechanism | Formula, weight | Source |
|---|---|---|---|
| Hiking [paper] | `freeze_upper_body`: L1 pull of shoulders, elbows, wrists, waist to the default pose | -0.004 x ‖q_upper - q_upper,default‖_1 | Table 5; [official code] joint_names shoulder/elbow/wrist/waist |
| Hiking [paper] | AMP discriminator sees all joints (proj. gravity, joint pos/vel, base lin/ang vel, 10 frames). But the G1 reference arms are static at the default pose, so it effectively demands still arms, not swing | 0.25 | A.9.2; [official code] `amp_policy`; [ours] note `x2/fixed.py` item a |
| Hiking [ours] | v4: discriminator legs only (12 joints); v5 on: weighted input, legs/waist 1.0, shoulders/elbows 0.3, wrists/head 0. Result: arms swing 3x the reference (15-36 deg vs 5-11) | - | `x2/style_weights.py`; gait_vs_reference.md |
| SSR [paper] | discriminators see joint pos/vel of all 21 joints (incl. 4 per arm) and limb positions (our port: wrists and feet); 5 frames. Paper claims "natural whole-body motion, including arm swing"; no arm-specific term | style w_s 0.2 | Sec. 3.4, Sec. 4.2 |
| SSR [paper] | DoF deviation on all joints incl. arms (pulls arms to default) | -1.8 x (1/N) ‖theta - theta_def‖_1 | Table 6(a) |
| SSR [ours] | `--disc_mask_arms`: arm q, qd and wrist positions zeroed at the discriminator (reference arms crossed the X2 shoulder-roll limit in 62-66% of frames, wrists inside the hips in 46%) | - | `scripts/patch_mask.py`; ssr.md 2026-11-12. Result: arms barely move (3-7 deg; 22 deg at 0.7 m/s in one run) |

## What could transfer to ACP

ACP's tracker follows planner contacts with a reward stack and a padded-ring face penalty. Neither paper has a term that caps swing
height or sets cadence; both lean on a style discriminator, and in both our ports the discriminator did not stop baby steps. So
take mechanisms, not recipes:

1. **Baby steps: Hiking's single-stance reward (paper form) and SSR's single-support bonus.** min(stance time, swing time) in
   single support, weight-scaled to ACP's stack and gated on a moving goal. It never pays a short step more than a long one and
   has no per-touchdown pay (our option t showed per-touchdown pay sets the cadence). Better still for a contact tracker: pay the
   planner's step period / step length directly, since ACP already has the target contacts. Also check whether the planner itself
   now proposes 0.14 m steps (pair 10,000 walked 0.31 m at 1.1 steps/s).
2. **Overlift: a two-sided clearance target relative to the obstacle under the foot, not a one-sided bonus.** Neither paper has
   one; the closest pieces are Hiking's `foot_clearance` (low side, ours) and SSR's `swing_h` (saturating, ours). For ACP: penalise
   (sole - max terrain height under the swing path - target)_+ with target about 6-8 cm, alongside the padded-ring face penalty
   (which pays only for distance from faces, so lifting higher is free). SSR's impact-velocity term (-1.3 sum v_z^2 c) also makes
   high swings cost at touchdown.
3. **Arms: Hiking's `freeze_upper_body` (L1 to default, -0.004) is the paper fix and it gives still arms, not swing.** Natural swing
   needs a reference: an arm-only style term (shoulder pitch counter-phase to the opposite hip pitch) or an arm discriminator on
   X2-feasible clips. Both ports learned that unfiltered human arm references hit the X2 shoulder-roll limit and the hips, so any
   reference must be limit-checked first.
