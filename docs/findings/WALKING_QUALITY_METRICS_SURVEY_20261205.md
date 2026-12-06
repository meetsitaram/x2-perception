# Walking-quality metrics beyond success rate: literature survey (2026-12-05)

Sources: arXiv HTML pages, read through a web fetcher (evaluation and reward sections). Section labels are the papers' own.
"Eval" means reported as a result. "Reward" means a training term. Where a paper gives no formula, this survey says so.
Survey caveat: the fetcher summarised long pages. ACP was read in two halves, SONIC's reward table in a second pass, and
Miki 2022 only from the main text plus the supplement summary. Re-read a formula in the paper before relying on it in code.

## 0. Priority check: ACP planned-contact reward vs our port (coordinator request)

- **ACP (2610.31608), Table 3, "Reward Functions" (Materials and Methods):** the term is
  `track_planned_contact = exp( - sum_b m_b ||p_exec,B^b - p_hat^b||^2 / (sigma_c^2 * max(1, sum_b m_b)) )`.
  - The caption gives `sigma_c = 1` "in the corresponding SI units", so **1 m, not centimetres**.
  - The weight is **1.5·eta_rew in Stage 2** (annealed in) and **1.5 in Stage 3** (Suppl. Methods, "Contact and reward annealing", Eq. 3).
  - The Stage 3 goal terms are **move2goal 40** and **standatgoal 20**, with track_base_pos at 3.0 (sigma_p 0.5 m, sigma_r 1 rad).
  - The reference-contact terms are track_contact_label 5.0, track_contact_pos_base 2.0 and track_contact_pos_global 1.0, all with sigma_c = 1. In Stage 2 they are scaled by (1-eta_rew); in Stage 3 they are off.
- **Port (`models/acp/code/acp/env.py`):** the port matches the paper.
  - SIG_C = 1.0 (line 45). Weights are 1.5 / 40 / 20 (line 56).
  - Lines 909-910 take the masked sum over planned bodies and divide by `SIG_C^2 * max(1, sum m_b)`. That is the paper's normaliser, not the total body count.
  - The port compares world-frame points (`pts` vs `plan_w`); the paper uses the base frame. Squared distance is the same in either frame, provided both points are expressed in the same frame. So there is no discrepancy.
- **The scale is very loose.** With sigma = 1 m, a 5 cm miss gives reward 0.9975 and a 20 cm miss gives 0.96. The term barely shapes placement at the centimetre level. This is the paper's choice.
- **BeamDojo (2502.10363), Eq. 2, Table VII:** foothold reward `r = - sum_feet C_i sum_j 1{d_ij < eps}`, where d_ij is the terrain height under sole sample j and eps = -0.1 m (App. VI-B).
  - It is sparse and count-based, with weight 1.0. The number of samples n is not given.
- **SONIC (2511.07820), reward table (Table S2.3):** it has no foothold or foot-contact reward. Tracking terms:
  - body link position (root-relative): sigma 0.3, weight 1.0
  - body link orientation: sigma 0.4, weight 1.0
  - root orientation: sigma 0.4, weight 0.5
  - body link linear velocity: sigma 1.0, weight 1.0
  - body link angular velocity: sigma 3.14, weight 1.0

  Each is `exp(-mean_b ||err||^2 / sigma^2)`. Units are not stated (implicitly m, rad, m/s, rad/s). The only contact term is an undesired-contact penalty: count of bodies other than ankles and wrists with force above 1 N, weight -0.1.
- **For comparison, PHP (2602.15827) Table IV:** body position sigma 0.3 m, anchor position sigma 0.3 m. **DTC (2309.15462):** foothold reward `-ln(||p*-p||^2 + 1e-5)`, which is much sharper at the centimetre level.

## 1. Table: paper | metric | definition | train/eval

| Paper | Metric | Definition (unit) | Train/Eval |
|---|---|---|---|
| ACP 2610.31608 | Contact placement error | Euclidean distance between commanded and realized contact position at contact onset, averaged over valid contact events (m); §0.3 | Eval (training uses the contact-tracking terms above) |
| ACP | Vertical error | <0.1 m vertical error, used as the success test for sit, stand and get-up (m); §0.3 | Eval |
| ACP | Category-weighted success | Mean success with terrain categories weighted equally (%); Fig. 7 | Eval |
| ACP | Composite-course success | Success also requires reaching target height, staying in the lane and avoiding the pit; §0.3.4 | Eval (stricter success) |
| ACP | Stumble, slippage, flat orientation | Horizontal force > 1.1·vertical + 1 N; foot speed > 0.5 m/s in contact > 0.026 s; squared horizontal gravity; each weight -10 (Table 3) | Reward |
| SSR 2605.30770 | Support deficiency rho | 1 - (1/n)·sum_k 1{h_foot - h_k < eps_h} over a 22.5x10 cm sole patch sampled every 2.5 cm; §3.2 Eq. 2 | Reward (Eq. 3) and basis of the eval metrics |
| SSR | Mean support ratio (MSR) | Mean of (1 - rho) over footholds (fraction); §4.2 | Eval |
| SSR | Safe foothold rate (SFR) | Fraction of footholds with support ratio > 75%; §4.2 | Eval |
| SSR | Average power (AP) | Mechanical power (W); §4.2, Table 1 | Eval |
| SSR | Peak foot contact force (PFCF) | Peak contact force, a proxy for impact softness (N); §4.2, Table 1 | Eval |
| SSR | Stumble | ‖F_xy‖ > 3·\|F_z\|, weight -2 (App. A.3) | Reward |
| Hiking in the Wild 2601.07718 | Mean foot landing area fraction | Fraction of foot area supported by terrain, while the base is near the obstacle (0-1); §4.2, Table 1 | Eval |
| Hiking | Mean reaching time | Time to target, successes only; success = within 0.25 m in 15 s (s); §4.3, App. C | Eval |
| Hiking | Long-duration stability | Minutes walked without a fall or assist; §4.1 | Eval |
| Hiking | Edge penetration, undesired contacts, feet height | Edge volume points x (‖v‖+eps), weight -4; non-foot contacts, weight -1; Table 5 | Reward |
| BeamDojo 2502.10363 | Traverse rate | Distance before fall / terrain length (%); §V-A | Eval |
| BeamDojo | Foothold error E_foot | Mean share of sole samples outside intended footholds (%); §V-A | Eval |
| BeamDojo | Smoothness | ‖a_t - 2a_{t-1} + a_{t-2}‖²; §V-B2, Table III | Eval and reward |
| BeamDojo | Feet air time | Seconds of swing; Table III | Eval and reward |
| BeamDojo | Time cost, average speed, error rate | On a 2.8 m stone course at commanded speed (s, m/s, %); §V-C2, Table IV | Eval |
| PIM 2411.14386 | none | No quality metrics; velocity estimation loss and terrain level only (§IV-A) | — |
| Humanoid Parkour Learning 2406.10759 | Average moving distance | Distance before fall or stop, max 14.4 m (m); §4.2 | Eval |
| HPL | Collision | Count of contacts with force > 0.1, weight -10; App. C | Reward |
| DPL 2510.07152 | Traversing rate | Distance before termination / total (ratio); §V-A | Eval |
| DPL | Stumble times | Stumbles counted over a 10-step flight (count); §V-C, Table IV | Eval |
| PolygMap 2510.12346 (model-based) | Total climbing time; time per step | s; §IV-B | Eval |
| PolygMap | Max footstep error | Detected vs executed foothold (mm), compared with the 26 cm foot on a 28 cm tread; §IV | Eval |
| PolygMap | Foot tracking error x, z | Desired vs actual swing trajectory (mm); §IV-C | Eval |
| Gallant 2511.14625 | Collision momentum E_collision | Cumulative momentum through all non-foot contacts (unitless in tables); §4.2.1 | Eval |
| Gallant | Failure taxonomy | Latency-induced collision, missed gap, poor state estimation; Suppl. §3 | Eval |
| Gait-adaptive under-base 2512.07464 | **Safe success ratio** | Fraction of rollouts that cover a fixed distance with no fall and no safety-constraint violation; §IV-C, Fig. 7 | Eval |
| Gait-adaptive | Feet hold | exp(-100‖p_foot - p_ctr‖²), weight 0.5; Table I | Reward |
| Deep Whole-body Parkour 2601.07701 | MPJPE-global, MPJPE-base | Mean per-joint position error in global and base frame (no formula); §IV-B | Eval |
| Deep WB Parkour | x-y position variance | Batch variance of the robot's position; §IV-B | Eval |
| RPL 2602.03002 | Real-world failure categories | Foot lands near stone perimeter; foot lands near lateral stair edge; payload swing (count/10); §4.7, Table 5 | Eval |
| RPL | Foot edge and foothold penalties | Dilated edge mask; sole grid coverage (no formula); §3.1.2 | Reward |
| Now You See That 2602.06382 | Average power | P = (1/T)·sum_t ‖tau_t ⊙ qdot_t‖₂ (W); §IV-A4 | Eval |
| NYST | Power degradation ratio | (P_noisy - P_clean)/P_clean (%); §IV-A4 | Eval |
| PHP 2602.15827 | Peak and average speed, distance, skill duration, climb time | m/s, m, s; §IV-A1 | Eval |
| Omnidirectional stairs 2603.07928 | **Safe stepping rate** | Non-hazardous steps / total steps; hazards are a foot hitting the riser and landing on a step edge; §IV-B1 | Eval |
| Omni stairs | Forward velocity tracking | Measured vs 0.7 m/s commanded on 15 cm stairs; §IV-B1 | Eval |
| Omni stairs | Edge-stepping and foot-collision penalties | r_edge = p_edge·d_edge, edge under the front half of the foot; dense riser collision; Eqs. 4-9 | Reward |
| CReF 2603.29452 | Stair failure count, ascent vs descent, by difficulty | Count; §III-B1, Table III | Eval |
| CReF | Touchdown median absolute deviation | Spread of touchdown positions on hard stairs (cm); §III-B2 | Eval |
| CReF | Ankle-riser collision count | Count while ascending; §III-B2 | Eval |
| CReF | Risky-state flag | \|roll\| or \|pitch\| > 0.20 rad; §III-B3 | Eval (analysis) |
| CReF | Foothold placement, stumble | exp(-d_xz/s) at touchdown, +2; ‖F_xy‖ > 5·F_z, -10; Table I | Reward |
| GuideWalk 2606.10449 | Traversal time T | Successes only (s); §III-A | Eval |
| GuideWalk | Proximity to obstacles (PO) | Minimum robot-obstacle distance along the path (m); §III-A | Eval |
| GuideWalk | Joint acceleration | Mean (no formula); §III-C | Eval |
| Echo in the Steps 2609.28960 | Foothold accuracy (FA) | Mean share of foot-contact samples inside intended footholds (%); §5.1 | Eval |
| Echo | Double-support ratio | Share of time with both feet in contact; §5.1.1 | Eval |
| SONIC 2511.07820 | Root-relative MPJPE | mm; §2.1 | Eval |
| SONIC | Acceleration error, velocity error | Simulated vs reference (mm/frame², mm/frame); §2.1 | Eval |
| SONIC | Tracking success | Failure if height deviates > 0.25 m or root orientation > 1 rad; §2.1 | Eval |
| Miki 2201.08117 | Hike time vs signage | 78 min vs 76 min (planner time) and 35 min to the summit; §2 | Eval |
| Miki | Falls; step success within 5 s; max speeds | Count; s; m/s and rad/s; §2, S2, S9 | Eval |
| Miki | Foot clearance, shank/knee collision, foot slip | r_fc, r_co, r_slip; §S7 | Reward |
| Robot Parkour Learning 2309.05665 | Average distance | Max 3.6 m (m); §4.1, Table 2 | Eval |
| RPL-23 | Penetration reward | -sum_p (a·1[p] + b·d(p))·v_x; §3.1 | Reward |
| Extreme Parkour 2309.14341 | Mean x-displacement (MXD) | Normalized waypoints reached (0-1); §4.3.1 | Eval |
| Extreme Parkour | **Mean edge violation (MEV)** | Mean number of foot contacts within 5 cm of an edge per time step; §4.3.1 | Eval (paired with reward Eq. 3) |
| Extreme Parkour | Mean time until failure | s; §4.3.1 caption | Eval |
| ANYmal Parkour 2306.14874 | none beyond success | Speed and joint range descriptive only; stumble (F_xy > 2 F_z) and knee/shank collision are rewards; S1 | — |
| **Extra:** DTC 2309.15462 | Foothold tracking error | Smallest horizontal foot-to-assigned-foothold distance during stance (m; mean 2.3 cm) | Eval |
| DTC | Failure rate vs stuck rate | Torso contact; neither succeeded nor failed (%) | Eval |
| DTC | Missed stepping stones | Count | Eval |
| **Extra:** Risky Terrains 2311.10484 | **Clean success rate** | Trials "perfectly finished", with no recovered misstep; §V-B, Table II | Eval |
| Risky Terrains | Survival rate | Trials that missed a step but recovered; §V-B | Eval |
| **Extra:** Egocentric Vision 2211.07638 | Avg x-displacement, mean time to fall | m, s; §3-4 | Eval |

## 2. Metrics in 3 or more papers

1. **Foothold quality: support or edge.** 9 papers.
   - Support or landing area: SSR MSR/SFR; Hiking landing area fraction.
   - Share of samples outside footholds: BeamDojo E_foot; Echo FA.
   - Edge contacts: Extreme Parkour MEV; Omni stairs safe stepping rate.
   - Distance to target: ACP contact placement error; DTC; PolygMap.

   Edge or foothold terms are also rewards in Hiking, HPL, RPL, Omni, CReF, Gait-adaptive, BeamDojo and Extreme Parkour.
2. **Traverse rate / distance before failure.** 6 papers: BeamDojo, DPL, HPL, Robot Parkour, Extreme Parkour, Egocentric Vision.
3. **Time to traverse / speed.** 7 papers: Hiking, BeamDojo, PolygMap, GuideWalk, PHP, Miki, Omni stairs (velocity tracking).
4. **Obstacle-face collisions.** 4 papers: Gallant collision momentum, CReF ankle-riser count, Omni riser collisions, GuideWalk proximity.
   Collision is a reward in most others: Hiking, HPL, Gait-adaptive, Miki, ANYmal Parkour.
5. **Safe or clean success variant.** 3 papers: Risky Terrains clean success, Gait-adaptive safe success ratio, Omni stairs safe stepping rate. Also ACP's composite-course strict success.
6. **Failure taxonomy or failure split.** 4 papers: RPL, Gallant, CReF (ascent vs descent), DTC (fail vs stuck).
7. Under 3 papers as an eval metric:
   - **Stumble:** a reward in 7 papers (ACP, SSR, PIM, DPL, Gait-adaptive, CReF, ANYmal Parkour) but an eval count only in DPL.
   - **Energy/power:** eval in SSR and NYST only.
   - **Smoothness:** eval in BeamDojo and GuideWalk.
   - **Orientation:** a reward in nearly every paper, but an eval metric only in CReF (0.2 rad flag).
   - **MPJPE:** Deep WB Parkour and SONIC.

## 3. Recommended metric set for the X2 (stairs with open risers and nosings, 4x4 beams, wedges and ramps, stepping)

Compute per trial from our data: eval trajectories (root pose and joints, with feet via forward kinematics), planner foothold targets, the ground-truth height map, and contacts. Report each beside success.

| # | Metric | Our computation | Source |
|---|---|---|---|
| 1 | **Clean success** (headline) | Success AND none of: foot lands with support ratio < 0.75 or on an edge; non-sole contact with an obstacle face; backward or retreat step; recovery step; \|pitch\| or \|roll\| > 0.20 rad. Report success, clean success and the share of each violation. | Clean success: 2311.10484 §V-B. Safe success: 2512.07464 §IV-C. Angle threshold: 2603.29452 §III-B3 |
| 2 | **Support ratio per touchdown**, giving MSR and SFR | At each touchdown (contact onset), place the X2 sole rectangle at the foot pose; sample a 2.5 cm grid; supported if h_sole - h_map(k) < eps (2-3 cm). MSR = mean; SFR = share > 0.75. This catches nosing and open-riser half-footholds. | 2605.30770 §3.2 Eq. 2, §4.2; 2601.07718 §4.2 |
| 3 | **Edge stance rate** | Share of touchdowns where any stance sole sample lies within 5 cm of an edge cell (height-map gradient above a threshold, e.g. a step > 3 cm). Report per step and per trial, split by edge type: nosing front, beam side, wedge edge. | MEV, 2309.14341 §4.3.1, Eq. 3; edge under the front half of the foot, 2603.07928 Eqs. 7-9 |
| 4 | **Foothold placement error vs the planner** | Horizontal distance between the realized touchdown position and the planner's foothold target for that step (m), mean and p95. Count misses > 5 cm. | 2610.31608 §0.3; DTC 2309.15462 |
| 5 | **Obstacle-face collisions** | Count, plus summed impulse (sum of \|F\|·dt), of contacts on non-sole bodies (shin, knee, toe tip) or on a sole whose contact normal is horizontal (riser, beam side, wedge face). | 2511.14625 §4.2.1; 2603.29452 §III-B2; 2603.07928 |
| 6 | **Stumble count** | Contact events with ‖F_xy‖ > 2-3·F_z, where k = 2 / 3 / 5 / 1.1 across the papers. Report per trial. | Eval count: 2510.07152 §V-C. Definitions: 2605.30770 A.3, 2411.14386, 2603.29452, 2610.31608 Table 3 |
| 7 | **Retreat steps and steps per tread** | A step is a retreat if the touchdown is behind the previous touchdown of the same foot along the route, or onto a lower tread than that foot already reached. Steps per tread = touchdowns / treads; the ideal for a step-over gait is 1 per foot per tread. Also report the double-support ratio. No paper defines retreat steps; recovered missteps are the nearest (2311.10484). | Our definition. Double support: 2609.28960 §5.1.1 |
| 8 | **Base pitch and roll** | Signed pitch: mean and minimum (backward lean), share of time with \|pitch\| or \|roll\| > 0.20 rad. Optionally the RMS of roll and pitch rates. | 2603.29452 §III-B3 |
| 9 | **Time to traverse and speed made good** | Successes only: time from the course start line to the goal; route length / time vs commanded speed. | 2601.07718 §4.3; 2606.10449 §III-A; 2502.10363 §V-C2 |
| 10 | **Traverse rate** | Distance along the route before failure / route length. Separates near-misses from early falls. | 2502.10363 §V-A; 2510.07152 §V-A |
| 11 | **Average power, cost of transport, peak foot force** | P = mean ‖tau ⊙ qdot‖ (torque from the PD law if not logged); CoT = P/(m·g·v). Peak sole contact force at touchdown (N). | 2602.06382 §IV-A4; 2605.30770 §4.2 |
| 12 | **Smoothness** | Mean ‖a_t - 2a_{t-1} + a_{t-2}‖² (needs actions logged); otherwise mean \|qddot\|. | 2502.10363 §V-B2; 2606.10449 §III-C |
| 13 | **Failure taxonomy** | Classify every failure: fall forward / fall backward (pitch sign at fall), slip off a nosing or edge (low support at the last touchdown), riser trip (collision followed by a stumble), stuck / timeout, out of lane. Split ascent vs descent. | 2603.29452 Table III; 2511.14625 Suppl. §3; 2602.03002 §4.7; DTC fail vs stuck |

Notes:
- **Ground truth for metrics 2 and 3:** use the simulator's ground-truth height field, not the policy's perceived map. For metric 5, use simulator contacts.
- **Defects tracked in the 2026-12 notes:** metrics 1, 2, 3 and 7 catch edge stance, step-down and recovery steps; metric 8 catches backward lean; metrics 5 and 6 catch face bumps. None of these show up in plain success.
- **No published consensus threshold:** eps for support and the 5 cm edge band are the papers' values. Treat them as defaults and fix them in docs/EVAL.md before comparing tracks.
