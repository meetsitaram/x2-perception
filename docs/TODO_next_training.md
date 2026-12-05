# To do for the next ACP training run (sim-to-real)

Items found on the real X2 (2026-11-19, docs/FINDINGS.md X5-X13). Each is added only once the sim or the robot shows it matters.

1. **Observation noise on the balance inputs, at SONIC's level** (user, 2026-11-19: "policy trained to expect an almost perfect
   attitude - add that to the to-do list for the next training run"). ACP trains with gravity noise ±0.0125 (about ±0.7 deg) and
   angular-velocity noise ±0.05 rad/s (`models/acp/code/acp/env.py` `_proprio`). SONIC's X2 line trains with ±0.05 / ±0.2 rad/s (v1,
   `gwbc-x2/gear_sonic/config/manager_env/observations/policy/local_dir_hist.yaml`) and ±0.10 / ±0.4 rad/s (v2,
   `local_dir_hist_v2.yaml`, "doubled for sim2real"): 4-8x wider. Joint position ±0.01 (SONIC ±0.01-0.02), joint velocity ±1.5 rad/s
   (SONIC ±0.5-1.0). Proposal: gravity ±0.05-0.10 and angular velocity ±0.2-0.4 rad/s, or a per-episode attitude bias of a few
   degrees on top, so a residual IMU or mounting error cannot tip the policy.
2. **Arm gains** (user, 2026-11-19: shoulders feel weak; FINDINGS X15). ACP trains with the vendor MC's arm gains (shoulder pitch / roll /
   yaw kp 30 / 20 / 20, kd 1.0); SONIC uses the armature-rule gains (shoulder pitch and roll kp 34.9 kd 2.22). Fine for walking and
   the apparatus; revisit if the arms are needed (contacts with hands, carrying).

## Added 2026-11-26 (user: "Our previous runs on real robot also had us plan for more domain randomness and adjustments to the KP kd values and others")

What ACP trains with today (`models/acp/code/acp/env.py`, randomisation block and `_proprio`) against what the real X2 showed:

3. **Joint gains (kp / kd).** Today: the vendor MC set (hip kp 100 kd 3-4, knee 150 / 5, ankle pitch 40 / 3, ankle roll 30 / 2),
   each randomised x0.9-1.1. Real: the delivered stiffness was x0.77 with the old Python writer and x0.98 with the C++ relay
   (FINDINGS X11); the deploy sim falls below x0.55 (X7). SONIC, stable on the same robot, uses the armature-rule set (hip / knee
   114.8 / 7.31, ankle pitch 34.9 / 2.22, ankle roll 12.4 / 0.79; damping ratio 2): ACP's damping is about half of it (X12).
   Proposal: decide the gain set (keep MC, or the armature rule with higher damping), randomise kp x0.75-1.15 and kd x0.6-1.4,
   and deploy with exactly the trained set.
4. **Command delay.** Today 0-20 ms per environment. Real: torque follows the target with a 20 ms best lag (X8), relay gaps up to
   6-14 ms (X11), about 80 ms measured end to end earlier (real_robot_instability_imu_frame.md). Proposal: 0-40 ms, plus occasional
   held commands (a target repeated for 1-3 steps).
5. **Pushes.** Today none in training (the eval's randomised protocol pushes every 6-10 s at 0.2-0.5 m/s). Proposal: velocity kicks
   of 0.2-0.6 m/s every 5-10 s, and short torso force pulses (the real robot was nudged up to 3 rad/s gyro, X14).
6. **Attitude / IMU errors** (with item 1): a per-episode IMU mount bias of +-2-3 deg roll / pitch on top of the per-step noise
   (X13: a 3-10 deg false tilt tipped the policy).
7. **Mass, friction, motor.** Today legs x0.85-1.15, torso payload -2 to +4 kg, CoM +-2.5 / 5 cm, friction 0.3-1.2, armature
   x0.9-1.1, joint calibration +-0.01 (ankles +-0.03) rad. Proposal: keep; add a torque limit scale x0.85-1.0 (the knee and ankle
   reach their limits on 1-5 % of steps, X8) and a payload on the arms / hands for carrying.
8. **Terrain.** terrain-park extended_v5 (stepping_stones: drops, up / down steps, winding turns) and more routes before the
   launch (user, 2026-11-26; agentic/docs/USER_TODO.md #12); high-rise stair routes (risers 0.18-0.22 m).
9. **Arm gains** (item 2) if the arms will carry things (the pelvis camera was chosen for carrying, docs/hardware/pelvis_camera_mount).

10. **Arm command** (2026-11-27; user: hands in odd positions on the real robot, and arms that swing, stay tucked in front of
    the hips, or hold things with both or one hand). Written, CPU-checked, not yet trained: `models/acp/code/acp/arms.py`, on with
    `ACP_ARM_CMD=1` (off = the old code path). 28 more inputs (commanded arm angles + masks) for the actor and both critics; goal
    envs draw swing 40 % / tucked 20 % / carry 20 % / carry left 10 % / carry right 10 %, +-0.15 rad jitter, 0-3 kg in the carrying
    hand(s); reward `track_arm` weight 3.0, tolerance 0.35 rad. Checkpoints widen on load (new columns zero: same output; fresh Adam).
    `python -m acp.arms_test` passes. The eval adapter (`eval/adapters/acp.py`) builds the 28 inputs for a widened actor (mode from `ACP_ARM_MODE`,
    default swing) and clips arm targets to the joint range; unchanged actors run as before (2 / 2 on the apparatus, checked).
    **Still to do before it can run on the robot:** the deploy node must do the same (mode from the operator's pad);
    the first few hundred iterations must be checked for walking regressions (success and speed per terrain) against the
    unwidened run. Cause: docs/FINDINGS.md 2026-11-27.

## ACP vs the SONIC X2 training (2026-11-26, user: "what about diffs on DR compared to sonic training we did in the past?")

SONIC X2 = `gwbc-x2/gear_sonic/config/exp/manager/universal_token/all_modes/sonic_x2_leg5_pico_combined_ft.yaml` (events
`manager_env/events/tracking/level0_4_pd.yaml`, observations `local_dir_hist_v2.yaml`); ACP = `models/acp/code/acp/env.py`.

| | ACP (now) | SONIC X2 (leg 5) |
| --- | --- | --- |
| kp / kd | x0.9-1.1 / x0.9-1.1, per robot | x0.85-1.15 / x0.85-1.15, per episode (a "deploy" set, kp x0.8-2.5, kd x0.4-6.0, exists for retuned deploy gains, not used by leg 5) |
| Gain set | vendor MC (damping about half) | armature rule (damping ratio 2) |
| Pushes | none | velocity set every 4-6 s: +-0.5 m/s x / y, +-0.2 z, +-0.52 rad/s roll / pitch, +-0.78 yaw |
| Mass | legs x0.85-1.15, torso -2 / +4 kg | every body x0.8-1.2 per episode; torso and wrists x0.8-2.5 at start |
| CoM (torso) | +-2.5 / 5 / 5 cm | same (+-2.5 / 5 / 5 cm) |
| Friction | 0.3-1.2 | static 0.3-1.6, dynamic 0.3-1.2, restitution 0-0.5 |
| Joint offsets | +-0.01 rad (ankles +-0.03) | +-0.01 rad |
| Gravity / gyro noise | +-0.0125 / +-0.05 rad/s | +-0.10 / +-0.4 rad/s (v2, "doubled for sim2real") |
| Joint pos / vel noise | +-0.01 / +-1.5 rad/s | +-0.01-0.02 / +-0.5-1.0 rad/s |
| Command delay | 0-20 ms | none found in the configs |
| Armature | x0.9-1.1 | not randomised |

Take from SONIC: pushes including angular kicks, the wider mass (torso / wrists up to x2.5 = carried loads), friction to 1.6,
gyro / gravity noise, the armature-rule gains. Keep from ACP: the command delay (SONIC has none), armature randomisation.

## Added 2026-11-29: perception delay (none in any track today)
Real X2: the maps reach the policy ~90-120 ms after the world (docs/FINDINGS.md 2026-11-29). Training: ACP's planner and tracker maps are always current; the depth student has no frame delay; SSR and Hiking not checked beyond "none found". Humanoid Parkour Learning randomises depth latency 60-120 ms and proprioception latency 5-45 ms. To add: map delay 60-120 ms in ACP (switch built 2026-11-29, off until the user decides), frame delay in the student (in progress), proprioception delay 5-45 ms (not started).
