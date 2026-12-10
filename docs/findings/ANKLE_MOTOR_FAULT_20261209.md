# Ankle motor fault: "Sorry, I cannot stand up" (2026-12-09, competition day)

Robot model: nist_challenge (pair 38k + depth student S4), waist camera. Times are Pacific. PC1's logs use Pacific time;
the robot's own clock (PC2) runs 16 h ahead.

## Verdict

The challenge was completed in the morning. After that, on extra stair attempts for bonus points, the robot fell on the
stairs (9:44:29). About a minute later, during the first walk after recovering it, the **right ankle roll actuator stopped
reporting**. PC1's motor bus raised error `0x00560102`, and PC1's health monitor raised **code 42**, which plays
"Sorry, I cannot stand up. Please shut down immediately and check the error details in the client." (red light) and
**puts the lower body (legs and waist) into damping; the arms stay free**. The robot fell and was stopped for the day.

Afterwards the fault came back on its own several times:
- after restarts our model ran, and the legs lost torque 1.3 s after it took over (4:06 PM);
- at 5:20 PM, moving the ankles by hand was enough to trigger it, with nothing of ours running.

**Loading the stock controller (MC) resolved it.** In the evening, after a reboot, the robot was started with the
stock controller. It stood and walked ~40 s with no motor warnings, errors or health fault (5:24 PM boot). After the next
reboot our model walked normally again.

Plain reboots had not helped:
- After the 9:54 reboot the right ankle motor was still "not online".
- After the 4:04 - 4:12 PM reboots the motors came up clean, but the fault came back as soon as our model ran (4:06 PM)
  or the ankle was moved by hand (5:20 PM).

So the step that made the difference is running the stock controller (its own startup, stand and walk) before our model.
Our guess at why: its startup re-initialises or clears a fault state in the ankle drive that our start does not, since
our start stops the stock controller and commands the joints directly. Not confirmed; asked AgiBot.

The right ankle roll was already weaker than the left before the fall (below), so treat it as a weakened actuator, not a
one-off.

## Timeline

| PT | What happened | Evidence |
|---|---|---|
| 12-08 evening | Right ankle roll delivers less torque than asked: 0.68 and 0.80 of what was asked (left 0.94 / 0.92) | our run records |
| 09:31 - 09:35 | Course run 1. PC1 logs motor *warnings* 533 / 534, mostly LEG motor 6 and 12 (warning level, robot walks normally) | PC1 `hal_ethercat` |
| 09:39 - 09:44 | Course run 2. Right ankle roll torque ratio down to ~0.7 (left 0.84 - 0.94) | our run record |
| **09:44:29** | **Fall on the stairs**, straight to damping. Warnings only; no PC1 fault, no voice | PC1, our run record |
| 09:45:26 - 09:46:13 | E-stop set and cleared twice | our run record |
| 09:46:25 - 09:47:23 | Robot raised to standing, walks slowly in short bursts (~24 s walking); right ankle roll ratio 0.55 - 0.67 | our run record |
| **09:47:23.738** | Right ankle roll **stops reporting** (position frozen at 0.211 rad, last speed 15.7 rad/s); PC1 error `0x00560102` every 0.1 s from here | PC1, our run record |
| 09:47:23.80 | Robot passes 30 deg tilt (falls) | our run record |
| **09:47:23.830** | PC1 health code **42**: "Sorry, I cannot stand up", repeated every 30 s | PC1 `task_manager` |
| 09:54 reboot | PC1: right ankle motor (lower board, node 12) **"not online"**; its position then reads 6.283 rad (one full turn) | PC1, our run record |
| 16:04 - 16:12 reboots | All 15 lower-body motors online, no errors at boot | PC1 |
| **16:06:37.74** | Our model takes over on the gantry; 1.3 s later **all legs and waist lose torque in the same 10 ms** (arms fine); PC1 `0x00560102`. Our relay kept sending commands at 500 Hz, so the cut-out was on the motor side. Ankles whir afterwards | PC1, our run record, relay log |
| **17:20:09 - 17:20:11** | Robot standing in damping, nothing of ours running; **ankles moved by hand** -> warnings LEG 5 (534), LEG 11 (533) -> `0x00560102` -> code 42 -> lower body to damping | PC1 |
| 17:24 - 17:28 | **Stock controller loaded**: stand, walk, stand; no motor faults. **This resolved it** | PC1 |
| evening | Reboot, our model started from the gamepad: walks normally again (user) | not yet checked in the logs |

## What it looked and sounded like

**The robot goes into damping by itself** ("auto damp").
- When PC1's health monitor raises code 42, it puts the **lower body (legs and waist) into damping**. The arms stay
  free.
- It happens without any command from us or from the gamepad:
  - at 9:47:23 when the robot fell;
  - at the boots after that, while the fault was still there (the user heard it go to damping at start);
  - at 5:20 PM when the ankles were moved by hand, with none of our software running.
- It comes with the voice "Sorry, I cannot stand up. Please shut down immediately and check the error details in the
  client." (repeated every 30 s) and a red light.
- Not to be confused with:
  - our own damping ("All joints in damping mode.", after an e-stop or a start);
  - the stock controller's normal damping mode. At 5:27:10 PM, after the fix, the stock controller switched itself from
    stand to damping when an ankle was moved by hand, but with no motor warning, error or voice. Its log does not say
    why.

**The ankle motors whir.**
- A whirring or whining from the ankles was heard:
  - after the 4:06 PM collapse (robot on the gantry);
  - at the next start, as the robot went to damping by itself;
  - at 5:20 PM when the ankles were moved by hand.
- At rest, with the robot limp, it stopped. A read-only check at 4:15 PM showed all 12 leg motors at ~0 torque,
  49 - 50 V, 24 - 31 C and normal angles.
- Reading:
  - Some whir is normal when a joint in damping is moved by hand: the motor resists, or acts as a generator through
    its gearbox.
  - A whir that continues after letting go, or a whir from one ankle only, means the drive is active on its own: power
    off.
  - Compare both ankles by hand. A notchy, loose or clicking ankle is the damaged one.
- It was not heard after the stock controller fixed it (user, evening).

## What the logs say

- **PC1 motor bus** (`/agibot/nfs/soc0/log/log_<boot>/hal_ethercat/hal_ethercat_x2.log`, readable from PC2):
  - `Motor Errors (LEG): Motor id [N] : 533 / 534` are **warning** level.
  - `error event id: 0x00560102` is the one that matters.
  - At boot, `Slave 2 motor nodeId: N, online: 1/0` lists the lower-body motors (15: 12 legs + 3 waist).
- **PC1 health monitor** (`.../task_manager/task_manager.log*`): `Get All Post Proc Codes: | 42` plus the "Sorry" voice.
  Its actions hit only the lower body.
- **Motor numbering:**
  - We assume LEG ids 1 - 12 follow our joint order (left hip pitch, hip roll, hip yaw, knee, ankle pitch, ankle roll, then the right leg), so 5 / 6 = left ankle and 11 / 12 = right ankle.
  - The X2 ankle may be driven by two motors through rods, in which case 5/6 and 11/12 are each ankle's motor pair.
  - Asked AgiBot to confirm.
- **Every boot** warns `UDCU firmware version is less than 1.0.8 ... please update UDCU firmware` and
  `DCU state check failed, error code: 1` before EtherCAT starts on a retry. Asked AgiBot.
- **What the stock controller was doing:** its mode history is in `.../mc/mc.log`, in the "Start to switch action" lines.
- **Our run record:**
  - The torque ratio is measured torque / (kp * (target - position) - kd * velocity) whenever more than 5 Nm was asked.
  - It is noisy minute to minute.
  - It uses the motor's own torque estimate.

## Recovery (competition use)

Symptom: "Sorry, I cannot stand up", red light, legs and waist limp, arms free.

1. Hold the robot, e-stop, power off. Do not keep starting our model: it trips again (4:06 PM).
2. Power on. Let the stock controller stand the robot and walk a few steps, on the gantry with the feet on the floor.
   Stop at the first whir or "Sorry".
3. If that is clean: power off and on again, then the normal gamepad start of our model.
4. Check PC1 for errors before walking: `robot_status.sh`, or on PC2
   `grep -c "error event" $(ls -d /agibot/nfs/soc0/log/log_* | tail -1)/hal_ethercat/hal_ethercat_x2.log` (0 = clean).

Step 2, the stock controller, is what resolved it on 2026-12-09. Plain reboots (9:54, 4:04 - 4:12 PM) did not.
At the competition this would have taken about 5 minutes and might have allowed a second attempt.

## What was done / open

- Done:
  - All of the day's logs are copied to `~/acp_robot_logs/20261209_nist_challenge/`:
    - our run records in `fast/blackbox/`
    - our logs and videos in `robot_log/`
    - raw PC1 and PC2 logs in `vendor_logs/`
  - Vendor package of PC1 logs only, with a README of the timeline and questions:
    `vendor_report_X2_ankle_roll_20261209.zip`.
- Open (user): send the package to AgiBot. Questions in it:
  - What do codes 533 / 534, `0x00560102`, `0x00560004`, `0x00550004`, `0x00450004`, `0x00500004` and health code 42 mean?
  - Which joints are motors 5, 6, 11, 12?
  - Should the right ankle actuator be inspected or replaced?
  - Why does one motor fault damp the whole lower body?
  - Should we update the UDCU firmware?
- Open: pull PC1's logs from the evening boots (our model's run after the stock controller) and add them to the vendor package.
- Open: until AgiBot answers, run short sessions, avoid falls and hard stair work, and keep recording on.
- Related: the course runs were not recorded on the robot. Recording was switched off (D-pad down) from 9:28 to 9:46,
  so the phone video and the run record are the only record of the course. Recording on vs off made no measurable
  difference to the model's timing (control step p99 30.0 vs 26.8 ms, depth age p99 49 vs 50 ms).
