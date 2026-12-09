# Gamepad pairing reset on the robot (2026-12-08)

Controller: Xbox Wireless Controller (Series X|S, firmware 5.17), paired over Bluetooth LE to PC2. PC2's autopair service
(`x2-pad-autopair.service`, `~/gear-sonic/x2_pad_autopair.py`) reconnects paired pads and pairs new ones in pairing mode;
SONIC's pad daemon (`pc2_pad_daemon.py`) publishes the pad to our `pad.py` (ZMQ). Times are Pacific (robot clock + 16 h).

## Verdict

The controller's pair button (the small button on top, next to the USB port) was most likely pressed by accident while
loading the robot into the car. That makes the controller drop its link and **forget its side of the pairing**. The robot
keeps its side, so:

- a power cycle of the controller does not bring it back (the robot's reconnects are refused);
- putting the controller in pairing mode brings back a **half link**: the robot shows it connected and can make it buzz,
  but no button or stick input arrives (the keys no longer match);
- the fix is to delete the robot's pairing record and pair again.

The robot stayed safe throughout: without pad input the node keeps the robot in its current state (here an e-stop safe
hold); the deadman is off.

## Timeline

| PT | What happened | Evidence |
|---|---|---|
| 16:43:31 | Controller ends the link itself, battery 100 % | bluetoothd: `Device 78:86:2E:8C:BC:D2 disconnected, reason 3` (remote side ended it); battery last read 100 % at 16:37 |
| 16:43-16:49 | Robot retries about once a minute, every attempt refused; controller flashing slowly | `att_connect_cb() ... Connection refused (111)` |
| 16:49:12 | Pair button pressed: robot reconnects on its old record | `connected_callback() ... 78:86:2E:8C:BC:D2 connected`; `Connected: yes`; controller still flashing fast |
| 16:49-16:52 | Half link: the robot's 4 s e-stop reminder buzz reaches the controller (`hog-lib forward_report`), no input reaches `pad.py` (stick values exactly 0.0, D-pad presses not logged) | `pad.log`, bluetoothd |
| ~16:52 | User removes the robot's record (`bluetoothctl remove 78:86:2E:8C:BC:D2`), pair button again; autopair pairs it fresh | live stick values (0.01) in `pad.log`; D-pad up said "Recording on." |

Also seen in the same minutes, not related: the robot's Wi-Fi was weak (-77 to -81 dBm) and roamed between access points
twice (16:41-16:42), changing its address.

## Recovery procedure (competition)

1. Controller flashing and not driving the robot: press the Xbox button once and wait up to a minute (a plain drop
   reconnects by itself).
2. Still not working, or the pair button may have been pressed: on PC2 run
   `bluetoothctl remove 78:86:2E:8C:BC:D2`, then hold the controller's pair button until it flashes fast. The autopair
   service pairs and connects it within about 15-30 s.
3. Check that input arrives: press D-pad up (the robot says "Recording on."), then clear the e-stop (A+X gesture) and do
   the start gesture.

Do not plug the controller into another computer by USB or pair it elsewhere in between: it then reconnects to that
device instead.

## Prevention / open

- Cover or tape over the pair button for transport and the competition.
- Open: the robot cannot tell a half link from a working one. A check in `pad.py` that says "Gamepad connected but no
  input" when the pad daemon reports a connected pad with no state change for N seconds after connecting would have shown
  it at once (not built).
- The second paired pad (DualSense `D4:2F:4B:26:E7:B1`) stays in the robot's list; the autopair keeps trying it every
  ~20 s, harmless.
