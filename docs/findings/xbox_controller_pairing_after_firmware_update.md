# Xbox controller would not pair with the X2 after a firmware update (2026-11-26)

Short version: after the Xbox Wireless Controller (model 1914) was updated to firmware 5.17, it connected to PC2 for a few
seconds and went back to flashing, for hours. There was not one cause but **five, stacked**; each fix only exposed the next
one, and the symptom looked the same every time. Fixed the same day. Log entry: docs/FINDINGS.md X17.

## Symptom

Controller on: logo flashes, PC2 shows `Connected: yes` for 1-5 s, then `no`, forever. No `/dev/input/js0`, so the start
ritual cannot be performed. It had worked over Bluetooth for weeks before the firmware update.

## Why it took so long

1. **Five independent faults produced one symptom.** "Connects, then drops" was the result of each of them, so every fix
   looked like it had failed.
2. **The tools reported success when nothing had happened.** `bluetoothctl remove` said "Device has been removed" while the
   kernel kept the old key; `bluetoothctl` printed "Pairing successful" and `Paired: yes` for a bond the controller did not
   hold. Hours went into trusting those lines.
3. **Guessing instead of measuring.** Pairing mode, the autopair service, the scan type and the Privacy setting were each
   changed on a hunch. One 20-second `btmon` trace showed the real exchange and settled in minutes what the guesses had not
   in hours. It should have been the first step, not the last.
4. **Wrong lead from the web.** A forum post blamed `Privacy = device`; turning it off changed nothing (xpadneo's own notes
   recommend keeping it on).
5. **No second machine to test on.** The desktop has no working Bluetooth adapter, and PC2's kernel has no `xpad`, so USB
   was not a fallback either.
6. **Timing with a person in the loop.** Pairing windows were opened without the operator knowing, and long messages buried
   the one thing they had to do.

## The five causes, in the order they were hit

| # | Cause | Evidence | Fix |
|---|---|---|---|
| 1 | The firmware update wiped the controller's bond; **PC2's kernel kept its old key**. `bluetoothctl remove` sends no MGMT "Unpair Device", so the key stayed and every connect retried it. No new pairing was ever attempted. | btmon: `LE Start Encryption` with the same LTK each time, answered `PIN or Key Missing (0x06)`; 0 SMP packets | `sudo btmgmt unpair -t 1 <MAC>` |
| 2 | BlueZ asks "Accept pairing (yes/no)" through the agent. A scripted `bluetoothctl` that does not answer rejects the pairing; the autopair service's one-shot calls have no agent at all. | btmon: `Pairing Failed: Numeric comparison failed (0x0c)`; bluetoothd: `No agent available for request type 2` | one `bluetoothctl` session with `agent` + `default-agent`, and `yes` sent after `pair` |
| 3 | **Race in the kernel (5.15.148-tegra).** Firmware 5.17 sends its identity key about 0.4 ms before the host sees "Encryption Change"; the kernel drops it and the pairing stalls until the controller gives up 30 s later. | dmesg: `Bluetooth: hci0: unexpected SMP command 0x08 from 78:86:...`; btmon: Identity Information at 4.916034, Encryption Change at 4.916472 | retry: pair, wait 7 s, `cancel-pairing` + `disconnect`, again. Won on attempt 3. |
| 4 | The controller had fallen back to the **Xbox console radio** (slow flash); PC2 heard nothing from it. | btmon: 0 advertisements from its address | double-press the pair button (switches back to Bluetooth) |
| 5 | **bluetoothd held stale state** from the failed attempts: it connected and encrypted, and stick reports arrived, but it never read the HID Report Map, so no input device was created. | btmon: report notifications on handle 0x1e, no read of handle 0x1c; no `uhid_create` in the journal | `sudo systemctl restart bluetooth` (the bond is on disk) |

After 5: `Xbox Wireless Controller` on `/dev/input/js0`, `xpadneo ... connected` in dmesg, buttons and D-pad read correctly.
Reconnecting a bonded controller has no key exchange, so the race (3) does not recur on reconnect; only a new pairing meets it.

## If it happens again (controller connects for a few seconds, then flashes)

On PC2 (`<MAC>` from `bluetoothctl devices`; the Xbox pad was `78:86:2E:8C:BC:D2`):

1. Look first: `sudo timeout 20 btmon > /tmp/bt.txt`, then
   `grep -E "PIN or Key Missing|SMP: |Pairing Failed|Reason:" /tmp/bt.txt` and `sudo dmesg | grep -i "unexpected SMP"`.
   - `PIN or Key Missing` on every connect, no `SMP:` lines: stale key (cause 1).
   - `Numeric comparison failed`: the prompt was not answered (cause 2).
   - `unexpected SMP command 0x08` in dmesg: the race (cause 3), retry.
2. Clear the key in the kernel and in BlueZ: `sudo btmgmt unpair -t 1 <MAC>; bluetoothctl remove <MAC>`.
3. Controller in pairing mode (hold the pair button about 3 s, fast flash). Slow flash and nothing seen on PC2: double-press
   the pair button.
4. Pair from one session that answers the prompt, retrying until `Paired: yes` (each try under 10 s):
   ```
   { echo "agent KeyboardDisplay"; echo "default-agent"; echo "pairable on"; echo "scan le"; sleep 4
     for a in $(seq 1 18); do
       echo "pair <MAC>"; for i in 1 2 3 4 5 6 7; do sleep 1; echo "yes"; done
       bluetoothctl info <MAC> | grep -q "Paired: yes" && { echo "trust <MAC>"; break; }
       echo "cancel-pairing <MAC>"; echo "disconnect <MAC>"; sleep 2
     done; sleep 6; echo "quit"; } | bluetoothctl
   ```
5. Connected but no `/dev/input/js0`: `sudo systemctl restart bluetooth`, then turn the controller on.
6. Check: `grep -i xbox /proc/bus/input/devices` and `ls /dev/input/js0`.

`x2-pad-autopair.service` can stay running throughout; it stays enabled at boot. Do not change `/etc/bluetooth/main.conf`
(`Privacy = device`, `JustWorksRepairing = always` are right).

## Lessons

1. Trace before changing anything: `btmon` and `dmesg` on the robot show the actual exchange. A status line from a tool
   (`removed`, `Pairing successful`, `Paired: yes`) is a claim, not a measurement.
2. One symptom can hide several faults. After a fix, check which step fails now, not only whether the symptom is gone.
3. A firmware update on a paired device means the bond is gone on one side: clear it on both sides before pairing again.
4. When the operator has to act, say when and say it in one sentence.
5. Open: a re-pair script in `deploy/acp/robot/`; a kernel newer than 5.15 would remove the race; the autopair service's
   pairing path (no agent) cannot pair a new controller on its own and needs the session above.
