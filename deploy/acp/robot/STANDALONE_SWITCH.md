# PC2: switch from SONIC's venv, pad daemon and face script to this repo's own (for the user to run)

Until this is done the robot runs exactly as before: `config/x2p_paths.sh` keeps SONIC's paths on PC2 while
`~/.x2p_standalone` does not exist. Nothing here was run by an agent. Robot on the gantry or held for every live step.

What changes: the Python env (`/home/run/gear-sonic/venv` -> `/home/run/x2p_venv`), the pad daemon / autopair programs
(SONIC's install -> `third_party/sonic/pc2/`, same code), the systemd unit (`deploy/acp/robot/x2-pad-autopair.service`), the face
script (`interact/x2_face.sh` -> `third_party/sonic/pc2/x2_face.sh`) and the PC1 host file (`gear-sonic/robot_env.env` ->
`config/robot_env.env`; `~/.x2_pc1_host` still wins). SONIC's install stays untouched as the fallback.

## 0. Sync the repo to PC2

As usual (`/home/run/x2-perception`), including `third_party/`, `setup/`, `config/x2p_paths.sh`, `config/robot_env.env.template`.

## 1. Dry-run checklist (nothing live changes)

```bash
cd /home/run/x2-perception
# a) same programs as the installed SONIC ones? (differences in path defaults only are expected; see third_party/sonic/NOTICE)
sha256sum /home/run/gear-sonic/pc2_pad_daemon.py third_party/sonic/pc2/pc2_pad_daemon.py
sha256sum /home/run/gear-sonic/x2_pad_autopair.py third_party/sonic/pc2/x2_pad_autopair.py
sha256sum /home/run/gear-sonic/interact/x2_face.sh third_party/sonic/pc2/x2_face.sh
diff /home/run/gear-sonic/interact/x2_face.sh third_party/sonic/pc2/x2_face.sh   # must be empty or understood (PC3 default host!)
# b) build our venv (pins to SONIC venv's versions; needs the Jetson onnxruntime-gpu wheel: X2P_ORT_WHEEL=... or X2P_JETSON_INDEX=...)
bash setup/pc2_env.sh            # ends with "imports ok ... CUDAExecutionProvider" and writes ~/x2p_venv/.x2p_ok
diff <(grep -iE '^(numpy|pyzmq|pygame|opencv|onnxruntime)' ~/x2p_venv/sonic_venv_freeze.txt) \
     <(~/x2p_venv/bin/python -m pip freeze | grep -iE '^(numpy|pyzmq|pygame|opencv|onnxruntime)')   # expect no difference
# c) PC1 host file
cp config/robot_env.env.template config/robot_env.env && nano config/robot_env.env     # PC1_HOST as in gear-sonic/robot_env.env
# d) what the scripts would use after the switch (prints only)
X2P_STANDALONE=1 bash -c '. config/x2p_paths.sh; echo "$X2P_PY | $X2P_FACE | $X2P_ROBOT_ENV"'
# e) the face script from our copy, by hand (screen goes to the idle face)
X2P_STANDALONE=1 bash -c '. config/x2p_paths.sh; "$X2P_FACE" status; "$X2P_FACE" off'
# f) the pad daemon from our venv in the foreground with a harmless start command (stop SONIC's service first only if the
#    gamepad cannot be shared; Ctrl-C ends it): the ritual should print "START" instead of launching anything
~/x2p_venv/bin/python third_party/sonic/pc2/pc2_pad_daemon.py --start-cmd 'echo START >> /tmp/x2p_pad_dry.log'
```

## 2. Switch

```bash
cd /home/run/x2-perception
sudo cp /etc/systemd/system/x2-pad-autopair.service /home/run/gear-sonic/x2-pad-autopair.service.before_standalone.bak
mkdir -p log
sudo cp deploy/acp/robot/x2-pad-autopair.service /etc/systemd/system/x2-pad-autopair.service
touch ~/.x2p_standalone                       # launch scripts now use ~/x2p_venv, our face script, config/robot_env.env
sudo systemctl daemon-reload && sudo systemctl restart x2-pad-autopair.service
systemctl status x2-pad-autopair.service --no-pager | head -5; tail -5 log/pad_autopair.log
```
Check: gamepad pairs (the log shows the daemon running from `/home/run/x2-perception/third_party/sonic/pc2/`); then a normal
start ritual on the gantry: `log/ritual_fired.log` shows the chain; the black box and depth run as before; `x2perception_stop.sh`
restores the face.

## 3. Roll back (any time)

```bash
rm ~/.x2p_standalone                          # scripts back to SONIC's venv, face script and robot_env.env
sudo cp /home/run/gear-sonic/x2-pad-autopair.service.before_standalone.bak /etc/systemd/system/x2-pad-autopair.service
sudo systemctl daemon-reload && sudo systemctl restart x2-pad-autopair.service
```
SONIC's own unit backups from 2026-11-19 (`x2-pad-autopair.service.sonic.bak`, `.sonic_active.bak`) are unchanged.

- Before switching the face screen to the repo copy: set X2_PC3_HOST in ~/x2-perception/config/robot_env.env (same value as SONIC robot_env.env).
