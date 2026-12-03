"""gait2_1gpu parity manifest (2026-12-03). sha256 of everything the live fix31 / fix31ol run reads, grouped:
code (relative to the code folder), tools, ckpt, data (cfg + every file it points to), flags, env (python / packages / driver).
Usage: python3 make_manifest.py OUT_DIR [CODE_DIR] [CFG]   -> OUT_DIR/PARITY_MANIFEST.sha256, PARITY_SUMMARY.txt, pip_freeze_acp.txt
Lines: '<sha256>  <group>  <path>'; code paths are relative so another copy (another node) can be checked with check_manifest.py."""
import hashlib
import json
import os
import subprocess
import sys

B = "/mnt/filesystem-g4/tracks/acp"
R = B + "/runs"
out = sys.argv[1]
CODE = sys.argv[2] if len(sys.argv) > 2 else R + "/fix31_1gpu/code"
CFG = sys.argv[3] if len(sys.argv) > 3 else R + "/finetune_ft1/cfg/ft_s3_df.json"
rows = []


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def add(group, path, rel=None):
    if os.path.isdir(path):
        for d, ds, fs in os.walk(path):
            ds[:] = sorted(x for x in ds if x != "__pycache__")
            for f in sorted(fs):
                if f.endswith(".pyc"):
                    continue
                p = os.path.join(d, f)
                add(group, p, os.path.relpath(p, rel) if rel else None)
        return
    if not os.path.exists(path):
        rows.append(("MISSING", group, rel or path)); return
    rows.append((sha(path), group, rel or path))


# code + tools
add("code", CODE, CODE)
add("tools", "/mnt/filesystem-g4/tools/simcheck")
# checkpoints and start state (run.sh: BK, --init, approach_state.json; anchor if a flags file names one)
add("ckpt", B + "/backups/s3_ft1_20261201/ckpt/ckpt_031000.pt")
add("ckpt", R + "/finetune_ft1/init_ckpt_023000.pt")
add("ckpt", R + "/s3_ft1/approach_state.json")
# flags (parity flags = the overlift restart's) and run scripts
for f in ("flags_fix31_ring.env", "flags_fix31_ring_ol.env", "run.sh"):
    add("flags", R + "/fix31ol_1gpu/" + f)
add("flags", R + "/fix31_1gpu/flags_used.txt")
# data: cfg and everything it points to
c = json.load(open(CFG))
d = c["dir"]
J = lambda p: p if os.path.isabs(p) else os.path.join(d, p)
add("data", CFG)
seen = set()
for k in ("hmap", "hmap_phys"):
    if c.get(k):
        seen.add(J(c[k]))
for k in ("armfix", "props_goal_tiles"):
    if c.get(k):
        seen.add(J(c[k]))
if c.get("goal_tiles"):
    seen.add(J(c["goal_tiles"]["file"]))
for s in c["sets"]:
    seen.add(J(s["pkl"]))
    if s.get("props"):
        seen.add(J(s["props"]))
        seen.add(s.get("manifest") or os.path.join(os.path.dirname(J(s["props"])), "manifest.json"))
seen.add(B + "/data/harvested-motions/release_20261130/arm_style_reference.npz")   # next_terms ARM_DATA_DIRS (arm_style library)
for p in sorted(seen):
    if p.endswith("manifest.json") and not os.path.exists(p):
        continue                                     # optional beside props
    add("data", p)
# environment
py = os.path.expanduser("~/acp_env/bin/python")
fr = subprocess.run([py, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
open(os.path.join(out, "pip_freeze_acp.txt"), "w").write(fr)
rows.append((hashlib.sha256(fr.encode()).hexdigest(), "env", "pip_freeze"))
v = subprocess.run([py, "-c", "import sys, torch, mujoco; print(sys.version.split()[0], torch.__version__, torch.version.cuda, mujoco.__version__)"],
                   capture_output=True, text=True).stdout.strip()
drv = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
with open(os.path.join(out, "PARITY_MANIFEST.sha256"), "w") as f:
    for h, g, p in rows:
        f.write(f"{h}  {g}  {p}\n")
grp = {}
for h, g, p in rows:
    grp.setdefault(g, []).append(h + p)
with open(os.path.join(out, "PARITY_SUMMARY.txt"), "w") as f:
    f.write(f"code dir {CODE}\ncfg {CFG}\npython torch cuda mujoco: {v}\ngpu driver: {drv}\n")
    for g, l in grp.items():
        f.write(f"{g}: {len(l)} files, tree {hashlib.sha256(''.join(l).encode()).hexdigest()[:16]}\n")
    f.write(f"missing: {sum(1 for r in rows if r[0] == 'MISSING')}\n")
print(open(os.path.join(out, "PARITY_SUMMARY.txt")).read())
