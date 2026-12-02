"""find the run-flag lines that make a unit test fail (tests assume default flags). usage: python bisect_flags.py <flags file> <module>"""
import os, subprocess, sys
R = "/mnt/filesystem-g4/tracks/acp/runs/smpf_1gpu"
kv = {}
for l in open(sys.argv[1]):
    l = l.strip()
    if not l or l.startswith("#"):
        continue
    for tok in l.split():
        if "=" in tok and tok.split("=")[0].startswith(("ACP_", "X2_")):
            k, v = tok.split("=", 1); kv[k] = v
kv.pop("ACP_GOAL_FAM_W", None)
def fails(keys):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("ACP_", "X2_"))}
    env.update({k: kv[k] for k in keys}); env.update(PYTHONPATH="/mnt/filesystem-g4/tools:" + R + "/code", CUDA_VISIBLE_DEVICES="")
    r = subprocess.run(["nice", "-n", "10", os.path.expanduser("~/acp_env/bin/python"), "-m", "acp." + sys.argv[2]], cwd=R + "/code", env=env, capture_output=True, text=True)
    return r.returncode != 0
keys = list(kv)
assert fails(keys), "does not fail with all flags"
assert not fails([]), "fails with no flags"
culprits = []
def rec(ks, base):
    if len(ks) == 1:
        culprits.append(ks[0]); return
    h = len(ks) // 2
    a, b = ks[:h], ks[h:]
    fa, fb = fails(base + a), fails(base + b)
    if fa: rec(a, base)
    if fb: rec(b, base)
    if not fa and not fb:
        culprits.append("combo:" + ",".join(ks))
rec(keys, [])
print(sys.argv[2], "culprits:", ["%s=%s" % (c, kv.get(c, "")) for c in culprits])
