"""Check files against PARITY_MANIFEST.sha256. Usage: python3 check_manifest.py MANIFEST [--code CODE_DIR] [--groups code,data,...]
[--allow-code-diff FILE ...]. Code lines are checked under CODE_DIR (relative paths). Prints mismatches; exit 1 on any."""
import hashlib
import os
import sys

a = sys.argv[1:]
man = a[0]
code = a[a.index("--code") + 1] if "--code" in a else None
groups = set(a[a.index("--groups") + 1].split(",")) if "--groups" in a else None
allow = set(a[a.index("--allow-code-diff") + 1:]) if "--allow-code-diff" in a else set()


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


bad = ok = 0
for ln in open(man):
    h, g, p = ln.rstrip("\n").split("  ", 2)
    if g == "env" or (groups and g not in groups):
        continue
    q = os.path.join(code, p) if g == "code" and code else p
    if g == "code" and p in allow:
        continue
    got = sha(q) if os.path.isfile(q) else "MISSING"
    if got != h:
        bad += 1; print("DIFF", g, p, got[:12], "want", h[:12])
    else:
        ok += 1
print(f"checked {ok + bad}: ok {ok}, differ {bad}")
sys.exit(1 if bad else 0)
