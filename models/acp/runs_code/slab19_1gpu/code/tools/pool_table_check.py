"""Direct count of archive changes over one rotation, from the saved tables (2026-12-01): the archive as the run loaded it (the copied
rank file re-loaded with the run's switches) vs the file saved after the merge. Compare with the run's [pool-rot] line / pool/rot_*.
CPU only; run with the test's flags in the environment (ACP_POOL_ARCH_K, ACP_POOL_NEWEST, ACP_POOL_REBAL, ACP_POOL_ADMIT, ...).

    python tools/pool_table_check.py BEFORE_rank0.pt AFTER_rank0.pt
"""
import os
import shutil
import sys
import tempfile

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from acp import pool as POOL  # noqa: E402


def table(path):
    ck = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    meta = ck.get("meta") or {}
    out = {}
    for k, ents in ck["table"].items():
        ms = meta.get(k) or [None] * len(ents)
        out[int(k)] = [(float(e[0]), int(e[2]), int(e[3]), (m or {}).get("born", -1), bool((m or {}).get("nw", False))) for e, m in zip(ents, ms)]
    return out, int(ck["data"]["clip"].shape[0])


def main():
    before, after = sys.argv[1], sys.argv[2]
    d = tempfile.mkdtemp()
    shutil.copy(before, os.path.join(d, "rank0.pt"))                      # (copy: load reads a directory)
    a = POOL.RouteArchive(d, 0, 1, torch.zeros(200000, dtype=torch.long), torch.device("cpu"))
    a.load()
    b_tab = {k: [(float(e[0]), int(e[2]), int(e[3]), e[4]["born"], bool(e[4].get("nw"))) for e in v] for k, v in a.table.items()}
    shutil.rmtree(d)
    a_tab, a_n = table(after)
    key = lambda e: (e[0], e[2], e[3])                                    # key, length, born: identifies a walk across the files
    bw = {(k, key(e)) for k, v in b_tab.items() for e in v}
    aw = {(k, key(e)) for k, v in a_tab.items() for e in v}
    new = aw - bw; gone = bw - aw
    born_new = [e for k, v in a_tab.items() for e in v if (k, key(e)) in new]
    print(dict(loaded_walks=len(bw), loaded_routes=len(b_tab), after_walks=len(aw), after_routes=len(a_tab), after_samples=a_n,
               new_entries=len(new), removed_entries=len(gone), new_newest_slots=sum(1 for e in born_new if e[4]),
               new_in_routes_already_held=sum(1 for (k, _) in new if k in b_tab), new_routes=len(set(a_tab) - set(b_tab)),
               legacy_left=sum(1 for v in a_tab.values() for e in v if e[3] < 0)))


if __name__ == "__main__":
    main()
