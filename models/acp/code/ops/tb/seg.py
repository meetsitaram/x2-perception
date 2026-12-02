"""ops/tb helper (2026-12-02): split a run's jsonl log (metrics.jsonl, walks.jsonl) into restart segments, so each trainer process is
its own TensorBoard sub-run (as tb_split.sh does for the event files). A restart resumes from a checkpoint, so "it" drops; rows with
it < 0 (harvest / bookkeeping rows) are kept in the current segment but never start one.
  for name, rows in segments(path): ...   name = "seg<k>_from_<first it rounded down to 250>" (= the restart checkpoint; the same name in
metrics.jsonl and walks.jsonl), k counted from 1 in file order."""
import json


def segments(path, keep=None):
    """Yield (name, [row, ...]) per restart segment. keep(row) -> falsy (drop), True (keep) or a smaller dict (keep that); segmentation sees all rows."""
    k, last, name, rows = 0, None, None, []
    for l in open(path, errors="ignore"):
        try:
            r = json.loads(l)
        except Exception:
            continue
        it = r.get("it")
        if isinstance(it, (int, float)) and it >= 0:
            if last is None or it < last:
                if name is not None:
                    yield name, rows
                k += 1; name, rows = "seg%d_from_%06d" % (k, int(it) // 250 * 250), []
            last = it
        if name is not None:
            v = r if keep is None else keep(r)
            if v:
                rows.append(v if isinstance(v, dict) else r)
    if name is not None:
        yield name, rows
