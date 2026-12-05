"""Gate item 4 (2026-11-30, user: solid objects everywhere - training, eval, deploy simulation): the desktop eval of ACP pairs must
refuse unaudited geometry.

    python3 -m pytest models/acp/zone_eval_gate_test.py -q      (the zone_eval tests need the X2 model: PA_ROBOT_DIR or ~/Projects/gwbc-x2)

1. zone_eval.gate_course: a rebuilt course with height-field obstacles (PHYS_FLOOR=heightfield) ends the run with exit 3; the solid
   physics passes (0 uncovered faces).
2. pull_eval_s3v5.sh: config/sim_realism.py check eval_harness passes (the script's start gate); its refused() helper marks a pair
   REFUSED on exit 3 or a refusal in the log, and leaves a clean step alone.
"""
import os
import pathlib
import re
import subprocess
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "eval")); sys.path.insert(0, str(REPO / "config")); sys.path.insert(0, str(HERE))
os.environ.setdefault("PA_ROBOT_DIR", (lambda o: str(o) if (o / "mjcf/x2_ultra.xml").exists() else str(pathlib.Path.home() / "Projects/gwbc-x2/gear_sonic/data/assets/robot_description"))(REPO / "third_party/x2_robot_description"))   # config/x2p_paths.py order
HAVE_ROBOT = (pathlib.Path(os.environ["PA_ROBOT_DIR"]) / "mjcf" / "x2_ultra.xml").exists()


@pytest.mark.skipif(not HAVE_ROBOT, reason="needs the X2 MJCF (PA_ROBOT_DIR)")
@pytest.mark.parametrize("mode,refused", [("solid_prims", False), ("heightfield", True)])
def test_zone_eval_gate(mode, refused, monkeypatch, tmp_path):
    import test_solid_gate as TS
    import solid_course as S
    import x2 as X
    import harness
    import zone_eval as ZE
    monkeypatch.setenv("PHYS_FLOOR", mode)
    monkeypatch.delenv("SIM_REALISM_OVERRIDE", raising=False)
    S.CACHE = tmp_path / "solid_cache"
    c = TS._stairs_course()
    m = X.build(c).model
    harness._SOLID_OK.clear()
    rec = str(tmp_path / "zone.json.realism.txt")
    if refused:
        with pytest.raises(SystemExit) as e:
            ZE.gate_course(m, c, rec)
        assert e.value.code == 3
    else:
        assert ZE.gate_course(m, c, rec) == 0


def test_start_gate_cli():
    r = subprocess.run([sys.executable, str(REPO / "config" / "sim_realism.py"), "check", "eval_harness"], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr


def _refused_fn():
    src = (HERE / "pull_eval_s3v5.sh").read_text()
    m = re.search(r"^refused\(\) \{.*\}$", src, re.M)
    assert m, "pull_eval_s3v5.sh has no refused() helper"
    assert re.search(r"config/sim_realism.py check eval_harness \|\|", src), "no start gate"
    for step in ("apparatus", "routes", "zone_eval"):
        assert re.search(r"refused \$\? %s " % step, src), "step %s not gated" % step
    assert "[ -f $D/REFUSED ] && continue" in src
    return m.group(0)


@pytest.mark.parametrize("rc,log,expect", [(3, "", True), (1, "sim realism refused: course x", True), (0, "zone_eval refused: y", True),
                                           (0, "ok", False), (1, "Traceback", False)])
def test_pull_eval_refused(rc, log, expect, tmp_path):
    fn = _refused_fn()
    (tmp_path / "step.log").write_text(log)
    sh = f"{fn}\nD={tmp_path}; it=000123; OUT={tmp_path}/out.md\nrefused {rc} label {tmp_path}/step.log && echo REF || echo NO\n"
    r = subprocess.run(["bash", "-c", sh], capture_output=True, text=True)
    assert r.stdout.strip() == ("REF" if expect else "NO"), r.stdout + r.stderr
    assert (tmp_path / "REFUSED").exists() == expect
    if expect:
        assert "REFUSED by the sim realism gate" in (tmp_path / "out.md").read_text()
