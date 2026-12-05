"""Unit test: the deploy-sim scene gate refuses any height-field obstacle, dropped source object or lost tilt (user, 2026-11-30:
"I don't want to see that issue again anywhere"). Host python (no docker needed for parts 1-2):

    python3 -m pytest deploy/hiking/sim/test_scene_gate.py -q

1. config/sim_realism.check_scene_file on small MJCF scenes: a raster-only 15 cm step -> refused; the same step inside a box ->
   passes; objects.json with an object whose geom is missing / has lost its tilt -> refused; SIM_REALISM_OVERRIDE="solid_obstacles=off"
   -> passes (printed in red, recorded).
2. make_scene.py itself (in the gr00t-x2sim container, as run_sim.sh builds; skipped when docker or the image is missing): the
   scene test_raster_step must exit non-zero and leave scene.xml.REFUSED; with the override it builds.
"""
import json
import os
import pathlib
import shutil
import subprocess
import sys

import numpy as np
import pytest

REPO = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "config"))
import sim_realism as SR  # noqa: E402

STEP_XML = """<mujoco><default><geom solref="0.01 1" priority="1" conaffinity="3"/></default><asset><hfield name="h" nrow="{n}" ncol="{n}" size="1 1 0.15 0.05" file="{f}"/></asset>
<worldbody><geom name="terrain" type="hfield" hfield="h"/>{extra}</worldbody></mujoco>"""


def _scene(tmp, extra="", objects=None):
    n = 101
    z = np.zeros((n, n), np.float32); z[:, 50:] = 1.0            # rows = y, cols = x: a 15 cm step at x = 0
    f = tmp / "h.bin"
    with open(f, "wb") as fh:
        np.array([n, n], np.int32).tofile(fh); z.tofile(fh)
    (tmp / "scene.xml").write_text(STEP_XML.format(n=n, f=f, extra=extra))
    if objects is not None:
        (tmp / "objects.json").write_text(json.dumps(objects))
    return tmp / "scene.xml"


BOX = '<geom name="riser" type="box" size="0.1 1.1 0.1" pos="0.06 0 0.07" quat="{q}"/>'


def test_raster_step_refused(tmp_path, monkeypatch):
    monkeypatch.delenv("SIM_REALISM_OVERRIDE", raising=False)
    with pytest.raises(SR.RealismError, match="height-field steps"):
        SR.check_scene_file(_scene(tmp_path))


def test_step_inside_box_passes(tmp_path, monkeypatch):
    monkeypatch.delenv("SIM_REALISM_OVERRIDE", raising=False)
    assert SR.check_scene_file(_scene(tmp_path, BOX.format(q="1 0 0 0"))) == 0


def test_dropped_object_refused(tmp_path, monkeypatch):
    monkeypatch.delenv("SIM_REALISM_OVERRIDE", raising=False)
    objs = {"t0:b1": dict(family="stairs", label="stair_step", geoms={"riser": [1, 0, 0, 0]}),
            "t0:b2": dict(family="stairs", label="rail", geoms={"wall_7": [1, 0, 0, 0]})}     # wall_7 is not in the scene
    with pytest.raises(SR.RealismError, match="without collision geometry"):
        SR.check_scene_file(_scene(tmp_path, BOX.format(q="1 0 0 0"), objs))


def test_lost_tilt_refused(tmp_path, monkeypatch):
    monkeypatch.delenv("SIM_REALISM_OVERRIDE", raising=False)
    q = [0.9961947, 0.0, 0.0871557, 0.0]                         # the source part is pitched 10 deg; the scene has it level
    objs = {"t0:b1": dict(family="wedges", label="rail_fence", geoms={"riser": q})}
    with pytest.raises(SR.RealismError, match="rotation lost"):
        SR.check_scene_file(_scene(tmp_path, BOX.format(q="1 0 0 0"), objs))
    objs["t0:b1"]["geoms"]["riser"] = q                          # stored with its tilt: passes
    (tmp_path / "objects.json").write_text(json.dumps(objs))
    (tmp_path / "scene.xml").write_text((tmp_path / "scene.xml").read_text().replace('quat="1 0 0 0"', 'quat="%s"' % " ".join(map(str, q))))
    assert SR.check_scene_file(tmp_path / "scene.xml") == 0


def test_override_passes_and_is_recorded(tmp_path, monkeypatch):
    monkeypatch.setenv("SIM_REALISM_OVERRIDE", "solid_obstacles=off")
    rec = tmp_path / "realism.txt"
    assert SR.check_scene_file(_scene(tmp_path), record=str(rec)) > 0
    assert '"overridden": true' in rec.read_text()


def _docker_ok():
    if not shutil.which("docker"):
        return False
    r = subprocess.run(["docker", "image", "inspect", "gr00t-x2sim:latest"], capture_output=True)
    return r.returncode == 0


@pytest.mark.skipif(not _docker_ok(), reason="needs docker and the gr00t-x2sim image (run_sim.sh's builder)")
def test_make_scene_refuses_raster_step():
    out = pathlib.Path.home() / ".cache" / "x2_scene_gate_test"
    shutil.rmtree(out, ignore_errors=True); out.mkdir(parents=True)
    own = pathlib.Path(__file__).resolve().parents[3] / "third_party/x2_robot_description"   # config/x2p_paths.py order
    rd = pathlib.Path(os.environ.get("PA_ROBOT_DIR") or (own if (own / "mjcf/x2_ultra.xml").exists() else
                      pathlib.Path(os.environ.get("GWBC", pathlib.Path.home() / "Projects" / "gwbc-x2")) / "gear_sonic/data/assets/robot_description"))
    base = ["docker", "run", "--rm", "-u", "%d:%d" % (os.getuid(), os.getgid()), "-e", "HOME=/tmp", "-v", "%s:%s" % (pathlib.Path.home(), pathlib.Path.home()),
            "-e", "PA_ROBOT_DIR=%s" % rd]
    cmd = ["gr00t-x2sim:latest", "python3", str(REPO / "deploy/hiking/sim/make_scene.py"), "--scene", "test_raster_step", "--out", str(out / "a")]
    r = subprocess.run(base + cmd, capture_output=True, text=True)
    assert r.returncode != 0, r.stdout[-500:]
    assert "refused" in r.stderr and (out / "a" / "scene.xml.REFUSED").exists() and not (out / "a" / "scene.xml").exists()
    cmd[-1] = str(out / "b")
    r = subprocess.run(base + ["-e", "SIM_REALISM_OVERRIDE=solid_obstacles=off"] + cmd, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-800:]
    assert (out / "b" / "scene.xml").exists()
    shutil.rmtree(out, ignore_errors=True)
