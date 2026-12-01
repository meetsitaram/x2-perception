"""Full-rate recording of 4x4 crossings on the square-on solid 8.9 cm 4x4 (card_4x4's acp_log_sq), perfect maps, no student
(2026-11-30; user: plots to verify the swing, "keep all the data so later questions need no re-run").

    python3 models/acp/swing_rec.py <pair dir> <raw dir> <pair name> [walks=10]
Per walk <raw>/<pair>_w<k>.npz, at every physics step (400 Hz), BEAM FRAME (x along the walk from the beam centre, y along the beam, z up):
  t; toe, heel, ankle (T, 2, 3) positions and their velocities toe_v, heel_v, ankle_v (feet: left, right; toe / heel = front- / back-most
  sole point on the sole centre line, ankle = ankle-roll link origin); force (T, 2, 3) summed terrain contact force on each foot;
  contact_floor / contact_face / contact_top (T, 2) bool (the foot touches the floor / a vertical beam face / the beam top);
  qpos (T, nq), qvel (T, nv), ctrl (T, nu) (joint positions, velocities and the position targets sent to the actuators; joint names in
  joint_names / actuator_names), pelvis (T, 7) pose and pelvis_v (T, 6);
  at each policy step: plan_t, plan_targets (P, 9, 3) the planner's contact targets in the body-yaw frame, plan_occ (P, 9);
  from the eval record (50 Hz): cmd_t, cmd (commanded velocity / goal), wp (waypoint index);
  events: the eval's contact events for this walk (events.csv rows as JSON: strikes = foot_side, grazes / scuffs, edge landings,
  with pelvis_dv / dtilt = the trip measure); seed, outcome (results.json row as JSON).
Plus <raw>/index_<pair>.json: walk, seed, outcome. Merge with merge_index.py.
"""
import csv, json, os, pathlib, sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "eval")); sys.path.insert(0, str(HERE))
os.environ.setdefault("ACPD_MODE", "truth")
import numpy as np  # noqa: E402
import mujoco  # noqa: E402
import card_4x4  # noqa: E402,F401  (registers acp_log_sq)
import ladder as L  # noqa: E402
import harness as Hn  # noqa: E402

BX = -1.2                        # beam centre x in the world (square-on course: beam along y, walk along +x)
REC = dict(trial=None, buf=None, seed=None)
_step = mujoco.mj_step
_f6 = np.zeros(6)


def _rec_step(m, d, *a, **k):
    _step(m, d, *a, **k)
    tr, b = REC["trial"], REC["buf"]
    if tr is None or b is None:
        return
    if "toe_l" not in REC:
        sp = tr.sole_pts
        REC["toe_l"] = sp[np.argmax(sp[:, 0] - 10 * np.abs(sp[:, 1]))]; REC["heel_l"] = sp[np.argmin(sp[:, 0] + 10 * np.abs(sp[:, 1]))]
        fb = list(tr.x.foot_ids)
        REC["foot_geoms"] = [set(g for g in range(m.ngeom) if m.geom_bodyid[g] == f) for f in fb]
        REC["robot_root"] = m.body_rootid[fb[0]]
    pts = []
    for fb in tr.x.foot_ids:
        R = d.xmat[fb].reshape(3, 3); p = d.xpos[fb]
        pts.append([p + R @ REC["toe_l"], p + R @ REC["heel_l"], p.copy()])
    pts = np.array(pts); pts[..., 0] -= BX                      # beam frame
    force = np.zeros((2, 3)); cfl = np.zeros(2, bool); cfa = np.zeros(2, bool); cto = np.zeros(2, bool)
    for i in range(d.ncon):
        c = d.contact[i]
        for j, gs in enumerate(REC["foot_geoms"]):
            if c.geom1 in gs or c.geom2 in gs:
                other = c.geom2 if c.geom1 in gs else c.geom1
                if m.body_rootid[m.geom_bodyid[other]] == REC["robot_root"]:
                    continue
                mujoco.mj_contactForce(m, d, i, _f6)
                fw = c.frame.reshape(3, 3).T @ _f6[:3] * (1.0 if c.geom1 in gs else -1.0)
                force[j] += fw
                n = c.frame[:3]
                is_beam = m.geom_type[other] == mujoco.mjtGeom.mjGEOM_BOX and abs(float(m.geom_size[other][2]) - 0.0445) < 0.005
                if not is_beam:
                    cfl[j] = True
                elif abs(n[2]) > 0.7:
                    cto[j] = True
                else:
                    cfa[j] = True
    ad = tr.adapter; last = getattr(getattr(ad, "contacts", None), "last", None)
    if last is not None and (not b["plan_t"] or id(last) != b["_last_id"]):
        b["_last_id"] = id(last); b["plan_t"].append(float(d.time))
        b["plan_targets"].append(np.asarray(last.get("targets", np.zeros((9, 3))), np.float32).reshape(9, 3))
        b["plan_occ"].append(np.asarray(last.get("occupancy", np.zeros(9)), np.float32).reshape(-1)[:9])
    b["t"].append(float(d.time)); b["pts"].append(pts.astype(np.float32)); b["force"].append(force.astype(np.float32))
    b["cfl"].append(cfl); b["cfa"].append(cfa); b["cto"].append(cto)
    b["qpos"].append(d.qpos.astype(np.float32).copy()); b["qvel"].append(d.qvel.astype(np.float32).copy()); b["ctrl"].append(d.ctrl.astype(np.float32).copy())


mujoco.mj_step = _rec_step
_reset, _run = Hn.Trial.reset, Hn.Trial.run


def reset(self, seed, protocol):
    r = _reset(self, seed, protocol)
    REC.update(trial=self, seed=seed, buf=dict(t=[], pts=[], force=[], cfl=[], cfa=[], cto=[], qpos=[], qvel=[], ctrl=[], plan_t=[], plan_targets=[], plan_occ=[], _last_id=None))
    return r


def run(self, seed, *a, **k):
    res = _run(self, seed, *a, **k)
    b = REC["buf"]
    if b and b["t"]:
        REC.setdefault("walks", []).append((seed, b, dict(self.rec)))
    REC["buf"] = None
    return res


Hn.Trial.reset, Hn.Trial.run = reset, run

if __name__ == "__main__":
    pair, raw, name = sys.argv[1], pathlib.Path(sys.argv[2]), sys.argv[3]
    walks = int(sys.argv[4]) if len(sys.argv) > 4 else 10
    os.environ["ACP_HANDOVER_DIR"] = pair
    raw.mkdir(parents=True, exist_ok=True); work = raw / ("_ladder_" + name)
    L.run("acp_depth:ACPDepth", None, 20, ["acp_log_sq"], walks, work, "nominal", "swing recording, perfect maps, no student")
    td = work / L.STEP_DIR[20] / "acp_log_sq"
    results = {str(r["seed"]): r for r in json.load(open(td / "results.json"))}
    events = list(csv.DictReader(open(td / "events.csv")))
    m = REC["trial"].x.model
    jn = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, i) or "" for i in range(m.njnt)]
    an = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or "" for i in range(m.nu)]
    index = []
    for k_, (seed, b, rec) in enumerate(REC.get("walks", [])):
        t = np.array(b["t"]); pts = np.array(b["pts"]); dt = np.gradient(t)[:, None, None, None]
        vel = np.gradient(pts, axis=0) / dt
        qpos = np.array(b["qpos"]); qvel = np.array(b["qvel"])
        out = raw / ("%s_w%d.npz" % (name, k_))
        np.savez_compressed(out, t=t, toe=pts[:, :, 0], heel=pts[:, :, 1], ankle=pts[:, :, 2], toe_v=vel[:, :, 0].astype(np.float32),
                            heel_v=vel[:, :, 1].astype(np.float32), ankle_v=vel[:, :, 2].astype(np.float32), force=np.array(b["force"]),
                            contact_floor=np.array(b["cfl"]), contact_face=np.array(b["cfa"]), contact_top=np.array(b["cto"]),
                            qpos=qpos, qvel=qvel, ctrl=np.array(b["ctrl"]), pelvis=np.c_[qpos[:, :1] - BX, qpos[:, 1:7]], pelvis_v=qvel[:, :6],
                            joint_names=np.array(jn), actuator_names=np.array(an),
                            plan_t=np.array(b["plan_t"]), plan_targets=np.array(b["plan_targets"]), plan_occ=np.array(b["plan_occ"]),
                            cmd_t=np.array(rec.get("t", [])), cmd=np.array(rec.get("cmd", [])), wp=np.array(rec.get("wp", [])),
                            events=json.dumps([e for e in events if e["seed"] == str(seed)]), seed=seed,
                            outcome=json.dumps(results.get(str(seed), {})), beam_x_world=BX, beam_half_width=0.0445, beam_top=0.089)
        r_ = results.get(str(seed), {})
        index.append(dict(pair=name, walk=k_, file=out.name, seed=seed, success=r_.get("success"), clean=r_.get("clean"), reason=r_.get("reason")))
    json.dump(index, open(raw / ("index_%s.json" % name), "w"), indent=1)
