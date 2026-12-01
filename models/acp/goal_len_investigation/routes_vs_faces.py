"""Where the stage-3 goal routes put waypoints / stations relative to 4x4 faces (training data goal_tiles_v5 + hmap_ext_v5_40mm).
Training goal length = 1.0 except within GOAL_R3 = 0.2 m of the current waypoint; pass-through waypoints advance on entering that
disc, stations after 1 s inside it. So a sustained short goal happens only while arriving at a station."""
import json, collections
import numpy as np
gt = json.load(open('/home/stickbot/acp_local/data/goals/goal_tiles_v5.json'))
z = np.load('/home/stickbot/acp_local/data/clips/hmap_ext_v5_40mm.npz'); G, x0, y0, res = z['grid'], float(z['x0']), float(z['y0']), float(z['res'])
def h(x, y):
    i = np.clip(np.round((x - x0) / res).astype(int), 0, G.shape[1] - 1); j = np.clip(np.round((y - y0) / res).astype(int), 0, G.shape[0] - 1)
    return G[j, i]
# raster orientation check: try both [j,i] and [i,j] by median height on routes; choose the one with plausible floors
fams = ['ext_single_beams', 'ext_beam_fields', 'ext_beam_pile', 'ext_log_corridors', 'logs']
out = {}
for f in fams:
    T = [t for t in gt['tiles'] if t['family'] == f]
    near_station, near_pass, n_station, n_pass, faces_total, faces_with_station_before = 0, 0, 0, 0, 0, 0
    dist_station = []
    for t in T:
        pts = [t['spawn'][:2]] + [w[:2] for w in t['route']]
        stations = [i + 1 for i, w in enumerate(t['route']) if w[4] > 0.5]
        # sample the path
        S, P = [0.0], [np.array(pts[0], float)]
        seg_idx = []
        for k in range(1, len(pts)):
            a, b = np.array(pts[k - 1], float), np.array(pts[k], float); L = np.linalg.norm(b - a)
            n = max(int(L / 0.01), 1)
            for s in range(1, n + 1):
                P.append(a + (b - a) * s / n); S.append(S[-1] + L / n)
            seg_idx.append(len(S) - 1)          # sample index of waypoint k
        P, S = np.array(P), np.array(S); H = h(P[:, 0], P[:, 1])
        # rising faces: height up by >= 4 cm within 8 cm of path, from a local floor
        faces = []
        for i in range(8, len(H)):
            if H[i] - H[i - 8] >= 0.04 and H[i] - H[i - 8] <= 0.30 and (not faces or S[i] - faces[-1] > 0.3):
                faces.append(S[i - 4])
        faces_total += len(faces)
        for k, si in enumerate(seg_idx):
            wpt_s = S[si]; is_st = (k + 1) in stations
            ahead = [fs - wpt_s for fs in faces if fs >= wpt_s - 0.05]
            d = min(ahead) if ahead else 99.0
            if is_st:
                n_station += 1; dist_station.append(d)
                if d < 0.5: near_station += 1
            else:
                n_pass += 1
                if d < 0.5: near_pass += 1
        for fs in faces:
            before = [S[si] for k, si in enumerate(seg_idx) if (k + 1) in stations and 0 <= fs - S[si] < 0.5]
            faces_with_station_before += bool(before)
    ds = np.array(dist_station); ds = ds[ds < 50]
    out[f] = dict(tiles=len(T), faces=faces_total, stations=n_station, stations_within_0p5m_before_a_face=near_station,
                  pass_wpts=n_pass, pass_within_0p5m_before_a_face=near_pass, faces_with_a_station_0_0p5m_before=faces_with_station_before,
                  station_to_next_face_median_m=round(float(np.median(ds)), 2) if len(ds) else None)
    print(f, out[f])
json.dump(out, open('models/acp/goal_len_investigation/routes_vs_faces.json', 'w'), indent=1)
