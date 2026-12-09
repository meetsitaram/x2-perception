import sys, numpy as np, pandas as pd
d = sys.argv[1]
tk = pd.read_csv(d+"/tick.csv"); jp = pd.read_csv(d+"/joint_pos.csv"); im = pd.read_csv(d+"/imu.csv")
t = jp.t.values
g = lambda df, c: np.interp(t, df.t.values, df[c].values)
wz, vx, vy = g(tk,"wz"), g(tk,"vx"), g(tk,"vy")
st = np.interp(t, tk.t.values, (tk.state=="WALK").astype(float).values) > 0.5
q = im[["qw","qx","qy","qz"]].values
yaw_imu = np.unwrap(np.arctan2(2*(q[:,0]*q[:,3]+q[:,1]*q[:,2]), 1-2*(q[:,2]**2+q[:,3]**2)))
yaw_imu = np.interp(t, im.t.values, yaw_imu)
wy = jp.waist_yaw_joint.values
print("waist_yaw overall: median %.3f, 5-95%% %.3f..%.3f rad" % (np.median(wy), *np.percentile(wy,[5,95])))
turn = st & (np.abs(wz) > 0.2) & (np.hypot(vx,vy) < 0.1)
# segments
edges = np.flatnonzero(np.diff(np.r_[0, turn.astype(int), 0]))
segs = [(a,b) for a,b in zip(edges[::2], edges[1::2]) if t[b-1]-t[a] > 1.0]
print("in-place turn commands > 1 s: %d" % len(segs))
rows=[]
for a,b in segs:
    s = np.sign(np.median(wz[a:b])); base = np.median(wy[max(0,a-50):a]) if a>50 else wy[a]
    lead = (wy[a:b]-base)*s
    tt = t[a:b]-t[a]
    # imu is on the torso (above the waist): pelvis yaw = torso yaw - waist yaw
    torso = (yaw_imu[a:b]-yaw_imu[a])*s; pelvis = torso - (wy[a:b]-wy[a])*s
    def first(x, thr):
        i = np.flatnonzero(x > thr); return tt[i[0]] if len(i) else np.nan
    kL = jp.left_knee_joint.values[a:b]-jp.left_knee_joint.values[a]; kR = jp.right_knee_joint.values[a:b]-jp.right_knee_joint.values[a]
    tL, tR = first(kL,0.15), first(kR,0.15)
    inner = "L" if s>0 else "R"
    fl = "none" if np.isnan(tL) and np.isnan(tR) else ("L" if (np.nan_to_num(tL,nan=1e9) < np.nan_to_num(tR,nan=1e9)) else "R")
    hy = -(jp.left_hip_yaw_joint.values[a:b]+jp.right_hip_yaw_joint.values[a:b])/2*s; hy = hy-hy[0]
    tf = min(np.nan_to_num(tL,nan=1e9),np.nan_to_num(tR,nan=1e9)); k = tt < min(tf, tt[-1]+1)
    pivot = hy[k].max() if k.any() else np.nan
    rows.append(dict(pivot_before_lift=pivot, t0=t[a], dur=tt[-1], dir="left" if s>0 else "right", wz=np.median(wz[a:b]),
        lead_peak=lead.max(), t_lead10deg=first(lead,0.17), t_pelvis10deg=first(pelvis,0.17), t_first_lift=min(np.nan_to_num(tL,nan=1e9),np.nan_to_num(tR,nan=1e9)),
        first_foot=("inner" if fl==inner else "outer" if fl!="none" else "none"), pelvis_turned=pelvis[-1], torso_turned=torso[-1]))
r = pd.DataFrame(rows); r.loc[r.t_first_lift>1e8,"t_first_lift"]=np.nan
pd.set_option("display.width",250); print(r.round(2).to_string())
print("median pelvis pivot on the hips before the first lift %.2f rad (%.0f deg)" % (r.pivot_before_lift.median(), np.degrees(r.pivot_before_lift.median())))
print("median peak waist lead %.2f rad (%.0f deg); waist reaches 10 deg lead before the pelvis turns 10 deg in %d/%d; before the first foot lift in %d/%d; first foot inner %d / outer %d / none %d" % (
  r.lead_peak.median(), np.degrees(r.lead_peak.median()),
  ((r.t_lead10deg < r.t_pelvis10deg) | (r.t_lead10deg.notna() & r.t_pelvis10deg.isna())).sum(), len(r),
  ((r.t_lead10deg < r.t_first_lift) | (r.t_lead10deg.notna() & r.t_first_lift.isna())).sum(), len(r),
  (r.first_foot=="inner").sum(), (r.first_foot=="outer").sum(), (r.first_foot=="none").sum()))
