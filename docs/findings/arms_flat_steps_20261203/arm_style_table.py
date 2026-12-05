import sys, glob, numpy as np, joblib
sys.argv=[sys.argv[0]]
exec(open("docs/findings/arms_flat_steps_20261203/flat_gait.py").read().split('if __name__')[0])
AN=[f"{s}_{j}_joint" for s in ("left","right") for j in ("shoulder_pitch","shoulder_roll","shoulder_yaw","elbow","wrist_yaw","wrist_pitch","wrist_roll")]
AI=[NAMES.index(n) for n in AN]
z=np.load("$SCRATCH/ref/arm_style_reference.npz",allow_pickle=True)
L=z["arms_phase"]; spd=z["step_feat_speed_yawrate_dur"][:,0]; lead=z["lead_foot"]
def table(k=32,centres=(0.2,0.3,0.4,0.5,0.6,0.7)):
    T=np.zeros((2,len(centres),41,k,14))
    for f in (0,1):
        idx=np.nonzero(lead==f)[0]
        for b,c in enumerate(centres):
            sel=np.resize(idx[np.argsort(np.abs(spd[idx]-c),kind="stable")[:k]],k); T[f,b]=L[sel].transpose(1,0,2)
    return T
T=table()
def style(qa_seq, wp=0.1, sig=0.5, b=2):  # qa_seq (41,14) over one step phase, lead foot 0 and 1 averaged
    w=np.ones(14); w[[0,7]]=wp; out=[]
    for f in (0,1):
        for p in range(41):
            d2=(w*(qa_seq[p]-T[f,b,p])**2).sum(-1).min(); out.append(np.exp(-d2/sig**2))
    return float(np.mean(out))
# library steps near 0.4 m/s (held-in: a step vs the table includes itself -> use other lead foot's best approximation via leave-one-out-ish: take step from the far half)
near=np.argsort(np.abs(spd-0.4))[40:80]
mean_pose=L[np.abs(spd-0.4)<0.15].mean((0,1))
def robot_pose(run):
    fr=[]
    for f in sorted(glob.glob(f"./eval/out/{run}_routes/ladder/tp/*single_beams*/traj/*.npz"))[:20]:
        q=np.load(f)["qpos"][:,7:]; fr.append(q[:, AI])
    return np.median(np.concatenate(fr),0), np.concatenate(fr)
res={}
for wp,sig in ((0.1,0.5),(1.0,0.5),(1.0,0.25)):
    lib=np.mean([style(L[i],wp,sig) for i in near])
    still=style(np.tile(mean_pose,(41,1)),wp,sig)
    nos=L[near].copy(); nos[:,:,[0,7]]=mean_pose[[0,7]]   # library arms with the pitch swing removed
    noswing=np.mean([style(s,wp,sig) for s in nos])
    row=dict(lib=lib, still_mean=still, lib_no_pitch_swing=noswing)
    for run in ("ft1_031000","fix31_032500"):
        pm,_=robot_pose(run); row[run]=style(np.tile(pm,(41,1)),wp,sig)
    print(f"W_PITCH {wp} SIG {sig}: "+" ".join(f"{k} {v:.3f}" for k,v in row.items()))
for run in ("ft1_031000","fix31_032500"):
    pm,_=robot_pose(run); print(run, "median arm pose", np.round(pm,2))
print("pico mean pose", np.round(mean_pose,2))
