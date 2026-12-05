import joblib, numpy as np, sys
sys.argv=[sys.argv[0]]
exec(open("docs/findings/arms_flat_steps_20261203/flat_gait.py").read().split('if __name__')[0])
hp={s:NAMES.index(f"{s}_hip_pitch_joint") for s in ("left","right")}; spi={s:NAMES.index(f"{s}_shoulder_pitch_joint") for s in ("left","right")}
for f in ("pico1128_cross_flat","x2_loco_flat_train_hold"):
    d=joblib.load(f"$SCRATCH/ref/{f}.pkl")
    X=[];Y=[]
    for k,c in d.items():
        if f.startswith("x2_loco") and "walk" not in k: continue
        q=np.asarray(c["dof"])
        for s,o in (("left","right"),("right","left")):
            x=q[:,hp[o]]-q[:,hp[o]].mean(); y=q[:,spi[s]]-q[:,spi[s]].mean(); X.append(x); Y.append(y)
    X=np.concatenate(X); Y=np.concatenate(Y); k=(X@Y)/(X@X); r=np.corrcoef(X,Y)[0,1]
    print(f, "K=%.2f corr=%.2f sd_sp=%.3f sd_hip=%.3f"%(k,r,Y.std(),X.std()))
