import numpy as np, sys, glob, cv2, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
D=np.load(sys.argv[1],allow_pickle=True); W=sys.argv[2]; out=sys.argv[3]
t=D["t"];qt=D["qt"];S=D["S"];ST=D["ST"];P=D["P"];H=D["H"];tg=D["tg"];occ=D["occ"];fl=D["floor"]
dz=S[:,:,2]-S[np.arange(len(qt)),ST,2][:,None]
vxc=np.interp(t,D["tt"],D["vx"])
sp=np.hypot(np.gradient(np.convolve(P[:,0],np.ones(25)/25,"same"),qt),np.gradient(np.convolve(P[:,1],np.ones(25)/25,"same"),qt))
APP=[(184,191,"B3 long 4x4: pushed 0.6 m, lift 0.2 s before contact"),(218,224.5,"B5 long 4x4 (diagonal)"),(283,289,"B8 long 4x4 after 6 s stall at 0.4 m"),(315,321,"B9 long 4x4 after turn-in-place stumble at 314")]
fig,ax=plt.subplots(4,4,figsize=(20,13),sharex="col")
for c,(a,b,lab) in enumerate(APP):
    m=(t>=a)&(t<b); mq=(qt>=a)&(qt<b)
    ax[0,c].plot(t[m],D["beam_x"][m],".",ms=3,label="nearest beam row in planner scan (m ahead of pelvis)"); ax[0,c].set_ylim(-0.15,0.85)
    ax[0,c].plot(t[m],10*D["hmax_ahead"][m],lw=0.8,label="max scan height ahead x10 (m); real beam 0.089 -> 0.89"); ax[0,c].axhline(0.89,color="gray",ls=":")
    ax[0,c].set_title(lab); 
    for f,cl in ((0,"tab:red"),(1,"tab:orange")):
        z=np.where(occ[m,f]>0.5,tg[m,f,2]-fl[m],np.nan); ax[1,c].plot(t[m],100*z,".",ms=3,color=cl,label="planned landing height %s (cm)"%"LR"[f])
        ax[2,c].plot(qt[mq],100*dz[mq,f],color=cl,lw=1,label="sole above stance sole %s (cm, FK)"%"LR"[f])
    ax[1,c].axhline(8.9,color="gray",ls=":"); ax[2,c].axhline(10,color="gray",ls=":"); ax[2,c].axhline(8.9,color="k",ls=":",lw=0.5)
    ax[3,c].plot(qt[mq],sp[mq],label="pelvis speed (leg odometry, m/s)"); ax[3,c].plot(t[m],vxc[m],label="pad vx (x goal length 1.0)"); ax[3,c].set_ylim(0,0.8)
    if c==0:
        for r in range(4): ax[r,c].legend(fontsize=7,loc="upper left")
ax[3,0].set_xlabel("robot monotonic time (s); black box run_20261130_234515")
plt.tight_layout(); plt.savefig(out+"/approaches_timeline.png",dpi=80); plt.close()
# frames: RGB, depth, planner scan at times before contact
fr=pd.read_csv(W+"/waist_colour_frames.csv"); cap=cv2.VideoCapture(W+"/waist_colour.mp4")
dep=[np.load(f) for f in sorted(glob.glob(W+"/depth_*.npz"))]; dt_=np.concatenate([x["t"] for x in dep]); dd=np.concatenate([x["d"] for x in dep])
TS=[186.3,187.9,189.4,220.3,221.8,222.8,280.2,286.3,287.3,314.2,318.7,319.8]
fig,ax=plt.subplots(len(TS),3,figsize=(12,3.0*len(TS)))
xs=-0.8+0.1*np.arange(17)
for r,T in enumerate(TS):
    i=int(np.argmin(abs(fr.t_mono.values-T))); cap.set(cv2.CAP_PROP_POS_FRAMES,int(fr.frame.values[i])); ok,im=cap.read()
    ax[r,0].imshow(im[:,:,::-1]); ax[r,0].set_title("waist RGB t=%.2f"%fr.t_mono.values[i],fontsize=9); ax[r,0].axis("off")
    j=int(np.argmin(abs(dt_-T))); z=dd[j].astype(float); z=z/1000 if z.max()>50 else z
    ax[r,1].imshow(np.where(z>0,z,np.nan),cmap="jet_r",vmin=0.2,vmax=2.0); ax[r,1].set_title("depth into student t=%.2f (m)"%dt_[j],fontsize=9); ax[r,1].axis("off")
    k=np.searchsorted(t,T); 
    im2=ax[r,2].imshow(100*H[k][7:],origin="lower",extent=[0.55,-0.55,-0.15,0.85],cmap="viridis",vmin=-2,vmax=14)
    for f,cl in ((0,"red"),(1,"orange")):
        if occ[k,f]>0.5: ax[r,2].plot(tg[k,f,1],tg[k,f,0],"o",mfc="none",mec=cl,ms=10,mew=2)
    ax[r,2].set_title("planner scan (cm above floor), t=%.2f, o = planned L/R landing"%t[k],fontsize=8); ax[r,2].set_ylabel("x ahead (m)"); plt.colorbar(im2,ax=ax[r,2],shrink=0.8)
plt.tight_layout(); plt.savefig(out+"/frames_rgb_depth_scan.png",dpi=70)
print("depth unit max",dd.max(), "n depth",len(dt_))
