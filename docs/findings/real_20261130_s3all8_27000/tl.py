import numpy as np, sys
D=np.load(sys.argv[1],allow_pickle=True); t=D["t"]; qt=D["qt"]; P=D["P"]; S=D["S"]; ST=D["ST"]
walk=np.interp(t, D["tt"], (D["state"]=="WALK").astype(float))>0.5
vxc=np.interp(t, D["tt"], D["vx"])
px=np.interp(t,qt,P[:,0]); py=np.interp(t,qt,P[:,1])
dz=S[:,:,2]-S[np.arange(len(qt)),ST,2][:,None]     # each sole above the stance sole
dzi=np.stack([np.interp(t,qt,dz[:,f]) for f in (0,1)],1)
fl=D["floor"]; tg=D["tg"]; tz=tg[:,:2,2]-fl[:,None]
# segments of walking
i=0;segs=[]
while i<len(t):
    if walk[i]:
        j=i
        while j<len(t) and walk[j]: j+=1
        segs.append((i,j)); i=j
    else: i+=1
print("t     walk vxcmd  spd  beam_x hmax | tgL x,z  tgR x,z | soleL soleR (max in 0.5s)")
for a,b in segs:
    for k in range(a,b,25):
        e=min(k+25,b); sp=np.hypot(px[min(k+50,b-1)]-px[k],py[min(k+50,b-1)]-py[k])/max(t[min(k+50,b-1)]-t[k],1e-3)
        print("%6.1f %d %5.2f %5.2f %6.2f %5.3f | %5.2f %5.3f %5.2f %5.3f | %5.3f %5.3f"%(t[k],walk[k],vxc[k],sp,np.nanmin(D["beam_x"][k:e]) if np.isfinite(D["beam_x"][k:e]).any() else np.nan,D["hmax_ahead"][k:e].max(),tg[k,0,0],tz[k,0],tg[k,1,0],tz[k,1],dzi[k:e,0].max(),dzi[k:e,1].max()))
    print("---")
