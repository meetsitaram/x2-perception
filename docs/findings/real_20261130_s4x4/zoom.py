import numpy as np, sys
D=np.load(sys.argv[1],allow_pickle=True); a,b,dt=float(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4])
t=D["t"];qt=D["qt"];S=D["S"];ST=D["ST"];P=D["P"];H=D["H"];tg=D["tg"];occ=D["occ"];fl=D["floor"]
dz=S[:,:,2]-S[np.arange(len(qt)),ST,2][:,None]
print(" t     | centre profile x=-0.1..0.8 (cm, cols y-0.2..0.2 max) | tgL x z occ | tgR x z occ | soleL soleR st | pelvis x")
for tt in np.arange(a,b,dt):
    k=np.searchsorted(t,tt); j=np.searchsorted(qt,tt)
    prof=" ".join("%3.0f"%(100*H[k,r,3:8].max()) for r in range(7,17))
    print("%6.2f | %s | %4.2f %5.3f %d | %4.2f %5.3f %d | %5.3f %5.3f %s | %5.2f"%(tt,prof,tg[k,0,0],tg[k,0,2]-fl[k],occ[k,0]>.5,tg[k,1,0],tg[k,1,2]-fl[k],occ[k,1]>.5,dz[j,0],dz[j,1],"LR"[ST[j]],P[j,0]))
