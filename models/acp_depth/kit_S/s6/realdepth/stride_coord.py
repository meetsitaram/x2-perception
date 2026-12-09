import csv,sys,numpy as np
def load(f):
    r=list(csv.reader(open(f))); h=r[0]; a=[x for x in r[1:] if len(x)==len(h)]; return h,a
for D in sys.argv[1:]:
    h,t=load(D+'/tick.csv'); hj,j=load(D+'/joint_pos.csv'); hp,p=load(D+'/policy.csv')
    n=min(len(t),len(j)); T=np.array([float(x[0]) for x in t[:n]]); st=np.array([x[1] for x in t[:n]])
    vx=np.array([float(x[h.index('vx')]) for x in t[:n]]); wz=np.array([float(x[h.index('wz')]) for x in t[:n]])
    L=np.array([float(x[hj.index('left_hip_pitch_joint')]) for x in j[:n]]); R=np.array([float(x[hj.index('right_hip_pitch_joint')]) for x in j[:n]])
    m=(st=='WALK')&(vx>=0.3)&(np.abs(wz)<0.3)
    d=L-R; segs=[]; i=0
    # contiguous walking segments >= 3 s
    idx=np.where(m)[0]
    if len(idx)==0: print(D,'no walking'); continue
    br=np.where(np.diff(idx)>1)[0]; starts=np.r_[idx[0],idx[br+1]]; ends=np.r_[idx[br],idx[-1]]
    amp=[];freq=[];dur=0
    for a,b in zip(starts,ends):
        if T[b]-T[a]<3: continue
        dd=d[a:b]-np.mean(d[a:b]); dur+=T[b]-T[a]
        zc=np.where(np.diff(np.sign(dd))!=0)[0]; 
        if len(zc)>2: freq.append((len(zc)/2)/(T[b]-T[a]))
        amp.append(np.percentile(dd,95)-np.percentile(dd,5))
    # planner foot targets: tg columns, find which body is a foot by largest x variation? print tg0..tg5 medians
    P=np.array([[float(x) for x in r] for r in p]); tp=P[:,0]
    tgi=[hp.index('tg%d'%k) for k in range(27)]
    tgm=np.interp(T[m],tp,np.arange(len(tp))).astype(int) if len(tp) else []
    tg=P[tgm][:,tgi] if len(tgm) else None
    fx=[np.median(np.abs(tg[:,3*b])) for b in range(9)] if tg is not None else []
    print(D.split('/')[-1], 'straight walk %.0f s, vx p50 %.2f | hip L-R swing p50 %.1f deg | steps/s %.2f | |target x| per body (m) %s'%(dur, np.median(vx[m]), np.degrees(np.median(amp)), np.median(freq)*2 if freq else 0, np.round(fx,2)))
