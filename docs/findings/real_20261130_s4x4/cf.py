import numpy as np, pandas as pd, onnxruntime as ort
d="/home/stickbot/x2_robot_logs/run_20261130_232400_s4x4_25250/blackbox/"
pc=pd.read_csv(d+"policy.csv",on_bad_lines="skip"); pc=pc[~pc.goal_x.isna()]
t=pc.t.values; col=lambda p,n: pc[["%s%d"%(p,i) for i in range(n)]].values
prop=col("prop",99); plan=col("plan",187); g=pc[["goal_x","goal_y","goal_dpsi"]].values; tg0=col("tg",27).reshape(-1,9,3); occ0=col("occ",9)
n=len(t); Hh=np.stack([prop[np.clip(np.arange(i-4,i+1),0,n-1)].ravel() for i in range(n)])
pl=ort.InferenceSession("/home/stickbot/acp_robot_candidates/s4x4_025250/planner_attn.onnx",providers=["CPUExecutionProvider"])
def run(idx,scan):
    o=[pl.run(None,{"proprio_history":Hh[i:i+1].astype(np.float32),"goal_command":g[i:i+1].astype(np.float32),"scan_17x11":scan[j:j+1].astype(np.float32)}) for j,i in enumerate(idx)]
    return np.array([a[0][0] for a in o]),np.array([a[1][0] for a in o])
for a,b in [(684,687),(713,716),(773.8,776.3),(790,797)]:
    idx=np.where((t>=a)&(t<b))[0]; S=plan[idx].reshape(-1,17,11); fl=np.median(S[:,6:11,3:8],axis=(1,2))[:,None,None]
    Hm=S-fl; clean=np.where(Hm>0.05,0.089,0.0)+fl; flat=np.zeros_like(S)+fl
    tgA,_=run(idx,plan[idx]); tgC,ocC=run(idx,clean.reshape(-1,187)); tgF,_=run(idx,flat.reshape(-1,187))
    err=np.abs(tgA-tg0[idx]).max()
    def summ(T): # feet: max planned sole z above floor, and forward x
        z=T[:,:2,2]-fl[:,0,0][:,None]; return "max z %.3f, z>0.05 in %d%% rows"%(z.max(),100*(z>0.05).any(1).mean())
    print("%.0f-%.0f reproduce err %.4f | recorded scan: %s | clean 8.9cm beam: %s | beam removed: %s | mean |dx| feet clean-vs-rec %.3f flat-vs-rec %.3f"%(a,b,err,summ(tgA),summ(tgC),summ(tgF),np.abs(tgC[:,:2,0]-tgA[:,:2,0]).mean(),np.abs(tgF[:,:2,0]-tgA[:,:2,0]).mean()))
