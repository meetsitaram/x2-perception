import numpy as np, pandas as pd, onnxruntime as ort
A="/home/stickbot/acp_robot_candidates/s4x4_025250/"; d="/home/stickbot/x2_robot_logs/run_20261130_232400_s4x4_25250/blackbox/"
z=np.load(A+"actor.npz",allow_pickle=True); jn=list(z["joint_names"]); q0=z["default_q"]; sc=z["action_scale"]
K=[jn.index("left_knee_joint"),jn.index("right_knee_joint")]
pc=pd.read_csv(d+"policy.csv",on_bad_lines="skip"); pc=pc[~pc.goal_x.isna()]
t=pc.t.values; col=lambda p,n: pc[["%s%d"%(p,i) for i in range(n)]].values
prop=col("prop",99); plan=col("plan",187); trk=col("track",63); g=pc[["goal_x","goal_y","goal_dpsi"]].values; a_rec=col("a",31)
n=len(t); Hh=np.stack([prop[np.clip(np.arange(i-4,i+1),0,n-1)].ravel() for i in range(n)])
pl=ort.InferenceSession(A+"planner_attn.onnx",providers=["CPUExecutionProvider"]); tr=ort.InferenceSession(A+"tracker.onnx",providers=["CPUExecutionProvider"])
def P(i,scan): a,b=pl.run(None,{"proprio_history":Hh[i:i+1].astype(np.float32),"goal_command":g[i:i+1].astype(np.float32),"scan_17x11":scan[None].astype(np.float32)}); return a[0]*(b[0]>0.5)[:,None]
def T(i,ts,tgt): return tr.run(None,{"obs":np.concatenate((Hh[i],ts,tgt.ravel(),g[i]))[None].astype(np.float32)})[0][0]
for a,b in [(684,687),(713,716),(774,776.3),(790,797)]:
    idx=np.where((t>=a)&(t<b))[0]; res={}
    for i in idx:
        S=plan[i].reshape(17,11); fl=np.median(S[6:11,3:8]); Ts=trk[i]; tf=np.median(Ts)
        variants={"rec":(plan[i],Ts),"clean":(np.where(S-fl>0.05,fl+0.089,fl).ravel(),np.where(Ts-tf>0.05,tf+0.089,tf)),
                  "noBeamTrk":(plan[i],np.full(63,tf)),"beam+3cm":(np.where(S-fl>0.05,S+0.03,S).ravel(),np.where(Ts-tf>0.05,Ts+0.03,Ts))}
        for k,(ps,ts) in variants.items():
            act=T(i,ts,P(i,ps)); res.setdefault(k,[]).append(np.abs(q0[K]+sc[K]*act[K]))
        res.setdefault("err",[]).append(np.abs(T(i,trk[i],P(i,plan[i]))-a_rec[i]).max())
    print("%.0f-%.0f reproduce err %.4f | peak commanded knee (rad) L/R: "%(a,b,max(res["err"]))+" | ".join("%s %.2f/%.2f"%(k,*np.max(res[k],axis=0)) for k in ("rec","clean","noBeamTrk","beam+3cm")))
