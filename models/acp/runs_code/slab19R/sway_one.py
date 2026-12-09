"""slab19R: flat-walking gait of given NIST fixed runs (= eval/out/gait_sway_20261207/sway.py, run from eval/). Robot model D 36,000: roll p95 8 deg, foot lift (swing_p50) 7.9 cm. Red flag: swing_p50 > 10 cm."""
import sys,glob,json,numpy as np,mujoco
sys.path.insert(0,'.')
import x2 as X
m=mujoco.MjModel.from_xml_path(str(X.robot_dir()/"mjcf"/"x2_ultra.xml")); dd=mujoco.MjData(m)
bt=m.body('torso_link').id; bl=m.body('left_ankle_roll_link').id; br=m.body('right_ankle_roll_link').id
R=dict(a.split('=',1) for a in sys.argv[1:])   # name=dir_with_part_*/traj (slab19R: per pair)
out={}
for name,d in R.items():
  roll=[];pitch=[];swing=[];sway=[];nfr=0
  for f in sorted(glob.glob(d+'/part_*/traj/*.npz')):
    z=np.load(f);q=z['qpos'][::2];c=z['cmd'][::2];hold=z['hold'][::2]
    T=np.zeros((len(q),2));F=np.zeros((len(q),2))
    for i,qq in enumerate(q):
      dd.qpos[:]=qq;mujoco.mj_kinematics(m,dd)
      Rm=dd.xmat[bt].reshape(3,3);T[i]=[np.degrees(np.arctan2(Rm[2,1],Rm[2,2])),np.degrees(np.arcsin(-Rm[2,0]))]
      F[i]=[dd.xpos[bl,2],dd.xpos[br,2]]
    walk=(c[:,0]>0.3)&(np.abs(c[:,2])<0.25)&(~hold)
    W=25  # 1 s at 25 Hz
    for s in range(0,len(q)-W,W):
      sl=slice(s,s+W)
      if not walk[sl].all(): continue
      lo=F[sl].min(1)
      if lo.max()-lo.min()>0.015: continue   # stance foot level within 1.5 cm -> flat floor
      nfr+=W
      roll+=list(np.abs(T[sl,0]));pitch+=list(np.abs(T[sl,1]))
      sway.append(np.ptp(T[sl,0]));swing.append(np.abs(F[sl,0]-F[sl,1]).max()*100)
  r=dict(flat_walk_s=nfr/25,roll_p50=np.percentile(roll,50),roll_p95=np.percentile(roll,95),pitch_p95=np.percentile(pitch,95),
         sway_p50=np.percentile(sway,50),sway_p95=np.percentile(sway,95),swing_p50=np.percentile(swing,50),swing_p95=np.percentile(swing,95))
  out[name]=dict(stats=r,sway=sway,swing=swing,roll=roll[::5])
  print(name,{k:round(v,1) for k,v in r.items()},flush=True)

