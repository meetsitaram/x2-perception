import json,sys,numpy as np
S=sys.argv[1]
def summ(name, sel=lambda x: True):
    s=json.load(open(f"{S}/{name}.json"))
    f=[x for x in s if x['flat'] and x['dyaw']<0.2 and x['v']>0.1 and sel(x)]
    if not f: print(name,"none"); return
    a=lambda k: np.array([x[k] for x in f])
    T=a('T'); step=a('step'); st=a('stride'); v=a('v')
    q=lambda x: "%.3f/%.3f/%.3f"%tuple(np.percentile(x,[25,50,75]))
    print(f"{name:22s} n={len(f):5d} T {q(T)} cad {np.median(1/T):.2f}/s step {q(step)} stride {q(st)} v {q(v)} | sp_rng {np.median(a('sp_range')):.3f} sp_mean {np.median(a('sp_mean')):.3f} roll_out {np.median(a('sr_out')):.3f} elbow {np.median(a('el')):.3f} | T<0.3 {np.mean(T<0.3):.2f} stride<0.2 {np.mean(st<0.2):.2f}")
for n in sys.argv[2].split(","):
    summ(n)
