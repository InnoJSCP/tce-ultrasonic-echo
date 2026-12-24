import json,numpy as np
from scipy.stats import wilcoxon
r=json.load(open('final_res.json'))
names=list(r)
keys=['none_0','rigid_1.6e-06','rigid_3.2e-06','rigid_6.4e-06','rigid_1.28e-05','diff_1.6e-06','diff_3.2e-06','diff_6.4e-06','diff_1.28e-05']
out={}
for m in names:
    out[m]={'A':(np.mean(r[m]['A']),np.std(r[m]['A'],ddof=1)/np.sqrt(len(r[m]['A']))*2.0)}
    for k in keys:
        v=np.array(r[m]['B'][k]); out[m][k]=(v.mean(), v.std(ddof=1)/np.sqrt(len(v))*2.0, len(v))
for m in names: print(m, {k:round(out[m][k][0],1) for k in ['A']+keys})
# paired tests at fold level (NN: average over seeds)
def folds(m,k):
    v=np.array(r[m]['B'][k]); L=12
    return v.reshape(-1,L).mean(0) if len(v)>L else v
P='TCE+SVM (proposed)'
for m in names:
    if m==P: continue
    for k in ('none_0','rigid_3.2e-06'):
        a,b=folds(P,k),folds(m,k)
        try: p=wilcoxon(a,b).pvalue
        except Exception: p=float('nan')
        print(f"{P} vs {m} @ {k}: diff {a.mean()-b.mean():+.1f}  wilcoxon p={p:.4f} (n={len(a)})")
