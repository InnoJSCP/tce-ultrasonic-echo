import numpy as np, json
src=open('rev.py').read(); ns={}
exec(src[:src.index("# ---------- M1: detectors")],ns)
F,tce,tced,grouped,PERT,np_=ns['F'],ns['tce'],ns['tced'],ns['grouped'],ns['PERT'],np
z=np.zeros(ns['n'],bool); o={}
for v in ('full','nonorm','nolog'):
    X,_=F(tce,var=v); o['dev_TCE_'+v]=grouped(X,{'t':(X,z)},fs=(0,1))['t']
from scipy.stats import spearmanr
r=json.load(open('rev_res.json')); sh=np.abs(r['M6']['fold_spacing_shift_us'])
o['spearman_absshift_vs_acc']={k:[float(x) for x in spearmanr(sh,v)] for k,v in r['M3']['fold_scores'].items()}
print(o); json.dump(o,open('rev2_res.json','w'))
