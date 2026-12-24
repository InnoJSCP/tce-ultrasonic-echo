"""LOCKED TEST of the variant selected on 50/60 kHz (amp-sum). Run once on 70/80 kHz, leave-one-angle-out, plus temperature-model delays and gain."""
import sys, json, numpy as np
from frozen_eval import *
from selfphase_dev import mk
d=np.load(sys.argv[1]); W=d['W']; M=d['META']; y=M[:,0]; fr=M[:,1]; an=M[:,2]; F=np.array([50,60,70,80])*1e3; c=dict(CFG); s=fr>=2
W=W[s]; y=y[s]; car=F[fr[s]]; grp=an[s].astype(str); fl=list(folds(car,grp)); fn=mk('amp','sum'); X=build(W,car,fn,c)[0]
def acc(Xt,bad=None):
    a=[]
    for ca,g,tr,te in fl:
        m=clf(c).fit(X[tr],y[tr]); p=m.predict(Xt[te])==y[te]
        if bad is not None: p=p&~bad[te]
        a.append(p.mean()*100)
    return a
R={'clean_folds':acc(X)}; R['clean']=float(np.mean(R['clean_folds'])); print('clean',R['clean'],flush=True)
cs=lambda T:331.3*np.sqrt(1+T/273.15)
def diff(dl): return lambda tr,i: zshift(tr,dl,c['fs'],d0_of(tr,c)+ms(c['differential_start_ms'],c['fs']))
for us in (1.6,3.2,6.4,12.8):
    Xt,b=build(W,car,fn,c,diff(us*1e-6)); R[f'diff{us}']=float(np.mean(acc(Xt,b))); print(us,R[f'diff{us}'],flush=True)
for dT in (-10,-5,5,10,15,20):
    dl=0.55e-3*(cs(20)/cs(20+dT)-1); Xt,b=build(W,car,fn,c,diff(dl)); R[f'temp{dT}']=float(np.mean(acc(Xt,b))); print('T',dT,R[f'temp{dT}'],flush=True)
for g in (0.5,0.7,1.4,2.0):
    Xt,b=build(W,car,fn,c,lambda tr,i,g=g:tr*g); R[f'gain{g}']=float(np.mean(acc(Xt,b))); print('g',g,R[f'gain{g}'],flush=True)
json.dump(R,open('selfphase_test.json','w'),indent=1)
