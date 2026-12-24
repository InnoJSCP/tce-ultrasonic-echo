#!/usr/bin/env python3
"""LABELLED SIMULATION STUDY (not measured data). Real U2R pulses + physics-based perturbations; frozen pipeline; train at reference, test perturbed.
Parameters fixed before running:
 - c(T)=331.3*sqrt(1+T/273.15) m/s, reference 20 C; differential time (direct-onset -> echo window start) = 0.55 ms (lower bound of the echo window)
 - differential delay d(T)=0.55ms*(c(20)/c(T)-1) applied to the echo part (from d0+0.40 ms), common delay cancels by design
 - temperature deltas: -10,-5,+5,+10,+15,+20 C ; receiver sensitivity change: gain steps +/-1,+/-3 dB (data-sheet-order assumption, swept not tuned)
 - combined: temperature delta with +/-1 dB"""
import sys, json, numpy as np
from frozen_eval import *
d=np.load(sys.argv[1]); W=d['W']; M=d['META']; y=M[:,0]; fr=M[:,1]; an=M[:,2]; F=np.array([50,60,70,80])*1e3; sel=fr>=2
W=W[sel]; y=y[sel]; car=F[fr[sel]]; grp=an[sel].astype(str); c=dict(CFG)
XS={k:build(W,car,fn,c)[0] for k,fn in FEATS.items()}; fl=list(folds(car,grp))
def acc(k,Xt=None,bad=None):
    a=[]
    for ca,g,tr,te in fl:
        m=clf(c).fit(XS[k][tr],y[tr]); X=(XS[k] if Xt is None else Xt)[te]; p=m.predict(X)==y[te]
        if bad is not None: p=p&~bad[te]
        a.append(p.mean()*100)
    return float(np.mean(a))
cs=lambda T:331.3*np.sqrt(1+T/273.15)
R={'clean':{k:acc(k) for k in FEATS},'temp':{},'gain_dB':{},'temp_plus_1dB':{}}
def run(pert):
    out={}
    for k,fn in FEATS.items():
        Xt,bad=build(W,car,fn,c,pert); out[k]=acc(k,Xt,bad)
    return out
for dT in [-10,-5,5,10,15,20]:
    dl=0.55e-3*(cs(20)/cs(20+dT)-1)
    pert=lambda tr,i,dl=dl: zshift(tr,dl,c['fs'],d0_of(tr,c)+ms(c['differential_start_ms'],c['fs']))
    R['temp'][str(dT)]=dict(delay_us=dl*1e6,acc=run(pert)); print('dT',dT,round(dl*1e6,2),R['temp'][str(dT)]['acc'],flush=True)
for g in [-3,-1,1,3]:
    f=10**(g/20); R['gain_dB'][str(g)]=run(lambda tr,i,f=f:tr*f); print('gain',g,R['gain_dB'][str(g)],flush=True)
for dT in [10,20]:
    dl=0.55e-3*(cs(20)/cs(20+dT)-1)
    for g in [-1,1]:
        f=10**(g/20); pert=lambda tr,i,dl=dl,f=f: f*zshift(tr,dl,c['fs'],d0_of(tr,c)+ms(c['differential_start_ms'],c['fs']))
        R['temp_plus_1dB'][f'{dT}C_{g}dB']=run(pert); print('comb',dT,g,R['temp_plus_1dB'][f'{dT}C_{g}dB'],flush=True)
json.dump(R,open('sim_temperature_gain_results.json','w'),indent=1)
