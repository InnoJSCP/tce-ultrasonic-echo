"""POST HOC variant for R2.3: echo self-phase-referenced TCE (removes the global echo phase, which is what a differential delay rotates).
Design/selection on 50 and 60 kHz ONLY (leave-one-angle-out), criterion = mean of clean accuracy and accuracy under 3.2us differential delay."""
import sys, json, numpy as np
from frozen_eval import *
def rot(zz,mode):
    if mode=='sum': ph=np.angle((zz*np.abs(zz)).sum())
    else: ph=np.angle(zz[np.argmax(np.abs(zz))])
    return zz*np.exp(-1j*ph)
def mk(norm,mode):
    def f(tr,f0,c):
        d0,zd,zz,e,L=core(tr,f0,c); zz=rot(zz,mode)
        if norm=='max': s=np.abs(zz).max(); return np.concatenate([zz.real/s,zz.imag/s,[np.log(s+1e-9)]])
        zz=zz/(np.abs(zd)/L); return np.concatenate([zz.real,zz.imag])
    return f
CAND={f'{n}-{m}':mk(n,m) for n in ('max','amp') for m in ('sum','peak')}
def run(W,y,car,grp,fns,c,tag):
    fl=list(folds(car,grp)); out={}
    for name,fn in fns.items():
        X=build(W,car,fn,c)[0]
        def acc(Xt,bad=None):
            a=[]
            for ca,g,tr,te in fl:
                m=clf(c).fit(X[tr],y[tr]); p=m.predict(Xt[te])==y[te]
                if bad is not None: p=p&~bad[te]
                a.append(p.mean()*100)
            return float(np.mean(a)),a
        res={'clean':acc(X)[0]}
        for us in (3.2,6.4,12.8):
            pert=lambda tr,i,us=us: zshift(tr,us*1e-6,c['fs'],d0_of(tr,c)+ms(c['differential_start_ms'],c['fs']))
            Xt,bad=build(W,car,fn,c,pert); res[f'diff{us}']=acc(Xt,bad)[0]
        out[name]=res; print(tag,name,res,flush=True)
    return out
if __name__=='__main__':
    d=np.load(sys.argv[1]); W=d['W']; M=d['META']; y=M[:,0]; fr=M[:,1]; an=M[:,2]; F=np.array([50,60,70,80])*1e3; c=dict(CFG)
    dev=fr<2; R={'dev':run(W[dev],y[dev],F[fr[dev]],an[dev].astype(str),CAND,c,'DEV')}
    json.dump(R,open('selfphase_dev.json','w'),indent=1)
