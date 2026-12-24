# LOCKED EVALUATION of the frozen TCE-D (variant V2, C=10) on 70/80 kHz + random per-echo trigger/drift jitter for all methods.
import numpy as np, json, time
src=open('final.py').read(); ns={}
exec(src[:src.index("t0=time.time(); FE={}")],ns)
exec("import torch, torch.nn as nn\n"+src[src.index("class Hybrid"):src.index("MODELS=")],ns)
globals().update({k:ns[k] for k in ('W','M','y','fr','an','FS','n','TEST_F','d0_of','shift','feats','FREQ','train_nn','nn_pred','SVC','StandardScaler','make_pipeline','RandomForestClassifier')})
from scipy.signal import hilbert
d=open('devD.py').read(); exec(d[d.index("def featsD"):d.index("def build")])
def feats_all(i,tr):
    f=feats(i,tr); g=featsD(i,tr); f['TCED']=g['V2']; return f
KEYS=('TCE','TAE','RAWT','RAWA','TCED')
def build_fn(fn):
    out={k:[] for k in KEYS}
    for i in range(n):
        f=feats_all(i,fn(W[i].copy(),i))
        for k in KEYS: out[k].append(f[k])
    return {k:np.array(v) for k,v in out.items()}
def det(mode,tau): return (lambda tr,i: tr) if mode=='none' else (lambda tr,i: shift(tr,tau,mode,d0_of(W[i])))
def jit(mode,sig): return lambda tr,i: shift(tr,float(np.random.RandomState(8000+i).normal(0,sig)),mode,d0_of(W[i]))
PERT={'none':det('none',0)}
for m in ('rigid','diff'):
    for t in (1.6e-6,3.2e-6,6.4e-6,12.8e-6): PERT[f'{m}_{t}']=det(m,t)
for m in ('rigid','diff'):
    for s in (1e-6,2e-6,4e-6): PERT[f'{m}jit_{s}']=jit(m,s)
t0=time.time(); FE={}
for k,f in PERT.items(): FE[k]=build_fn(f); print('feat',k,round(time.time()-t0),flush=True)
MODELS=[('TCE-D+SVM (phase-free variant)','TCED','svm'),('TCE+SVM (proposed)','TCE','svm'),('Raw SVM (ToF-aligned)','RAWA','svm'),('Raw SVM (trigger window)','RAWT','svm'),('Raw RF (trigger window)','RAWT','rf'),('Raw hybrid CNN+MLP','RAWT','hybrid'),('Raw deep 1D-CNN','RAWT','deep')]
def fit(kind,X,yy,s):
    if kind=='svm': m=make_pipeline(StandardScaler(),SVC(C=10,gamma='scale')).fit(X,yy); return lambda Z:m.predict(Z)
    if kind=='rf': m=RandomForestClassifier(200,random_state=s).fit(X,yy); return lambda Z:m.predict(Z)
    net,mu,sd=train_nn(kind,X,yy,s); return lambda Z:nn_pred(net,mu,sd,Z)
res={m[0]:{k:[] for k in PERT} for m in MODELS}; resA={m[0]:[] for m in MODELS}
for nm,key,kind in MODELS:
    rng_seeds=range(3) if kind=='hybrid' else range(1)
    for s in rng_seeds:
        rng=np.random.RandomState(100+s)
        for f in TEST_F:
            idx=np.flatnonzero(fr==f)
            perm=rng.permutation(idx); k0=int(.8*len(idx)); tr,te=perm[:k0],perm[k0:]
            pa=fit(kind,FE['none'][key][tr],y[tr],s); resA[nm].append(float((pa(FE['none'][key][te])==y[te]).mean()*100))
            for a in range(6):
                tr=idx[an[idx]!=a]; te=idx[an[idx]==a]; pr=fit(kind,FE['none'][key][tr],y[tr],s)
                for k in PERT: res[nm][k].append(float((pr(FE[k][key][te])==y[te]).mean()*100))
    print(nm,'A',round(np.mean(resA[nm]),1),{k:round(np.mean(v),1) for k,v in res[nm].items()},round(time.time()-t0),flush=True)
    json.dump({'B':res,'A':resA},open('final3_res.json','w'))
print('DONE',flush=True)
