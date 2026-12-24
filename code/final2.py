# POST-HOC extra analyses on the locked 70/80 kHz recordings. Models and features are the frozen ones of final.py; no retuning.
import numpy as np, json, time
src=open('final.py').read()
ns={}
exec(src[:src.index("t0=time.time(); FE={}")],ns)
exec("import torch, torch.nn as nn\n"+src[src.index("class Hybrid"):src.index("MODELS=")],ns)
globals().update({k:ns[k] for k in ('np','W','M','y','fr','an','FS','n','TEST_F','d0_of','feats','train_nn','nn_pred','SVC','StandardScaler','make_pipeline','RandomForestClassifier')})
def build_fn(fn):
    out={k:[] for k in ('TCE','TAE','RAWT','RAWA')}
    for i in range(n):
        tr=fn(W[i].copy(),i); f=feats(i,tr)
        for k in out: out[k].append(f[k])
    return {k:np.array(v) for k,v in out.items()}
def noise_fn(sig):
    def f(tr,i): return tr+np.random.RandomState(7000+i).normal(0,sig,len(tr))
    return f
def quant_fn(bits):
    step=0.5/2**bits
    def f(tr,i): return np.round(np.clip(tr,-0.25,0.25)/step)*step
    return f
PERT={'clean':None}
for s in (0.005,0.01,0.02,0.04): PERT[f'noise_{s}']=noise_fn(s)
for b in (8,6,5,4): PERT[f'bits_{b}']=quant_fn(b)
t0=time.time(); FE={}
for k,f in PERT.items(): FE[k]=build_fn(f if f else (lambda tr,i:tr)); print('feat',k,round(time.time()-t0),flush=True)
MODELS=[('TCE+SVM (proposed)','TCE','svm'),('Raw SVM (ToF-aligned)','RAWA','svm'),('Raw SVM (trigger window)','RAWT','svm'),('Raw RF (trigger window)','RAWT','rf'),('Raw hybrid CNN+MLP','RAWT','hybrid'),('Raw deep 1D-CNN','RAWT','deep')]
def safe(p):
    # features that are undefined (NaN/inf) count as a failed classification (label -1)
    def g(Z):
        ok=np.isfinite(Z).all(1); out=-np.ones(len(Z),int)
        if ok.any(): out[ok]=p(Z[ok])
        return out
    return g
def fit(kind,X,yy,s):
    if kind=='svm': m=make_pipeline(StandardScaler(),SVC(C=10,gamma='scale')).fit(X,yy); return safe(lambda Z:m.predict(Z))
    if kind=='rf': m=RandomForestClassifier(200,random_state=s).fit(X,yy); return safe(lambda Z:m.predict(Z))
    net,mu,sd=train_nn(kind,X,yy,s); return safe(lambda Z:nn_pred(net,mu,sd,Z))
res={m[0]:{k:[] for k in PERT} for m in MODELS}
for nm,key,kind in MODELS:
    for s in (range(3) if kind=='hybrid' else range(1)):
        for f in TEST_F:
            idx=np.flatnonzero(fr==f)
            for a in range(6):
                tr=idx[an[idx]!=a]; te=idx[an[idx]==a]; pr=fit(kind,FE['clean'][key][tr],y[tr],s)
                for k in PERT: res[nm][k].append(float((pr(FE[k][key][te])==y[te]).mean()*100))
    print(nm,{k:round(np.mean(v),1) for k,v in res[nm].items()},round(time.time()-t0),flush=True)
    json.dump(res,open('extra_pert.json','w'))
# data efficiency: number of training angles
eff={m[0]:{k:[] for k in range(1,6)} for m in MODELS if m[2]!='deep'}
rng=np.random.RandomState(5)
for nm,key,kind in MODELS:
    if kind=='deep': continue
    for f in TEST_F:
        idx=np.flatnonzero(fr==f)
        for a in range(6):
            others=[o for o in range(6) if o!=a]; te=idx[an[idx]==a]
            for k in range(1,6):
                subs=[tuple(sorted(rng.choice(others,k,replace=False))) for _ in range(3)] if k<5 else [tuple(others)]
                for sb in subs:
                    tr=idx[np.isin(an[idx],sb)]; pr=fit(kind,FE['clean'][key][tr],y[tr],0)
                    eff[nm][k].append(float((pr(FE['clean'][key][te])==y[te]).mean()*100))
    print('eff',nm,{k:round(np.mean(v),1) for k,v in eff[nm].items()},round(time.time()-t0),flush=True)
    json.dump({m:{str(k):v for k,v in d.items()} for m,d in eff.items()},open('extra_eff.json','w'))
print('DONE',flush=True)
