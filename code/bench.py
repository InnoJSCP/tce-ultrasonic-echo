import numpy as np, json, time, sys
from scipy.signal import hilbert
from scipy.stats import skew, kurtosis
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import torch, torch.nn as nn
torch.set_num_threads(2)
d=np.load('u2r_pulses.npz'); W=d['W']; M=d['META']; mats=list(d['mats'])
y=M[:,0]; fr=M[:,1]; an=M[:,2]; FS=625000.
n=len(y)
# ---- feature builders -------------------------------------------------
E0=int(0.55e-3*FS); E1=int(1.05e-3*FS)       # echo window relative to direct-burst onset (ToF reference)
def tae(i):
    d0=M[i,5]-M[i,4]; seg=W[i][d0+E0:d0+E1]
    env=np.abs(hilbert(seg)); p=env/(env.sum()+1e-12); k=np.arange(len(env))
    cen=(p*k).sum(); spr=np.sqrt((p*(k-cen)**2).sum())
    return [env.max(), env.mean(), env.std(), skew(env), kurtosis(env), (env**2).sum(), cen, spr, np.argmax(env)]
TAE=np.array([tae(i) for i in range(n)])
RAW_E=np.array([W[i][600:1100] for i in range(n)])          # fixed trigger-referenced window around echo
RAW_F=W[:, :1375]                                           # full record
# ---- models -----------------------------------------------------------
class Hybrid(nn.Module):
    def __init__(s,L,nc=9):
        super().__init__()
        s.c=nn.Sequential(nn.Conv1d(1,8,9,stride=4),nn.ReLU(),nn.Conv1d(8,16,7,stride=2),nn.ReLU(),nn.Conv1d(16,16,5,stride=2),nn.ReLU(),nn.AdaptiveAvgPool1d(4),nn.Flatten())
        s.m=nn.Sequential(nn.Linear(4,16),nn.ReLU())
        s.h=nn.Sequential(nn.Linear(64+16,32),nn.ReLU(),nn.Linear(32,nc))
    def forward(s,x):
        st=torch.stack([x.abs().mean(1),x.std(1),x.abs().amax(1),(x**2).mean(1)],1)
        return s.h(torch.cat([s.c(x[:,None]),s.m(st)],1))
class Deep(nn.Module):
    def __init__(s,nc=9):
        super().__init__()
        L=[];c=1
        for o in (16,32,64,64): L+=[nn.Conv1d(c,o,7,padding=3),nn.BatchNorm1d(o),nn.ReLU(),nn.MaxPool1d(2)];c=o
        s.c=nn.Sequential(*L,nn.AdaptiveAvgPool1d(1),nn.Flatten(),nn.Linear(64,nc))
    def forward(s,x): return s.c(x[:,None])
def nn_fit_pred(kind,Xtr,ytr,Xte,seed,ep=40):
    torch.manual_seed(seed); np.random.seed(seed)
    mu,sd=Xtr.mean(),Xtr.std()+1e-9
    a=torch.tensor((Xtr-mu)/sd,dtype=torch.float32); b=torch.tensor((Xte-mu)/sd,dtype=torch.float32); t=torch.tensor(ytr)
    net=Hybrid(a.shape[1]) if kind=='hybrid' else Deep()
    opt=torch.optim.Adam(net.parameters(),2e-3); lf=nn.CrossEntropyLoss()
    for e in range(ep):
        net.train(); pm=torch.randperm(len(a))
        for j in range(0,len(a),64):
            ix=pm[j:j+64]; opt.zero_grad(); lf(net(a[ix]),t[ix]).backward(); opt.step()
    net.eval()
    with torch.no_grad(): return net(b).argmax(1).numpy()
def run_model(name,tr,te,seed):
    if name=='TAE+SVM':
        m=make_pipeline(StandardScaler(),SVC(C=10,gamma='scale')); m.fit(TAE[tr],y[tr]); return m.predict(TAE[te])
    if name=='TAE+RF':
        m=RandomForestClassifier(200,random_state=seed); m.fit(TAE[tr],y[tr]); return m.predict(TAE[te])
    if name=='Raw-echo RF':
        m=RandomForestClassifier(200,random_state=seed); m.fit(RAW_E[tr],y[tr]); return m.predict(RAW_E[te])
    if name=='Raw-echo SVM':
        m=make_pipeline(StandardScaler(),SVC(C=10,gamma='scale')); m.fit(RAW_E[tr],y[tr]); return m.predict(RAW_E[te])
    if name=='Raw hybrid CNN+MLP': return nn_fit_pred('hybrid',RAW_E[tr],y[tr],RAW_E[te],seed)
    if name=='Raw deep 1D-CNN': return nn_fit_pred('deep',RAW_E[tr],y[tr],RAW_E[te],seed)
    if name=='Raw hybrid (full record)': return nn_fit_pred('hybrid',RAW_F[tr],y[tr],RAW_F[te],seed)
MODELS=['TAE+SVM','TAE+RF','Raw-echo SVM','Raw-echo RF','Raw hybrid CNN+MLP','Raw deep 1D-CNN','Raw hybrid (full record)']
NNS={'Raw hybrid CNN+MLP','Raw deep 1D-CNN','Raw hybrid (full record)'}
res={}
def acc(p,idx): return float((p==y[idx]).mean()*100)
t0=time.time()
for name in MODELS:
    res[name]={'A':[], 'B':[], 'C':[]}
    seeds=range(3) if name in NNS else range(1)
    for s in seeds:
        rng=np.random.RandomState(100+s)
        for f in range(4):
            idx=np.flatnonzero(fr==f)
            # A: random split (shots from same angle-record on both sides)
            perm=rng.permutation(idx); k=int(.8*len(idx)); tr,te=perm[:k],perm[k:]
            res[name]['A'].append(acc(run_model(name,tr,te,s),te))
            # B: leave-one-angle-out
            for a in range(6):
                tr=idx[an[idx]!=a]; te=idx[an[idx]==a]
                res[name]['B'].append(acc(run_model(name,tr,te,s),te))
        # C: leave-one-frequency-out
        for f in range(4):
            tr=np.flatnonzero(fr!=f); te=np.flatnonzero(fr==f)
            res[name]['C'].append(acc(run_model(name,tr,te,s),te))
    print(name,{k:(round(np.mean(v),1),round(np.std(v),1)) for k,v in res[name].items()},round(time.time()-t0),flush=True)
json.dump(res,open('bench_res.json','w'))
