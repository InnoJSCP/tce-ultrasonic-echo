# LOCKED PROTOCOL (design fixed on 50/60 kHz only; this script is run once on 70/80 kHz)
import numpy as np, json, time
from scipy.signal import hilbert
from scipy.stats import skew, kurtosis
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import torch, torch.nn as nn
torch.set_num_threads(2)
d=np.load('u2r_pulses.npz'); W=d['W']; M=d['META']; y=M[:,0]; fr=M[:,1]; an=M[:,2]; FS=625000.; FREQ=np.array([50,60,70,80])*1e3
n=len(y); TEST_F=[2,3]
def d0_of(tr):
    env=np.abs(hilbert(tr[:900])); return 100+int(np.flatnonzero(env[100:]>0.02)[0])   # skip Hilbert edge transient
def shift(tr,tau,mode,d0):
    f=np.fft.rfftfreq(len(tr),1/FS); S=np.fft.rfft(tr)*np.exp(-2j*np.pi*f*tau); s=np.fft.irfft(S,len(tr))
    if mode=='rigid': return s
    out=tr.copy(); c=d0+int(0.40e-3*FS); out[c:]=s[c:]; return out        # differential: only echo region delayed
def feats(i,tr):
    d0=d0_of(tr); f0=FREQ[fr[i]]
    dsg=tr[d0+int(.02e-3*FS):d0+int(.22e-3*FS)]
    N=1<<15; S=np.abs(np.fft.rfft(dsg*np.hanning(len(dsg)),N)); fq=np.fft.rfftfreq(N,1/FS); k=(fq>f0-8e3)&(fq<f0+8e3); fh=fq[k][np.argmax(S[k])]
    td=np.arange(len(dsg))/FS; zd=(dsg*np.exp(-2j*np.pi*fh*td)).sum()
    a,b=d0+int(.55e-3*FS),d0+int(1.5e-3*FS); e=tr[a:b]; te=np.arange(len(e))/FS
    z=hilbert(e)*np.exp(-2j*np.pi*fh*te)*np.exp(-1j*np.angle(zd)); zz=z[:len(z)//48*48].reshape(48,-1).mean(1); s=np.abs(zz).max()
    tce=np.concatenate([zz.real/s,zz.imag/s,[np.log(s+1e-9)]])
    env=np.abs(z); p=env/(env.sum()+1e-12); kk=np.arange(len(env)); cen=(p*kk).sum()
    tae=[env.max(),env.mean(),env.std(),skew(env),kurtosis(env),(env**2).sum(),cen,np.sqrt((p*(kk-cen)**2).sum()),np.argmax(env)]
    return dict(TCE=tce,TAE=np.array(tae),RAWT=tr[600:1100],RAWA=e)
PERT=[('none',0,0)]+[(m,t,0) for m in ('rigid','diff') for t in (1.6e-6,3.2e-6,6.4e-6,12.8e-6)]
def build(mode,tau):
    out={k:[] for k in ('TCE','TAE','RAWT','RAWA')}
    for i in range(n):
        tr=W[i].copy()
        if mode!='none': tr=shift(tr,tau,mode,d0_of(W[i]))
        f=feats(i,tr)
        for k in out: out[k].append(f[k])
    return {k:np.array(v) for k,v in out.items()}
t0=time.time(); FE={}
for mode,tau,_ in PERT: FE[(mode,tau)]=build(mode,tau); print('feat',mode,tau,round(time.time()-t0),flush=True)
class Hybrid(nn.Module):
    def __init__(s,nc=9):
        super().__init__()
        s.c=nn.Sequential(nn.Conv1d(1,8,9,stride=4),nn.ReLU(),nn.Conv1d(8,16,7,stride=2),nn.ReLU(),nn.Conv1d(16,16,5,stride=2),nn.ReLU(),nn.AdaptiveAvgPool1d(4),nn.Flatten())
        s.m=nn.Sequential(nn.Linear(4,16),nn.ReLU()); s.h=nn.Sequential(nn.Linear(80,32),nn.ReLU(),nn.Linear(32,nc))
    def forward(s,x):
        st=torch.stack([x.abs().mean(1),x.std(1),x.abs().amax(1),(x**2).mean(1)],1); return s.h(torch.cat([s.c(x[:,None]),s.m(st)],1))
class Deep(nn.Module):
    def __init__(s,nc=9):
        super().__init__(); L=[];c=1
        for o in (16,32,64,64): L+=[nn.Conv1d(c,o,7,padding=3),nn.BatchNorm1d(o),nn.ReLU(),nn.MaxPool1d(2)];c=o
        s.c=nn.Sequential(*L,nn.AdaptiveAvgPool1d(1),nn.Flatten(),nn.Linear(64,nc))
    def forward(s,x): return s.c(x[:,None])
def train_nn(kind,Xtr,ytr,seed,ep=40):
    torch.manual_seed(seed); mu,sd=Xtr.mean(),Xtr.std()+1e-9
    a=torch.tensor((Xtr-mu)/sd,dtype=torch.float32); t=torch.tensor(ytr); net=Hybrid() if kind=='hybrid' else Deep()
    opt=torch.optim.Adam(net.parameters(),2e-3); lf=nn.CrossEntropyLoss()
    for e in range(ep):
        net.train(); pm=torch.randperm(len(a))
        for j in range(0,len(a),64):
            ix=pm[j:j+64]; opt.zero_grad(); lf(net(a[ix]),t[ix]).backward(); opt.step()
    net.eval(); return net,mu,sd
def nn_pred(net,mu,sd,X):
    with torch.no_grad(): return net(torch.tensor((X-mu)/sd,dtype=torch.float32)).argmax(1).numpy()
MODELS=[('TCE+SVM (proposed)','TCE','svm'),('TAE+SVM','TAE','svm'),('Raw SVM (trigger window)','RAWT','svm'),('Raw SVM (ToF-aligned)','RAWA','svm'),
        ('Raw RF (trigger window)','RAWT','rf'),('Raw hybrid CNN+MLP','RAWT','hybrid'),('Raw deep 1D-CNN','RAWT','deep')]
res={m[0]:{'A':[],'B':{}} for m in MODELS}
for nm,_,_ in MODELS:
    for p in PERT: res[nm]['B'][f"{p[0]}_{p[1]}"]=[]
base=FE[('none',0)]
for nm,key,kind in MODELS:
    seeds=range(3) if kind in('hybrid','deep') else range(1)
    for s in seeds:
        rng=np.random.RandomState(100+s)
        for f in TEST_F:
            idx=np.flatnonzero(fr==f)
            perm=rng.permutation(idx); k=int(.8*len(idx)); tr,te=perm[:k],perm[k:]
            X=base[key]
            if kind=='svm': m=make_pipeline(StandardScaler(),SVC(C=10,gamma='scale')).fit(X[tr],y[tr]); pa=m.predict(X[te])
            elif kind=='rf': m=RandomForestClassifier(200,random_state=s).fit(X[tr],y[tr]); pa=m.predict(X[te])
            else: net,mu,sd=train_nn(kind,X[tr],y[tr],s); pa=nn_pred(net,mu,sd,X[te])
            res[nm]['A'].append(float((pa==y[te]).mean()*100))
            for a in range(6):
                tr=idx[an[idx]!=a]; te=idx[an[idx]==a]
                if kind=='svm': m=make_pipeline(StandardScaler(),SVC(C=10,gamma='scale')).fit(X[tr],y[tr]); pr=lambda Z:m.predict(Z)
                elif kind=='rf': m=RandomForestClassifier(200,random_state=s).fit(X[tr],y[tr]); pr=lambda Z:m.predict(Z)
                else: net,mu,sd=train_nn(kind,X[tr],y[tr],s); pr=lambda Z:nn_pred(net,mu,sd,Z)
                for p in PERT:
                    Xt=FE[(p[0],p[1])][key][te]; res[nm]['B'][f"{p[0]}_{p[1]}"].append(float((pr(Xt)==y[te]).mean()*100))
    print(nm,'A',round(np.mean(res[nm]['A']),1),'B',round(np.mean(res[nm]['B']['none_0']),1),round(time.time()-t0),flush=True)
    json.dump(res,open('final_res.json','w'))
print('DONE',flush=True)
