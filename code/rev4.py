# Round-2 analyses part 2: (E4) direct-burst-amplitude-referenced variant with fold-level intervals; (E5) tuned hybrid with stored fold scores.
import numpy as np, json, time, warnings, sys; warnings.filterwarnings('ignore')
from scipy.stats import wilcoxon
src=open('rev.py').read(); ns={'__name__':'rev'}
exec(src[:src.index("def bug(tr)")],ns)
W,M,y,fr,an,FS,n,d0_of,shift,tce,core,blk,F,folds,svm,ms=[ns[k] for k in ('W','M','y','fr','an','FS','n','d0_of','shift','tce','core','blk','F','folds','svm','ms')]
T0=time.time(); OUT={}
def P(*a): print(*a,round(time.time()-T0),flush=True)
rng=np.random.default_rng(2)
def boot(d,B=20000):
    d=np.array(d).reshape(2,6); ix=rng.integers(0,6,(B,2,6)); m=np.stack([d[0][ix[:,0]],d[1][ix[:,1]]],1).mean((1,2)); return [float(np.percentile(m,2.5)),float(np.percentile(m,97.5))]
def dref(tr,i):
    d0,fh,zd,z0,e=core(tr,i); zr=blk(z0*np.exp(-1j*np.angle(zd)))/(np.abs(zd)/ms(.2)); return np.concatenate([zr.real,zr.imag])
def foldacc(Xtr,Xte):
    a=[]
    for f,an_,tr,te in folds():
        m=svm().fit(Xtr[tr],y[tr]); a.append(float((m.predict(Xte[te])==y[te]).mean()*100))
    return np.array(a)
R=json.load(open('final_res.json'))
def fl(v): return np.array(v).reshape(-1,12).mean(0)
TOF=fl(R['Raw SVM (ToF-aligned)']['B']['none_0']); TRG=fl(R['Raw SVM (trigger window)']['B']['none_0']); TCE=fl(R['TCE+SVM (proposed)']['B']['none_0'])
Xb=F(dref)[0]; Xnn=F(lambda tr,i:tce(tr,i,'nonorm'))[0]
PERTS={'none':lambda tr,i:tr,'rigid3.2':lambda tr,i:shift(tr,3.2e-6,'rigid',d0_of(tr)),'diff3.2':lambda tr,i:shift(tr,3.2e-6,'diff',d0_of(tr)),
 'rigid_jit4':lambda tr,i:shift(tr,float(np.random.RandomState(8000+i).normal(0,4e-6)),'rigid',d0_of(W[i])),'diff_jit1':lambda tr,i:shift(tr,float(np.random.RandomState(8000+i).normal(0,1e-6)),'diff',d0_of(W[i]))}
E4={}
for k,p in PERTS.items():
    Xt=F(dref,p)[0]; a=foldacc(Xb,Xt); E4[k]=dict(mean=float(a.mean()),folds=[float(x) for x in a])
    P('E4',k,E4[k]['mean'])
a=np.array(E4['none']['folds'])
E4['vs_tof']=dict(diff=float((a-TOF).mean()),ci=boot(a-TOF),p=float(wilcoxon(a,TOF,mode='exact').pvalue),wins=int((a>TOF).sum()))
E4['vs_trigger']=dict(diff=float((a-TRG).mean()),ci=boot(a-TRG),p=float(wilcoxon(a,TRG,mode='exact').pvalue),wins=int((a>TRG).sum()))
E4['vs_tce']=dict(diff=float((a-TCE).mean()),ci=boot(a-TCE),p=float(wilcoxon(a,TCE,mode='exact').pvalue),wins=int((a>TCE).sum()))
E4['ci']=boot(a)
# development carriers 50/60 kHz (never touched by the test)
def devacc(X):
    r=[]
    for f in (0,1):
        idx=np.flatnonzero(fr==f)
        for an_ in range(6):
            tr=idx[an[idx]!=an_]; te=idx[an[idx]==an_]; m=svm().fit(X[tr],y[tr]); r.append(float((m.predict(X[te])==y[te]).mean()*100))
    return float(np.mean(r))
Xtof=F(lambda tr,i:tr[d0_of(tr)+ms(.55):d0_of(tr)+ms(1.5)])[0]
E4['dev']=dict(dref=devacc(Xb),tce=devacc(F(lambda tr,i:tce(tr,i))[0]),tof=devacc(Xtof))
OUT['E4']=E4; json.dump(OUT,open('rev4_res.json','w'),indent=1); P('E4 summary',E4['vs_tof'],E4['dev'])
# ---------- E5 tuned hybrid with fold scores ----------
import torch, torch.nn as nn
torch.set_num_threads(2)
fsrc=open('final.py').read(); g={'np':np,'nn':nn,'torch':torch}
exec(fsrc[fsrc.index("class Hybrid"):fsrc.index("class Deep")],g)
XT=np.array([w[600:1100] for w in W]); XTr=np.array([shift(w,3.2e-6,'rigid',d0_of(w))[600:1100] for w in W])
def tr_nn(X,yv,seed,lr,ep):
    torch.manual_seed(seed); mu,sd=X.mean(),X.std()+1e-9; a=torch.tensor((X-mu)/sd,dtype=torch.float32); t=torch.tensor(yv); net=g['Hybrid'](); opt=torch.optim.Adam(net.parameters(),lr); lf=nn.CrossEntropyLoss()
    for e in range(ep):
        net.train(); pm=torch.randperm(len(a))
        for j in range(0,len(a),64):
            ix=pm[j:j+64]; opt.zero_grad(); lf(net(a[ix]),t[ix]).backward(); opt.step()
    net.eval(); return net,mu,sd
def pred(net,mu,sd,X):
    with torch.no_grad(): return net(torch.tensor((X-mu)/sd,dtype=torch.float32)).argmax(1).numpy()
FA=[]
for s in range(3):
    row=[]
    for f,an_,tr,te in folds():
        net,mu,sd=tr_nn(XT[tr],y[tr],s,5e-3,120); row.append(float((pred(net,mu,sd,XT[te])==y[te]).mean()*100))
    FA.append(row); P('E5 seed',s,np.mean(row))
FA=np.array(FA); hm=FA.mean(0)
E5=dict(seed_means=[float(x) for x in FA.mean(1)],fold_means=[float(x) for x in hm],mean=float(hm.mean()),ci=boot(hm),vs_tce=dict(diff=float((TCE-hm).mean()),ci=boot(TCE-hm),p=float(wilcoxon(TCE,hm,mode='exact').pvalue)))
OUT['E5']=E5; json.dump(OUT,open('rev4_res.json','w'),indent=1); P('E5',E5['mean'],E5['vs_tce'])
print('DONE')
