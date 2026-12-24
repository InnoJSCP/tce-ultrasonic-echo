# POST-HOC analyses with frozen design: (E1) reference saturation and stability, (E3) ToF referencing applied to the hybrid network, (E2) hybrid tuned on development carriers
import numpy as np, json, time, sys
src=open('final.py').read(); ns={}
exec(src[:src.index("t0=time.time(); FE={}")],ns)
exec(src[src.index("class Hybrid"):src.index("MODELS=[")],ns)
g=ns; W,y,fr,an,FS,n=g['W'],g['y'],g['fr'],g['an'],g['FS'],g['n']; d0_of,shift,feats=g['d0_of'],g['shift'],g['feats']
SVC,StandardScaler,make_pipeline=g['SVC'],g['StandardScaler'],g['make_pipeline']; torch,nn=g['torch'],g['nn']
out={}; t0=time.time()
def F(trs,key): return np.array([feats(i,trs[i])[key] for i in range(n)])
base={k:F(W,k) for k in ('TCE','RAWA','RAWT')}
# E1a: stability of the reference within a record (10 pulses): onset SD (us) and phase SD (deg)
D0=np.array([d0_of(W[i]) for i in range(n)])
def zd(i,tr):
    d0=d0_of(tr); f0=g['FREQ'][fr[i]]; dsg=tr[d0+int(.02e-3*FS):d0+int(.22e-3*FS)]; td=np.arange(len(dsg))/FS
    return np.angle((dsg*np.exp(-2j*np.pi*f0*td)).sum())
out['d0_sd_us_all']=float(D0.std()/FS*1e6)
# E1b: extra saturation of the direct burst in TEST traces only
def clipdirect(tr,lv):
    o=tr.copy(); d0=d0_of(tr); c=d0+int(0.40e-3*FS); o[:c]=np.clip(o[:c],-lv,lv); return o
res={}
for lv in (0.25,0.15,0.10,0.05):
    Wc=np.array([clipdirect(W[i],lv) for i in range(n)])
    for key in ('TCE','RAWA'):
        Xc=F(Wc,key); acc=[]
        for f in (2,3):
            idx=np.flatnonzero(fr==f)
            for a in range(6):
                tr=idx[an[idx]!=a]; te=idx[an[idx]==a]
                m=make_pipeline(StandardScaler(),SVC(C=10,gamma='scale')).fit(base[key][tr],y[tr]); acc.append(float((m.predict(Xc[te])==y[te]).mean()*100))
        res[f"{key}_{lv}"]=float(np.mean(acc))
    print('clip',lv,{k:v for k,v in res.items() if k.endswith(str(lv))},round(time.time()-t0),flush=True)
out['clip']=res; json.dump(out,open('conv_res.json','w'))
# E3: hybrid on the ToF-aligned window, rigid delay 3.2 us on test
Wr=np.array([shift(W[i],3.2e-6,'rigid',d0_of(W[i])) for i in range(n)]); XA=base['RAWA']; XAr=F(Wr,'RAWA'); XT=base['RAWT']; XTr=F(Wr,'RAWT')
def tr_nn(X,yv,seed,lr=2e-3,ep=40):
    torch.manual_seed(seed); mu,sd=X.mean(),X.std()+1e-9; a=torch.tensor((X-mu)/sd,dtype=torch.float32); t=torch.tensor(yv); net=g['Hybrid']()
    opt=torch.optim.Adam(net.parameters(),lr); lf=nn.CrossEntropyLoss()
    for e in range(ep):
        net.train(); pm=torch.randperm(len(a))
        for j in range(0,len(a),64):
            ix=pm[j:j+64]; opt.zero_grad(); lf(net(a[ix]),t[ix]).backward(); opt.step()
    net.eval(); return net,mu,sd
def grouped(X,Xtest_list,fs,seeds,lr=2e-3,ep=40):
    accs=[[] for _ in Xtest_list]
    for s in seeds:
        for f in fs:
            idx=np.flatnonzero(fr==f)
            for a in range(6):
                tr=idx[an[idx]!=a]; te=idx[an[idx]==a]; net,mu,sd=tr_nn(X[tr],y[tr],s,lr,ep)
                for k,Xt in enumerate(Xtest_list): accs[k].append(float((g['nn_pred'](net,mu,sd,Xt[te])==y[te]).mean()*100))
    return [float(np.mean(a)) for a in accs]
out['hybrid_tof']=dict(zip(['none','rigid3.2'],grouped(XA,[XA,XAr],(2,3),range(3)))); print('hybrid_tof',out['hybrid_tof'],round(time.time()-t0),flush=True)
json.dump(out,open('conv_res.json','w'))
# E2: tune the trigger-window hybrid on development carriers only, then test once
dev={}
for lr in (5e-4,2e-3,5e-3):
    for ep in (40,120):
        dev[f"{lr}_{ep}"]=grouped(XT,[XT],(0,1),range(1),lr,ep)[0]; print('dev',lr,ep,dev[f"{lr}_{ep}"],round(time.time()-t0),flush=True)
best=max(dev,key=dev.get); lr,ep=float(best.split('_')[0]),int(best.split('_')[1])
out['hybrid_tuned']=dict(dev=dev,best=best,test=dict(zip(['none','rigid3.2'],grouped(XT,[XT,XTr],(2,3),range(3),lr,ep))))
json.dump(out,open('conv_res.json','w')); print('DONE',out['hybrid_tuned'],flush=True)
