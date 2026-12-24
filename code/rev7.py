import numpy as np, json, time, warnings; warnings.filterwarnings('ignore')
from scipy.stats import wilcoxon
src=open('rev.py').read(); ns={'__name__':'rev'}; exec(src[:src.index("def bug(tr)")],ns)
W,y,fr,an,n,FS,FREQ,d0_of,core,blk,F,folds,svm,ms,hilbert,tce,shift=[ns[k] for k in ('W','y','fr','an','n','FS','FREQ','d0_of','core','blk','F','folds','svm','ms','hilbert','tce','shift')]
def zshift(tr,tau):
    d0=d0_of(tr); c=d0+ms(.40); tail=tr[c:]; L=len(tail); buf=np.zeros(3*L); buf[L:2*L]=tail; f=np.fft.rfftfreq(3*L,1/FS); s=np.fft.irfft(np.fft.rfft(buf)*np.exp(-2j*np.pi*f*tau),3*L)
    o=tr.copy(); o[c:]=s[L:2*L]; return o
T0=time.time(); OUT={}
def P(*a): print(*a,round(time.time()-T0),flush=True)
def dref(tr,i):
    d0,fh,zd,z0,e=core(tr,i); zr=blk(z0*np.exp(-1j*np.angle(zd)))/(np.abs(zd)/ms(.2)); return np.concatenate([zr.real,zr.imag])
rawA=lambda tr,i: tr[d0_of(tr)+ms(.55):d0_of(tr)+ms(1.5)]
rawT=lambda tr,i: tr[600:1100]
# ---- leave-one-carrier-out and pooled leave-one-angle-out ----
X={k:F(fn)[0] for k,fn in {'TCE':lambda tr,i:tce(tr,i),'Amp-ref':dref,'ToF-aligned SVM':rawA,'trigger SVM':rawT}.items()}
LOC={}
for k,Xk in X.items():
    a=[]
    for f in range(4):
        tr=fr!=f; te=fr==f; m=svm().fit(Xk[tr],y[tr]); a.append(float((m.predict(Xk[te])==y[te]).mean()*100))
    LOC[k]=dict(folds=a,mean=float(np.mean(a)))
OUT['LOCO']=LOC; P('LOCO',{k:round(v['mean'],1) for k,v in LOC.items()})
POOL={}
for k,Xk in X.items():
    a=[]
    for an_ in range(6):
        tr=an!=an_; te=an==an_; m=svm().fit(Xk[tr],y[tr]); a.append(float((m.predict(Xk[te])==y[te]).mean()*100))
    POOL[k]=dict(folds=a,mean=float(np.mean(a)))
OUT['POOLED_LOAO']=POOL; P('POOLED',{k:round(v['mean'],1) for k,v in POOL.items()})
json.dump(OUT,open('rev7_res.json','w'),indent=1)
# ---- TCE-D with direct-burst amplitude reference ----
def featsDA(tr,i,var='A'):
    d0=d0_of(tr); f0=FREQ[fr[i]]; envf=np.abs(hilbert(tr)); a=d0+ms(.55); b=d0+ms(1.5); Me=envf[a:b].max(); r0=d0+ms(.45)
    ons=r0+int(np.flatnonzero(envf[r0:b]>0.5*Me)[0]); s0=ons-ms(.04); s1=ons+ms(.90)
    if s1>len(tr) or s0<0: raise ValueError
    e=tr[s0:s1]; env=np.abs(hilbert(e)); sh=np.interp(np.linspace(0,len(env)-1,48),np.arange(len(env)),env)
    dsg=tr[d0+ms(.02):d0+ms(.22)]; zd=(dsg*np.exp(-2j*np.pi*f0*np.arange(len(dsg))/FS)).sum(); amp=np.abs(zd)/ms(.2)
    sp=np.abs(np.fft.rfft(e*np.hanning(len(e)),2048)); fq=np.fft.rfftfreq(2048,1/FS); k=(fq>f0-10e3)&(fq<f0+10e3); sp=sp[k]/np.linalg.norm(sp[k]); sp=np.interp(np.linspace(0,len(sp)-1,16),np.arange(len(sp)),sp)
    return np.concatenate([sh/amp,[np.log(env.max()/amp)],sp])
XA,_=F(featsDA)
def dev(Xk,fs=(0,1)):
    r=[]
    for f in fs:
        idx=np.flatnonzero(fr==f)
        for a in range(6):
            tr=idx[an[idx]!=a]; te=idx[an[idx]==a]; m=svm().fit(Xk[tr],y[tr]); r.append(float((m.predict(Xk[te])==y[te]).mean()*100))
    return float(np.mean(r))
OUT['TCED_A_dev']=dev(XA); P('TCED-A dev',OUT['TCED_A_dev'])
PERT={'none':lambda tr,i:tr,'rigid3.2':lambda tr,i:shift(tr,3.2e-6,'rigid',d0_of(tr)),'diff3.2':lambda tr,i:shift(tr,3.2e-6,'diff',d0_of(tr)),'diff6.4':lambda tr,i:shift(tr,6.4e-6,'diff',d0_of(tr)),
      'z-300':lambda tr,i:zshift(tr,-300e-6),'z-100':lambda tr,i:zshift(tr,-100e-6),'z+50':lambda tr,i:zshift(tr,50e-6),'z+100':lambda tr,i:zshift(tr,100e-6),'diffjit1':lambda tr,i:shift(tr,float(np.random.RandomState(8000+i).normal(0,1e-6)),'diff',d0_of(W[i]))}
res={}
for k,p in PERT.items():
    Xt,bad=F(featsDA,p); a=[]
    for f,an_,tr,te in folds():
        m=svm().fit(XA[tr],y[tr]); c=(m.predict(Xt[te])==y[te])&~bad[te]; a.append(float(c.mean()*100))
    res[k]=dict(mean=float(np.mean(a)),folds=a); P('TCED-A',k,round(np.mean(a),1))
OUT['TCED_A']=res
R=json.load(open('final_res.json')); R3=json.load(open('final3_res.json'))
fl=lambda v: np.array(v).reshape(-1,12).mean(0)
TOF=fl(R['Raw SVM (ToF-aligned)']['B']['none_0']); TD=fl(R3['B']['TCE-D+SVM (phase-free variant)']['none']); A=np.array(res['none']['folds'])
rng=np.random.default_rng(3)
def boot(d,B=20000):
    d=np.array(d).reshape(2,6); ix=rng.integers(0,6,(B,2,6)); m=np.stack([d[0][ix[:,0]],d[1][ix[:,1]]],1).mean((1,2)); return [float(np.percentile(m,2.5)),float(np.percentile(m,97.5))]
OUT['TCED_A_vs_TCED']=dict(diff=float((A-TD).mean()),ci=boot(A-TD),p=float(wilcoxon(A,TD,mode='exact').pvalue)); OUT['TCED_A_ci']=boot(A)
json.dump(OUT,open('rev7_res.json','w'),indent=1); print('DONE',OUT['TCED_A_vs_TCED'])
