import numpy as np, json, time, warnings; warnings.filterwarnings('ignore')
src=open('rev.py').read(); ns={'__name__':'rev'}; exec(src[:src.index("def bug(tr)")],ns)
W,y,fr,an,n,FS,FREQ,d0_of,core,blk,F,folds,svm,ms,hilbert,tce=[ns[k] for k in ('W','y','fr','an','n','FS','FREQ','d0_of','core','blk','F','folds','svm','ms','hilbert','tce')]
def carrier_fast(dsg,f0):
    N=512; S=np.abs(np.fft.rfft(dsg*np.hanning(len(dsg)),N)); fq=np.fft.rfftfreq(N,1/FS); k=np.flatnonzero((fq>f0-8e3)&(fq<f0+8e3)); j=k[np.argmax(S[k])]
    a,b,c=np.log(S[j-1]+1e-12),np.log(S[j]+1e-12),np.log(S[j+1]+1e-12); d=0.5*(a-c)/(a-2*b+c); return fq[j]+d*(fq[1]-fq[0])
def feat2(tr,i,mode='fast',amp=False,clipref=None):
    d0=d0_of(tr); f0=FREQ[fr[i]]; dsg=tr[d0+ms(.02):d0+ms(.22)].copy()
    if clipref is not None: dsg=np.clip(dsg,-clipref,clipref)
    fh=carrier_fast(dsg,f0) if mode=='fast' else f0
    zd=(dsg*np.exp(-2j*np.pi*fh*np.arange(len(dsg))/FS)).sum(); e=tr[d0+ms(.55):d0+ms(1.5)]; te=np.arange(len(e))/FS
    zr=blk(hilbert(e)*np.exp(-2j*np.pi*fh*te)*np.exp(-1j*np.angle(zd)))
    if amp: zr=zr/(np.abs(zd)/ms(.2)); return np.concatenate([zr.real,zr.imag])
    s=np.abs(zr).max(); return np.concatenate([zr.real/s,zr.imag/s,[np.log(s+1e-9)]])
def grp(X):
    a=[]
    for f,an_,tr,te in folds():
        m=svm().fit(X[tr],y[tr]); a.append(float((m.predict(X[te])==y[te]).mean()*100))
    return float(np.mean(a))
OUT={}
Xf=F(lambda tr,i:feat2(tr,i,'fast'))[0]; OUT['TCE_fastcarrier']=grp(Xf); print('TCE fast carrier',OUT['TCE_fastcarrier'],flush=True)
Xfa=F(lambda tr,i:feat2(tr,i,'fast',True))[0]; OUT['AMP_fastcarrier']=grp(Xfa); print('amp fast carrier',OUT['AMP_fastcarrier'],flush=True)
# reference saturation for amplitude-referenced input (direct burst clipped further before z_d; echo untouched)
Xa=Xfa
OUT['AMP_refclip']={}
for c in (0.15,0.10,0.05):
    # clipping applied to the direct-burst samples of the test traces, as in the TCE saturation test
    def pert(tr,i,c=c):
        t=tr.copy(); d0=d0_of(tr); t[:d0+ms(.40)]=np.clip(t[:d0+ms(.40)],-c,c); return t
    Xt=F(lambda tr,i:feat2(pert(tr,i),i,'fast',True))[0]; a=[]
    for f,an_,tr,te in folds():
        m=svm().fit(Xa[tr],y[tr]); a.append(float((m.predict(Xt[te])==y[te]).mean()*100))
    OUT['AMP_refclip'][str(c)]=float(np.mean(a)); print('AMP refclip',c,OUT['AMP_refclip'][str(c)],flush=True)
# timing + SV counts (same process, same method as the Cost table)
import time as T
rows={'TCE (estimated carrier)':(F(lambda tr,i:tce(tr,i))[0],lambda tr,i:tce(tr,i)),'TCE nominal carrier':(F(lambda tr,i:tce(tr,i,carrier='nom'))[0],lambda tr,i:tce(tr,i,carrier='nom')),
      'TCE 512-point carrier':(Xf,lambda tr,i:feat2(tr,i,'fast')),'Amp-ref 512-point carrier':(Xfa,lambda tr,i:feat2(tr,i,'fast',True)),'Amp-ref nominal carrier':(F(lambda tr,i:feat2(tr,i,'nom',True))[0],lambda tr,i:feat2(tr,i,'nom',True))}
OUT['cost']={}
for nm,(X,fn) in rows.items():
    sv=[];tt=[];tf=[]
    for f in (2,3):
        idx=np.flatnonzero(fr==f); m=svm().fit(X[idx],y[idx]); sv.append(int(m[-1].support_vectors_.shape[0]))
        for i in idx[:200]:
            a=T.perf_counter(); v=fn(W[i],i); b=T.perf_counter(); m.predict(v[None]); c=T.perf_counter(); tf.append(b-a); tt.append(c-b)
    OUT['cost'][nm]=dict(sv=sv,dim=int(X.shape[1]),ms=float(np.median(np.array(tf)+np.array(tt))*1e3)); print(nm,OUT['cost'][nm],flush=True)
json.dump(OUT,open('rev6_res.json','w'),indent=1); print('DONE')
