# DEVELOPMENT ONLY (50/60 kHz): onset-referenced, phase-free variants for differential-delay robustness
import numpy as np, time
src=open('final.py').read(); ns={}
exec(src[:src.index("t0=time.time(); FE={}")],ns)
globals().update({k:ns[k] for k in ('W','M','y','fr','an','FS','n','d0_of','shift','FREQ','SVC','StandardScaler','make_pipeline')})
from scipy.signal import hilbert
def featsD(i,tr):
    d0=d0_of(tr); f0=FREQ[fr[i]]
    env_full=np.abs(hilbert(tr))
    a=d0+int(.55e-3*FS); b=d0+int(1.5e-3*FS); Me=env_full[a:b].max()
    r0=d0+int(.45e-3*FS); ons=r0+int(np.flatnonzero(env_full[r0:b]>0.5*Me)[0])
    s0=ons-int(.04e-3*FS); s1=ons+int(.90e-3*FS); e=tr[s0:s1]; z=hilbert(e); env=np.abs(z)
    shape=np.interp(np.linspace(0,len(env)-1,48),np.arange(len(env)),env)/env.max()
    sp=np.abs(np.fft.rfft(e*np.hanning(len(e)),2048)); fq=np.fft.rfftfreq(2048,1/FS); k=(fq>f0-10e3)&(fq<f0+10e3); sp=sp[k]/np.linalg.norm(sp[k]); sp=np.interp(np.linspace(0,len(sp)-1,16),np.arange(len(sp)),sp)
    te=np.arange(len(e))/FS; ph=np.unwrap(np.angle(z*np.exp(-2j*np.pi*f0*te)))
    p0=int(.05e-3*FS)+int(.04e-3*FS); p1=p0+int(.25e-3*FS); c=np.polyfit(te[p0:p1]-te[p0],ph[p0:p1],2)
    spacing=(ons-d0)/FS*1e6
    return dict(V1=np.concatenate([shape,[np.log(env.max())]]),V2=np.concatenate([shape,[np.log(env.max())],sp]),V3=np.concatenate([shape,[np.log(env.max())],sp,[c[0]*1e-6,c[1]*1e-3]]),spacing=spacing)
def build(mode,tau):
    out={'V1':[],'V2':[],'V3':[],'spacing':[]}
    for i in range(n):
        tr=W[i].copy()
        if mode!='none': tr=shift(tr,tau,mode,d0_of(W[i]))
        f=featsD(i,tr)
        for k in out: out[k].append(f[k])
    return {k:np.array(v) for k,v in out.items()}
t0=time.time(); P={('none',0):build('none',0)}
for tau in (3.2e-6,6.4e-6): P[('diff',tau)]=build('diff',tau)
print('built',round(time.time()-t0),flush=True)
sp=P[('none',0)]['spacing']; print('spacing us clean: mean %.1f std %.2f ; by carrier'%(sp.mean(),sp.std()),[round(sp[fr==f].mean(),1) for f in range(4)])
for tau in (3.2e-6,6.4e-6): print('spacing us diff',tau,round(P[('diff',tau)]['spacing'].mean(),1))
def cv(key,pk,freqs=(0,1),C=10):
    r=[]
    for f in freqs:
        idx=np.flatnonzero(fr==f)
        for a in range(6):
            tr=idx[an[idx]!=a]; te=idx[an[idx]==a]
            m=make_pipeline(StandardScaler(),SVC(C=C,gamma='scale')).fit(P[('none',0)][key][tr],y[tr]); r.append((m.predict(P[pk][key][te])==y[te]).mean()*100)
    return np.mean(r)
for key in ('V1','V2','V3'):
    print(key,'dev grouped: clean %.1f | diff3.2 %.1f | diff6.4 %.1f'%(cv(key,('none',0)),cv(key,('diff',3.2e-6)),cv(key,('diff',6.4e-6))),flush=True)
