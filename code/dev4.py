import numpy as np
exec(open('dev3.py').read().split("CE=np.array")[0])
def ce2(i,a,b,npts=48):
    f0=FREQ[fr[i]]
    dsg=seg(i,0.02,0.22); N=1<<15; S=np.abs(np.fft.rfft(dsg*np.hanning(len(dsg)),N)); fq=np.fft.rfftfreq(N,1/FS)
    k=(fq>f0-8e3)&(fq<f0+8e3); fh=fq[k][np.argmax(S[k])]
    td=np.arange(len(dsg))/FS; zd=(dsg*np.exp(-2j*np.pi*fh*td)).sum()
    e=seg(i,a,b); te=np.arange(len(e))/FS
    z=hilbert(e)*np.exp(-2j*np.pi*fh*te)*np.exp(-1j*np.angle(zd)); z=z[:len(z)//npts*npts].reshape(npts,-1).mean(1)
    s=np.abs(z).max(); return np.concatenate([z.real/s,z.imag/s,[np.log(s+1e-9)]])
def cv(X,freqs,C=10):
    r=[]
    for f in freqs:
        idx=np.flatnonzero(fr==f)
        for a in range(6):
            tr=idx[an[idx]!=a]; te=idx[an[idx]==a]
            r.append((make_pipeline(StandardScaler(),SVC(C=C,gamma='scale')).fit(X[tr],y[tr]).predict(X[te])==y[te]).mean()*100)
    return np.mean(r)
for b in (1.05,1.2,1.35,1.5):
    CEw=np.array([ce2(i,0.55,b) for i in range(n)]); RAWw=np.array([seg(i,0.55,b) for i in range(n)])
    print(f"window to d0+{b} ms: CE {cv(CEw,[0,1]):.1f}   raw ToF-aligned {cv(RAWw,[0,1]):.1f}   (len {RAWw.shape[1]})", flush=True)
