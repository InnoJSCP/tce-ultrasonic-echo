import numpy as np, pickle
from scipy.signal import hilbert
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
d=np.load('u2r_pulses.npz'); W=d['W']; M=d['META']; y=M[:,0]; fr=M[:,1]; an=M[:,2]; FS=625000.; FREQ=np.array([50,60,70,80])*1e3
n=len(y)
def seg(i,a,b):
    d0=M[i,5]-M[i,4]; return W[i][d0+int(a*1e-3*FS):d0+int(b*1e-3*FS)]
def ce(i,npts=32,norm=True):
    f0=FREQ[fr[i]]
    dsg=seg(i,0.02,0.22); N=1<<15; S=np.abs(np.fft.rfft(dsg*np.hanning(len(dsg)),N)); fq=np.fft.rfftfreq(N,1/FS)
    k=(fq>f0-8e3)&(fq<f0+8e3); fh=fq[k][np.argmax(S[k])]
    td=np.arange(len(dsg))/FS; zd=(dsg*np.exp(-2j*np.pi*fh*td)).sum()
    e=seg(i,0.55,1.05); te=np.arange(len(e))/FS
    a=hilbert(e)*np.exp(-2j*np.pi*fh*te)*np.exp(-1j*np.angle(zd))     # ToF/phase-referenced complex envelope
    # smooth by block-averaging to npts
    a=a[:len(a)//npts*npts].reshape(npts,-1).mean(1)
    s=np.abs(a).max() if norm else 1.0
    return np.concatenate([a.real/s,a.imag/s,[np.log(np.abs(a).max()+1e-9)]]) if norm else np.concatenate([a.real,a.imag])
CE=np.array([ce(i) for i in range(n)]); CEn=np.array([ce(i,norm=False) for i in range(n)])
# raw aligned to direct-burst onset (ToF-referenced raw window)
RAWA=np.array([seg(i,0.55,1.05)[:312] for i in range(n)]); RAWT=np.array([W[i][600:1100] for i in range(n)])
def cv(X,freqs,C=10):
    r=[]
    for f in freqs:
        idx=np.flatnonzero(fr==f)
        for a in range(6):
            tr=idx[an[idx]!=a]; te=idx[an[idx]==a]
            r.append((make_pipeline(StandardScaler(),SVC(C=C,gamma='scale')).fit(X[tr],y[tr]).predict(X[te])==y[te]).mean()*100)
    return np.mean(r)
for nm,X in (('CE scale-free + logamp',CE),('CE absolute',CEn),('raw ToF-aligned',RAWA),('raw trigger-ref',RAWT)):
    print(f"{nm:26s}", [round(cv(X,[0,1],C),1) for C in (1,10,100)])
pickle.dump((CE,CEn,RAWA),open('ce.pkl','wb'))
