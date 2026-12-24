import numpy as np
from scipy.signal import hilbert
d=np.load('u2r_pulses.npz'); W=d['W']; M=d['META']; FS=625000.; FREQ=np.array([50,60,70,80])*1e3
n=len(W)
def seg(i,a,b):
    d0=M[i,5]-M[i,4]; return W[i][d0+int(a*1e-3*FS):d0+int(b*1e-3*FS)]
def feats(i):
    f0=FREQ[M[i,1]]
    dsg=seg(i,0.02,0.22); esg=seg(i,0.55,1.05)
    # frequency estimate from direct burst (zero-padded FFT)
    N=1<<15; S=np.abs(np.fft.rfft(dsg*np.hanning(len(dsg)),N)); fr=np.fft.rfftfreq(N,1/FS)
    k=(fr>f0-8e3)&(fr<f0+8e3); fh=fr[k][np.argmax(S[k])]
    tt=np.arange(len(esg))/FS; td=np.arange(len(dsg))/FS
    ze=(esg*np.exp(-2j*np.pi*fh*tt)).sum(); zd=(dsg*np.exp(-2j*np.pi*fh*td)).sum()
    dphi=np.angle(ze/zd); ratio=abs(ze)/abs(zd)
    env=np.abs(hilbert(esg)); shape=np.interp(np.linspace(0,len(env)-1,24),np.arange(len(env)),env/env.max())
    spec=np.abs(np.fft.rfft(esg,2048)); fs_=np.fft.rfftfreq(2048,1/FS); kk=(fs_>f0-10e3)&(fs_<f0+10e3)
    sp=spec[kk]; sp=np.interp(np.linspace(0,len(sp)-1,16),np.arange(len(sp)),sp/np.linalg.norm(sp))
    tail=seg(i,1.05,1.5); tl=(tail**2).sum()/(esg**2).sum()
    # within-echo phase slope (instantaneous frequency offset) & phase at echo onset
    ph=np.unwrap(np.angle(hilbert(esg)*np.exp(-2j*np.pi*f0*tt)))
    m0=int(len(ph)*0.3); m1=int(len(ph)*0.6)
    return dict(amp=env.max(), ratio=ratio, cphi=np.cos(dphi), sphi=np.sin(dphi), shape=shape, spec=sp, tail=tl,
                pslope=np.polyfit(tt[m0:m1],ph[m0:m1],1)[0]/1e3, p0=np.cos(ph[m0]), p0s=np.sin(ph[m0]))
F=[feats(i) for i in range(n)]
import pickle; pickle.dump(F,open('feats.pkl','wb')); print('ok',len(F))
