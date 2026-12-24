import sys, glob, os, numpy as np
sys.path.insert(0,os.path.dirname(__file__))
from load import load
from scipy.signal import hilbert
import os; G=os.environ.get('U2R_DIR','U2R/dataset/')  # path to the cloned U2R dataset folder (with trailing slash)
FS=625000.0
mats=sorted(os.listdir(G)); freqs=[50,60,70,80]; angs=[0,2,4,6,8,10]
rows=[]; W=[]; META=[]
for mi,m in enumerate(mats):
  for fi,f in enumerate(freqs):
    for ang_i,a in enumerate(angs):
      t,r,x=load(f"{G}{m}/{f}kHz/csv/{a}d.csv")
      for k in range(10):
        c=int(round((20e-3*k - t[0])*FS))           # nominal trigger sample
        lo,hi=c-int(1e-3*FS),c+int(2.5e-3*FS)
        seg_r=r[lo:hi]; seg_x=x[lo:hi]
        # tx onset
        ix=np.flatnonzero(np.abs(seg_x)>0.3)
        if len(ix)==0: continue
        tx0=lo+ix[0]
        # direct-burst onset in rx
        env=np.abs(hilbert(seg_r)); 
        d=np.flatnonzero(env>0.02)
        if len(d)==0: continue
        d0=lo+d[0]
        W.append(r[tx0:tx0+int(2.2e-3*FS)].astype(np.float32))   # rx trace from tx onset (1375 samples)
        META.append((mi,fi,ang_i,k,tx0,d0))
W=np.array([w[:1375] for w in W]); META=np.array(META)
np.savez_compressed('u2r_pulses.npz',W=W,META=META,mats=np.array(mats))
print(W.shape, META[:3], (META[:,5]-META[:,4]).mean()/FS*1e3, (META[:,5]-META[:,4]).std()/FS*1e3)
