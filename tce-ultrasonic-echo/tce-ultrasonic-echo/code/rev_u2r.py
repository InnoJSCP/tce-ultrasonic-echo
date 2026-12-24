# Re-implementation of the original U2R pipeline (Kono et al., ICASSP 2024) under the same leave-one-angle-out protocol on 70/80 kHz.
# Their description: cross-correlation of transmitted and received signals to isolate the reflected wave (256 samples), STFT (Hann, 1024), dB values as features, AutoGluon (models <= 120 s).
import numpy as np, json, os, sys, time, warnings, shutil; warnings.filterwarnings('ignore')
import pandas as pd
sys.path.insert(0,'.'); from load import load
from scipy.signal import hilbert
import os; G=os.environ.get('U2R_DIR','U2R/dataset/'); FS=625000.  # G: cloned U2R dataset folder, trailing slash
d=np.load('u2r_pulses.npz'); M=d['META']; mats=sorted(os.listdir(G)); freqs=[50,60,70,80]; angs=[0,2,4,6,8,10]
X=[];Y=[];FR=[];AN=[]
for mi,m in enumerate(mats):
    for fi in (2,3):
        for ang_i,a in enumerate(angs):
            t,r,x=load(f"{G}{m}/{freqs[fi]}kHz/csv/{a}d.csv")
            for row in M[(M[:,0]==mi)&(M[:,1]==fi)&(M[:,2]==ang_i)]:
                tx0=row[4]; rx=r[tx0:tx0+1375]; tx=x[tx0:tx0+1375]
                on=np.flatnonzero(np.abs(tx)>0.3); b=tx[on[0]:on[-1]+1]                       # transmitted burst
                c=np.abs(hilbert(np.correlate(rx,b,'valid'))); d0=row[5]-row[4]; lo=d0+int(.40e-3*FS)   # search after the direct wave
                lag=lo+int(np.argmax(c[lo:len(c)])); seg=rx[lag:lag+256]
                if len(seg)<256: seg=np.pad(seg,(0,256-len(seg)))
                S=np.abs(np.fft.rfft(np.pad(seg*np.hanning(256),(0,768))))                        # 1024-point frame
                X.append(20*np.log10(S+1e-9)); Y.append(mi); FR.append(fi); AN.append(ang_i)
X=np.array(X);Y=np.array(Y);FR=np.array(FR);AN=np.array(AN); print(X.shape,flush=True)
from autogluon.tabular import TabularPredictor
res={'folds':[]}; t0=time.time()
for f in (2,3):
    for a in range(6):
        tr=(FR==f)&(AN!=a); te=(FR==f)&(AN==a)
        dtr=pd.DataFrame(X[tr]); dtr['label']=Y[tr]; dte=pd.DataFrame(X[te])
        p='ag_tmp'; shutil.rmtree(p,ignore_errors=True)
        pr=TabularPredictor(label='label',path=p,verbosity=0).fit(dtr,time_limit=120)
        acc=float((pr.predict(dte).values==Y[te]).mean()*100); res['folds'].append(acc); print(f,a,acc,round(time.time()-t0),flush=True)
        json.dump(res,open('rev_u2r.json','w'))
res['mean']=float(np.mean(res['folds'])); json.dump(res,open('rev_u2r.json','w')); print('DONE',res['mean'],flush=True)
