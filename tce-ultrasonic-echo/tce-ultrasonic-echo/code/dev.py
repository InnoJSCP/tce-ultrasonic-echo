import numpy as np, pickle, itertools
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
d=np.load('u2r_pulses.npz'); M=d['META']; y=M[:,0]; fr=M[:,1]; an=M[:,2]
F=pickle.load(open('feats.pkl','rb'))
def col(keys): return np.array([np.concatenate([np.atleast_1d(f[k]) for k in keys]) for f in F])
def cv(X,freqs,C=10):
    accs=[]
    for f in freqs:
        idx=np.flatnonzero(fr==f)
        for a in range(6):
            tr=idx[an[idx]!=a]; te=idx[an[idx]==a]
            m=make_pipeline(StandardScaler(),SVC(C=C,gamma='scale')).fit(X[tr],y[tr]); accs.append((m.predict(X[te])==y[te]).mean()*100)
    return np.mean(accs)
DEV=[0,1]
sets={'amp':['amp'],'ratio':['ratio'],'phase(dphi)':['cphi','sphi'],'shape':['shape'],'spec':['spec'],'tail':['tail'],'pslope':['pslope'],'p0':['p0','p0s'],
 'phase+ratio':['cphi','sphi','ratio'],'phase+shape':['cphi','sphi','shape'],'phase+spec':['cphi','sphi','spec'],'spec+shape':['spec','shape'],
 'phase+spec+shape':['cphi','sphi','spec','shape'],'phase+spec+shape+tail':['cphi','sphi','spec','shape','tail'],'all':['ratio','cphi','sphi','shape','spec','tail','pslope','p0','p0s']}
for k,v in sets.items(): print(f"{k:26s} dev(50,60kHz) leave-angle-out acc = {cv(col(v),DEV):5.1f}")
