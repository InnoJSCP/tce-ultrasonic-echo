import numpy as np, pickle
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
d=np.load('u2r_pulses.npz'); W=d['W']; M=d['META']; y=M[:,0]; fr=M[:,1]; an=M[:,2]
RAW=np.array([W[i][600:1100] for i in range(len(y))])
F=pickle.load(open('feats.pkl','rb'))
PS=np.array([np.concatenate([[f['cphi'],f['sphi']],f['shape']]) for f in F])
def cv(mk,X,freqs):
    a_=[]
    for f in freqs:
        idx=np.flatnonzero(fr==f)
        for a in range(6):
            tr=idx[an[idx]!=a]; te=idx[an[idx]==a]; a_.append((mk().fit(X[tr],y[tr]).predict(X[te])==y[te]).mean()*100)
    return np.mean(a_)
for C in (1,10,100):
  for g in ('scale',):
    print('raw SVM C',C, round(cv(lambda:make_pipeline(StandardScaler(),SVC(C=C,gamma=g)),RAW,[0,1]),1), ' phase+shape SVM C',C, round(cv(lambda:make_pipeline(StandardScaler(),SVC(C=C,gamma=g)),PS,[0,1]),1))
print('raw RF',round(cv(lambda:RandomForestClassifier(200,random_state=0),RAW,[0,1]),1),'ps RF',round(cv(lambda:RandomForestClassifier(200,random_state=0),PS,[0,1]),1))
