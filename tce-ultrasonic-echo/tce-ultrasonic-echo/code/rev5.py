import numpy as np, json, warnings; warnings.filterwarnings('ignore')
src=open('rev.py').read(); ns={'__name__':'rev'}; exec(src[:src.index("def bug(tr)")],ns)
W,y,fr,an,n,core,blk,F,folds,svm,ms=[ns[k] for k in ('W','y','fr','an','n','core','blk','F','folds','svm','ms')]
def drefn(tr,i,carrier='est'):
    d0,fh,zd,z0,e=core(tr,i,None,carrier); zr=blk(z0*np.exp(-1j*np.angle(zd)))/(np.abs(zd)/ms(.2)); return np.concatenate([zr.real,zr.imag])
X=F(lambda tr,i:drefn(tr,i,'nom'))[0]
a=[]
for f,an_,tr,te in folds():
    m=svm().fit(X[tr],y[tr]); a.append(float((m.predict(X[te])==y[te]).mean()*100))
print('nominal-carrier dref',np.mean(a)); json.dump({'nominal':float(np.mean(a)),'folds':a},open('rev5_res.json','w'))
