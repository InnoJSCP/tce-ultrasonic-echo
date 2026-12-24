# REVIEW ROUND 2 ANALYSES (recorded U2R echoes only). Frozen design: SVM C=10, gamma=scale, standardised inputs.
import numpy as np, json, time, warnings; warnings.filterwarnings('ignore')
src=open('rev.py').read(); ns={'__name__':'rev'}
exec(src[:src.index("def bug(tr)")],ns)
globals().update({k:ns[k] for k in ('np','W','M','y','fr','an','FS','n','FREQ','d0_of','shift','tce','core','blk','F','folds','grouped','svm','boot','ms','hilbert')} if 'boot' in ns else {k:ns[k] for k in ('W','M','y','fr','an','FS','n','FREQ','d0_of','shift','tce','core','blk','F','folds','grouped','svm','ms','hilbert')})
OUT={}; T0=time.time()
def P(*a): print(*a,round(time.time()-T0),flush=True)
def save(): json.dump(OUT,open('rev3_res.json','w'),indent=1)
# ---- exact fold scores (unrounded) for Table 3 means ----
R=json.load(open('final_res.json')); R3=json.load(open('final3_res.json'))
def fl(v): v=np.array(v); return v.reshape(-1,12).mean(0)
OUT['fold_exact']={k:[float(x) for x in fl(v['B']['none_0'])] for k,v in R.items()}
OUT['fold_exact']['TCE-D+SVM']=[float(x) for x in fl(R3['B']['TCE-D+SVM (phase-free variant)']['none'])]
OUT['mean_exact']={k:float(np.mean(v)) for k,v in OUT['fold_exact'].items()}
P('means',{k:round(v,3) for k,v in OUT['mean_exact'].items()}); save()
# ---- raw feature builders ----
def rawA(tr,i):
    d0=d0_of(tr); return tr[d0+ms(.55):d0+ms(1.5)]
def rawT(tr,i): return tr[600:1100]
PAD=256
def shift_zp(tr,tau):
    p=np.concatenate([np.zeros(PAD),tr,np.zeros(PAD)]); f=np.fft.rfftfreq(len(p),1/FS)
    return np.fft.irfft(np.fft.rfft(p)*np.exp(-2j*np.pi*f*tau),len(p))[PAD:-PAD]
def shift_circ(tr,tau): return shift(tr,tau,'rigid',0)
KEYS={'TCE':lambda tr,i:tce(tr,i),'ToF-aligned raw SVM':rawA,'trigger raw SVM':rawT}
def evaluate(pert,label):
    base={k:F(fn)[0] for k,fn in KEYS.items()}
    tests={}
    for k,fn in KEYS.items(): tests[k]=F(fn,pert)
    out={}
    for k in KEYS:
        out[k]=grouped(base[k],{'t':tests[k]})['t']
    return out
# ---------- E1: fractional-sample rigid shifts, zero-padded and circular; same alignment for both SVMs ----------
E1={}
for s in (0.25,0.5,0.75,1.5,2.5):
    tau=s/FS
    E1[f'zp_{s}']=evaluate(lambda tr,i,tau=tau:shift_zp(tr,tau),f'zp {s}'); P('E1 zp',s,E1[f'zp_{s}'])
    E1[f'circ_{s}']=evaluate(lambda tr,i,tau=tau:shift_circ(tr,tau),f'circ {s}'); P('E1 circ',s,E1[f'circ_{s}'])
for s in (1,2,4):
    sig=s*1e-6
    E1[f'jit_zp_{s}']=evaluate(lambda tr,i,sig=sig:shift_zp(tr,float(np.random.RandomState(8000+i).normal(0,sig))),f'jit {s}'); P('E1 jit zp',s,E1[f'jit_zp_{s}'])
E1['none']=evaluate(lambda tr,i:tr,'none'); P('E1 none',E1['none'])
OUT['E1']=E1; save()
# ---------- E2: normalisation vs gain (receiver gain / reflectivity scaling of the whole trace) ----------
def dref(tr,i):
    d0,fh,zd,z0,e=core(tr,i); zr=blk(z0*np.exp(-1j*np.angle(zd)))/ (np.abs(zd)/ms(.2)); return np.concatenate([zr.real,zr.imag])
V2={'TCE (frozen)':lambda tr,i:tce(tr,i),'TCE no log-amplitude':lambda tr,i:tce(tr,i,'nolog'),'TCE unnormalised':lambda tr,i:tce(tr,i,'nonorm'),'TCE direct-burst-amplitude-normalised':dref,'ToF-aligned raw SVM':rawA,'trigger raw SVM':rawT}
base2={k:F(fn)[0] for k,fn in V2.items()}
E2={}
for g in (1.0,0.5,0.7,1.4,2.0):
    t={k:F(fn,(lambda tr,i,g=g:tr*g)) for k,fn in V2.items()}
    E2[str(g)]={k:grouped(base2[k],{'t':t[k]})['t'] for k in V2}; P('E2 gain',g,E2[str(g)])
OUT['E2']=E2; save()
# development-carrier accuracy of the variants (50 and 60 kHz)
E2d={}
for k,fn in V2.items():
    X=base2[k]; E2d[k]=grouped(X,{'t':(X,np.zeros(n,bool))},fs=(0,1))['t']
OUT['E2_dev']=E2d; P('E2 dev',E2d); save()
# ---------- E3: direct-burst phase contribution with fold-level paired interval ----------
rng=np.random.default_rng(1)
def bootd(d,B=20000):
    d=np.array(d).reshape(2,6); ix=rng.integers(0,6,(B,2,6)); m=np.stack([d[0][ix[:,0]],d[1][ix[:,1]]],1).mean((1,2)); return [float(np.percentile(m,2.5)),float(np.percentile(m,97.5))]
def foldacc(X):
    a=[]
    for f,an_,tr,te in folds():
        m=svm().fit(X[tr],y[tr]); a.append(float((m.predict(X[te])==y[te]).mean()*100))
    return np.array(a)
Xfull=F(lambda tr,i:tce(tr,i))[0]; Xnoref=F(lambda tr,i:tce(tr,i,'noref'))[0]; Xmag=F(lambda tr,i:tce(tr,i,'mag'))[0]
af,an_,am=foldacc(Xfull),foldacc(Xnoref),foldacc(Xmag)
E3={'full':float(af.mean()),'noref':float(an_.mean()),'mag':float(am.mean()),'phase_ref_gain':float((af-an_).mean()),'phase_ref_gain_ci':bootd(af-an_),'phase_ref_wins':int((af>an_).sum()),'phase_ref_ties':int((af==an_).sum()),
    'tof_gain_over_mag':float((an_-am).mean()),'tof_gain_ci':bootd(an_-am),'tce_vs_tofsvm':None}
OUT['E3']=E3; P('E3',E3); save()
print('DONE')
