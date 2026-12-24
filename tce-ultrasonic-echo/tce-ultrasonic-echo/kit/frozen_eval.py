#!/usr/bin/env python3
"""Frozen evaluation of TCE, amplitude-referenced TCE, TCE-D and raw-window baselines on NEW recordings.
Usage:  python3 frozen_eval.py manifest.csv config.json  [--out results]
        python3 frozen_eval.py --selftest_u2r u2r_pulses.npz      (reproduces the U2R numbers of the letter)
manifest.csv columns: file,material,carrier_hz,group,session,gain   (file = .npy 1-D received trace; group = specimen index or session id used as the held-out unit)
Everything below is fixed BEFORE the new data are looked at (see PREREGISTRATION.md); do not edit after the first run."""
import sys, json, csv, itertools, numpy as np
from scipy.signal import hilbert
from scipy.stats import wilcoxon
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
CFG=dict(fs=625000.,onset_skip=100,onset_len=900,onset_thr=0.02,direct=[0.02,0.22],echo=[0.55,1.5],trig=[600,1100],carrier_tol=8e3,nfft=1<<15,
         blocks=48,svm_C=10.,delay_us=[3.2],fractional=[0.5],gains=[0.5,0.7,1.4,2.0],boot=20000,seed=1,differential_start_ms=0.40)
def ms(t,fs): return int(t*1e-3*fs)
def d0_of(tr,c): env=np.abs(hilbert(tr[:c['onset_len']])); return c['onset_skip']+int(np.flatnonzero(env[c['onset_skip']:]>c['onset_thr'])[0])
def zshift(tr,tau,fs,start=None,pad=256):
    p=np.concatenate([np.zeros(pad),tr,np.zeros(pad)]); f=np.fft.rfftfreq(len(p),1/fs); s=np.fft.irfft(np.fft.rfft(p)*np.exp(-2j*np.pi*f*tau),len(p))[pad:-pad]
    if start is None: return s
    o=tr.copy(); o[start:]=s[start:]; return o
def core(tr,f0,c):
    fs=c['fs']; d0=d0_of(tr,c); dsg=tr[d0+ms(c['direct'][0],fs):d0+ms(c['direct'][1],fs)]
    S=np.abs(np.fft.rfft(dsg*np.hanning(len(dsg)),c['nfft'])); fq=np.fft.rfftfreq(c['nfft'],1/fs); k=(fq>f0-c['carrier_tol'])&(fq<f0+c['carrier_tol']); fh=fq[k][np.argmax(S[k])]
    zd=(dsg*np.exp(-2j*np.pi*fh*np.arange(len(dsg))/fs)).sum(); e=tr[d0+ms(c['echo'][0],fs):d0+ms(c['echo'][1],fs)]
    z=hilbert(e)*np.exp(-2j*np.pi*fh*np.arange(len(e))/fs)*np.exp(-1j*np.angle(zd)); nb=c['blocks']; zz=z[:len(z)//nb*nb].reshape(nb,-1).mean(1)
    return d0,zd,zz,e,len(dsg)
def f_tce(tr,f0,c):
    d0,zd,zz,e,L=core(tr,f0,c); s=np.abs(zz).max(); return np.concatenate([zz.real/s,zz.imag/s,[np.log(s+1e-9)]])
def f_amp(tr,f0,c):
    d0,zd,zz,e,L=core(tr,f0,c); zz=zz/(np.abs(zd)/L); return np.concatenate([zz.real,zz.imag])
def f_tced(tr,f0,c):
    fs=c['fs']; d0=d0_of(tr,c); envf=np.abs(hilbert(tr)); a=d0+ms(c['echo'][0],fs); b=d0+ms(c['echo'][1],fs); Me=envf[a:b].max(); r0=d0+ms(0.45,fs)
    ons=r0+int(np.flatnonzero(envf[r0:b]>0.5*Me)[0]); s0=ons-ms(.04,fs); s1=ons+ms(.90,fs)
    if s1>len(tr) or s0<0: raise ValueError('window outside record')
    e=tr[s0:s1]; env=np.abs(hilbert(e)); shape=np.interp(np.linspace(0,len(env)-1,48),np.arange(len(env)),env)/env.max()
    sp=np.abs(np.fft.rfft(e*np.hanning(len(e)),2048)); fq=np.fft.rfftfreq(2048,1/fs); k=(fq>f0-10e3)&(fq<f0+10e3); sp=sp[k]/np.linalg.norm(sp[k]); sp=np.interp(np.linspace(0,len(sp)-1,16),np.arange(len(sp)),sp)
    return np.concatenate([shape,[np.log(env.max())],sp])
def f_rawA(tr,f0,c): d0=d0_of(tr,c); fs=c['fs']; return tr[d0+ms(c['echo'][0],fs):d0+ms(c['echo'][1],fs)]
def f_rawT(tr,f0,c): return tr[c['trig'][0]:c['trig'][1]]
FEATS={'TCE':f_tce,'TCE-amp':f_amp,'TCE-D':f_tced,'ToF-aligned raw SVM':f_rawA,'trigger raw SVM':f_rawT}
def build(W,F0,fn,c,pert=lambda tr,i:tr):
    X=[];bad=[]
    for i,tr in enumerate(W):
        try: X.append(fn(pert(tr,i),F0[i],c)); bad.append(False)
        except Exception: X.append(None); bad.append(True)
    ok=[x for x in X if x is not None]; dim=len(ok[0]); X=np.array([x if x is not None else np.zeros(dim) for x in X]); return X,np.array(bad)
def clf(c,rf=False): return RandomForestClassifier(200,random_state=0) if rf else make_pipeline(StandardScaler(),SVC(C=c['svm_C'],gamma='scale'))
def folds(carrier,group):
    for ca in np.unique(carrier):
        for g in np.unique(group[carrier==ca]):
            te=np.flatnonzero((carrier==ca)&(group==g)); tr=np.flatnonzero((carrier==ca)&(group!=g)); yield ca,g,tr,te
def evaluate(W,y,carrier,group,c,F0=None):
    F0=carrier if F0 is None else F0; R={}; XS={k:build(W,F0,fn,c)[0] for k,fn in FEATS.items()}
    fl=list(folds(carrier,group)); R['folds']=[(float(ca),str(g)) for ca,g,_,_ in fl]
    def acc(k,Xt=None,bad=None,scale=None):
        a=[]
        for ca,g,tr,te in fl:
            m=clf(c).fit(XS[k][tr],y[tr]); Xte=(XS[k] if Xt is None else Xt)[te]; p=m.predict(Xte)==y[te]
            if bad is not None: p=p&~bad[te]
            a.append(float(p.mean()*100))
        return a
    R['clean']={k:acc(k) for k in FEATS}
    rng=np.random.default_rng(c['seed']); cs=np.unique(carrier)
    def boot(v):
        idx={ca:[j for j,(cc,_) in enumerate(R['folds']) if cc==ca] for ca in cs}; v=np.array(v); m=[]
        for _ in range(c['boot']): m.append(np.mean([v[rng.choice(idx[ca],len(idx[ca]))].mean() for ca in cs]))
        return [float(np.percentile(m,2.5)),float(np.percentile(m,97.5))]
    R['summary']={k:dict(mean=float(np.mean(v)),ci=boot(v)) for k,v in R['clean'].items()}
    ref=np.array(R['clean']['ToF-aligned raw SVM']); R['vs_ToF_aligned']={}
    for k in FEATS:
        if k=='ToF-aligned raw SVM': continue
        d=np.array(R['clean'][k])-ref; p=float(wilcoxon(np.array(R['clean'][k]),ref,mode='exact').pvalue) if len(d)>=6 and np.any(d!=0) else None
        R['vs_ToF_aligned'][k]=dict(diff=float(d.mean()),ci=boot(d),wilcoxon_exact_p=p,wins=int((d>0).sum()),n=len(d))
    R['gain']={}
    for g in c['gains']:
        R['gain'][str(g)]={k:float(np.mean(acc(k,build(W,F0,fn,c,lambda tr,i,g=g:tr*g)[0]))) for k,fn in FEATS.items()}
    R['delay']={}
    for us in c['delay_us']:
        for mode in ('rigid','diff'):
            def pert(tr,i,us=us,mode=mode):
                s=zshift(tr,us*1e-6,c['fs'],None if mode=='rigid' else d0_of(tr,c)+ms(c['differential_start_ms'],c['fs'])); return s
            R['delay'][f'{mode}_{us}us']={}
            for k,fn in FEATS.items():
                Xt,bad=build(W,F0,fn,c,pert); R['delay'][f'{mode}_{us}us'][k]=float(np.mean(acc(k,Xt,bad)))
    R['fractional_samples']={}
    for fs_ in c['fractional']:
        tau=fs_/c['fs']; R['fractional_samples'][str(fs_)]={k:float(np.mean(acc(k,*build(W,F0,fn,c,lambda tr,i:zshift(tr,tau,c['fs']))))) for k,fn in FEATS.items()}
    return R
def tex_tables(R,name='results'):
    L=["\\begin{tabular}{lcc}\\toprule Method & Mean (\\%) & 95\\% interval\\\\\\midrule"]
    for k,v in R['summary'].items(): L.append(f"{k} & {v['mean']:.1f} & {v['ci'][0]:.1f}--{v['ci'][1]:.1f}\\\\")
    L.append("\\bottomrule\\end{tabular}"); open(name+'_table.tex','w').write('\n'.join(L)+'\n')
def load_manifest(path):
    rows=list(csv.DictReader(open(path))); import os; base=os.path.dirname(os.path.abspath(path))
    W=np.array([np.load(os.path.join(base,r['file'])) for r in rows]); mats=sorted({r['material'] for r in rows}); y=np.array([mats.index(r['material']) for r in rows])
    return W,y,np.array([float(r['carrier_hz']) for r in rows]),np.array([r['group'] for r in rows]),mats
if __name__=='__main__':
    c=dict(CFG); out='results'
    if '--out' in sys.argv: out=sys.argv[sys.argv.index('--out')+1]
    if sys.argv[1]=='--selftest_u2r':
        d=np.load(sys.argv[2]); W=d['W']; M=d['META']; y=M[:,0]; fr=M[:,1]; an=M[:,2]; F=np.array([50,60,70,80])*1e3; sel=fr>=2
        c.update(delay_us=[3.2],fractional=[0.5],boot=2000); R=evaluate(W[sel],y[sel],F[fr[sel]],an[sel].astype(str),c)
    else:
        c.update(json.load(open(sys.argv[2]))); W,y,car,grp,mats=load_manifest(sys.argv[1]); R=evaluate(W,y,car,grp,c)
    json.dump(R,open(out+'.json','w'),indent=1); tex_tables(R,out)
    for k,v in R['summary'].items(): print(f"{k:24s} {v['mean']:5.1f}  [{v['ci'][0]:.1f}, {v['ci'][1]:.1f}]")
