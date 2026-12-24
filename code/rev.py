# REVISION ANALYSES (reviewer points M1-M10). Design frozen; all SVMs C=10, gamma=scale, standardised inputs.
import numpy as np, json, time, warnings; warnings.filterwarnings('ignore')
from scipy.signal import hilbert
from scipy.stats import wilcoxon
src=open('final.py').read(); ns={}
exec(src[:src.index("t0=time.time(); FE={}")],ns)
exec(src[src.index("class Hybrid"):src.index("MODELS=[")],ns)
W,M,y,fr,an,FS,n,FREQ=ns['W'],ns['M'],ns['y'],ns['fr'],ns['an'],ns['FS'],ns['n'],ns['FREQ']
d0_of,shift=ns['d0_of'],ns['shift']; SVC,StandardScaler,make_pipeline,RF=ns['SVC'],ns['StandardScaler'],ns['make_pipeline'],ns['RandomForestClassifier']
torch=ns['torch']; torch.set_num_threads(1)
OUT={}; T0=time.time()
def ms(v): return int(v*1e-3*FS)
DM=(M[:,5]-M[:,4]).astype(int)
def core(tr,i,d0=None,carrier='est'):
    if d0 is None: d0=d0_of(tr)
    f0=FREQ[fr[i]]; dsg=tr[d0+ms(.02):d0+ms(.22)]
    if carrier=='est':
        N=1<<15; S=np.abs(np.fft.rfft(dsg*np.hanning(len(dsg)),N)); fq=np.fft.rfftfreq(N,1/FS); k=(fq>f0-8e3)&(fq<f0+8e3); fh=fq[k][np.argmax(S[k])]
    else: fh=f0
    td=np.arange(len(dsg))/FS; zd=(dsg*np.exp(-2j*np.pi*fh*td)).sum()
    a,b=d0+ms(.55),d0+ms(1.5); e=tr[a:b]; te=np.arange(len(e))/FS
    z0=hilbert(e)*np.exp(-2j*np.pi*fh*te); return d0,fh,zd,z0,e
def blk(z): return z[:len(z)//48*48].reshape(48,-1).mean(1)
def tce(tr,i,var='full',d0=None,carrier='est'):
    d0,fh,zd,z0,e=core(tr,i,d0,carrier); zr=blk(z0*np.exp(-1j*np.angle(zd))); zn=blk(z0); s=np.abs(zr).max(); L=[np.log(s+1e-9)]
    if var=='full': return np.concatenate([zr.real/s,zr.imag/s,L])
    if var=='noref': return np.concatenate([zn.real/s,zn.imag/s,L])
    if var=='re': return np.concatenate([zr.real/s,L])
    if var=='im': return np.concatenate([zr.imag/s,L])
    if var=='nolog': return np.concatenate([zr.real/s,zr.imag/s])
    if var=='nonorm': return np.concatenate([zr.real,zr.imag])
    if var=='mag': return np.concatenate([np.abs(zr)/s,L])
    if var=='selfref':
        zs=zn*np.exp(-1j*np.angle(zn[np.argmax(np.abs(zn))])); return np.concatenate([zs.real/s,zs.imag/s,L])
def tced(tr,i,var='full',ret_on=False):
    d0=d0_of(tr); f0=FREQ[fr[i]]; envf=np.abs(hilbert(tr)); a=d0+ms(.55); b=d0+ms(1.5); Me=envf[a:b].max(); r0=d0+ms(.45)
    ons=r0+int(np.flatnonzero(envf[r0:b]>0.5*Me)[0])
    if ret_on: return ons
    s0,s1=(ons-ms(.04),ons+ms(.90)) if var!='noonset' else (a,b)
    if s1>len(tr) or s0<0: raise ValueError('window')
    e=tr[s0:s1]; z=hilbert(e); env=np.abs(z); mx=env.max(); sh=np.interp(np.linspace(0,len(env)-1,48),np.arange(len(env)),env)
    sp=np.abs(np.fft.rfft(e*np.hanning(len(e)),2048)); fq=np.fft.rfftfreq(2048,1/FS); k=(fq>f0-10e3)&(fq<f0+10e3); sp=sp[k]/np.linalg.norm(sp[k]); sp=np.interp(np.linspace(0,len(sp)-1,16),np.arange(len(sp)),sp)
    L=[np.log(mx)]
    if var in('full','noonset'): return np.concatenate([sh/mx,L,sp])
    if var=='nospec': return np.concatenate([sh/mx,L])
    if var=='nolog': return np.concatenate([sh/mx,sp])
    if var=='nonorm': return np.concatenate([sh,sp])
    if var=='withphase':
        dsg=tr[d0+ms(.02):d0+ms(.22)]; td=np.arange(len(dsg))/FS; zd=(dsg*np.exp(-2j*np.pi*f0*td)).sum(); te=(np.arange(len(e))+s0-d0)/FS
        zz=blk(z*np.exp(-2j*np.pi*f0*te)*np.exp(-1j*np.angle(zd))); return np.concatenate([zz.real/mx,zz.imag/mx,L,sp])
PERT={'none':lambda tr,i:tr,'rigid':lambda tr,i:shift(tr,3.2e-6,'rigid',d0_of(tr)),'diff':lambda tr,i:shift(tr,3.2e-6,'diff',d0_of(tr))}
TESTF=(2,3)
def folds(fs=TESTF):
    for f in fs:
        idx=np.flatnonzero(fr==f)
        for a in range(6): yield f,a,idx[an[idx]!=a],idx[an[idx]==a]
def F(fn,pert='none',**kw):
    o=[]
    for i in range(n):
        try: o.append(fn(PERT[pert](W[i],i) if isinstance(pert,str) else pert(W[i],i),i,**kw))
        except Exception: o.append(None)
    d=len(next(v for v in o if v is not None)); bad=np.array([v is None or not np.all(np.isfinite(v)) for v in o]); X=np.array([np.zeros(d) if b else v for v,b in zip(o,bad)]); return X,bad
def svm(): return make_pipeline(StandardScaler(),SVC(C=10,gamma='scale'))
def grouped(Xtr,tests,fs=TESTF,model=svm,ret=False):
    acc={k:[] for k in tests}; cor={k:np.zeros(n) for k in tests}
    for f,a,tr,te in folds(fs):
        m=model().fit(Xtr[tr],y[tr])
        for k,(Xt,bad) in tests.items():
            c=(m.predict(Xt[te])==y[te])&~bad[te]; acc[k].append(float(c.mean()*100)); cor[k][te]=c
    return (acc,cor) if ret else {k:float(np.mean(v)) for k,v in acc.items()}
def P(*a):
    print(*a,round(time.time()-T0),flush=True)
def save(): json.dump(OUT,open('rev_res.json','w'),indent=1)
# ---------- M1: detectors ----------
def bug(tr): env=np.abs(hilbert(tr[:900])); return int(np.flatnonzero(env>0.02)[0])
DF=np.array([d0_of(W[i]) for i in range(n)]); DB=np.array([bug(W[i]) for i in range(n)])
m1={}
for nm,sel in (('dev',fr<2),('test',fr>=2)):
    m1[nm]=dict(extraction_mean=float(DM[sel].mean()),extraction_sd=float(DM[sel].std()),corrected_vs_extraction_max_abs=int(np.abs(DF[sel]-DM[sel]).max()),corrected_differs_n=int((DF[sel]!=DM[sel]).sum()),n=int(sel.sum()),
                first_run_detector_equal_frac=float((DB[sel]==DM[sel]).mean()),first_run_detector_min=int(DB[sel].min()),first_run_wrong_n=int((np.abs(DB[sel]-DM[sel])>1).sum()))
Xfull,b0=F(tce); 
XM=np.array([tce(W[i],i,d0=DM[i]) for i in range(n)]); XB=np.array([tce(W[i],i,d0=DB[i]) if DB[i]+ms(1.5)<len(W[i]) else np.zeros(97) for i in range(n)])
z=np.zeros(n,bool)
m1['TCE_corrected']=grouped(Xfull,{'t':(Xfull,z)})['t']; m1['TCE_extraction_onsets']=grouped(XM,{'t':(XM,z)})['t']; m1['TCE_first_run_detector']=grouped(XB,{'t':(XB,z)})['t']
m1['TCE_dev_extraction_onsets']=grouped(XM,{'t':(XM,z)},fs=(0,1))['t']; m1['TCE_dev_first_run_detector']=grouped(XB,{'t':(XB,z)},fs=(0,1))['t']; m1['TCE_dev_corrected']=grouped(Xfull,{'t':(Xfull,z)},fs=(0,1))['t']
OUT['M1']=m1; P('M1',m1); save()
# ---------- M2: counts ----------
OUT['M2']={f"carrier_{int(FREQ[f]/1e3)}kHz":dict(total=int((fr==f).sum()),per_material=[int(((fr==f)&(y==m)).sum()) for m in range(9)],per_angle=[int(((fr==f)&(an==a)).sum()) for a in range(6)]) for f in range(4)}
P('M2',OUT['M2']['carrier_70kHz']); save()
# ---------- M10 / M4: ablations ----------
ab={}
for v in ('full','noref','re','im','nolog','nonorm','mag','selfref'):
    Xb,_=F(tce,var=v); ab['TCE_'+v]=grouped(Xb,{p:F(tce,p,var=v) for p in PERT}); P('abl',v,ab['TCE_'+v])
for v in ('full','nospec','nolog','nonorm','noonset','withphase'):
    Xb,_=F(tced,var=v); ab['TCED_'+v]=grouped(Xb,{p:F(tced,p,var=v) for p in PERT}); P('ablD',v,ab['TCED_'+v])
Xn,_=F(tce,carrier='nom'); ab['TCE_nominal_carrier']=grouped(Xn,{p:F(tce,p,carrier='nom') for p in PERT}); P('nominal',ab['TCE_nominal_carrier'])
OUT['M10']=ab; save()
# ---------- M3: fold-level, bootstrap, Holm ----------
R=json.load(open('final_res.json')); R3=json.load(open('final3_res.json'))
def fl(v): v=np.array(v); return v.reshape(-1,12).mean(0)
FL={k:fl(v['B']['none_0']) for k,v in R.items()}; FL['TCE-D+SVM']=fl(R3['B']['TCE-D+SVM (phase-free variant)']['none'])
rng=np.random.default_rng(0)
def boot(d,B=20000):
    d=np.array(d).reshape(2,6); ix=rng.integers(0,6,(B,2,6)); m=np.stack([d[0][ix[:,0]],d[1][ix[:,1]]],1).mean((1,2)); return [float(np.percentile(m,2.5)),float(np.percentile(m,97.5))]
def holm(ps):
    o=np.argsort(ps); adj=np.empty(len(ps)); run=0
    for r,j in enumerate(o): run=max(run,(len(ps)-r)*ps[j]); adj[j]=min(1,run)
    return adj
m3={'fold_scores':{k:[round(float(x),1) for x in v] for k,v in FL.items()},'accuracy_ci':{k:boot(v) for k,v in FL.items()}}
T=FL['TCE+SVM (proposed)']; comp=[k for k in FL if k not in('TCE+SVM (proposed)','TCE-D+SVM')]; ps=[]
for k in comp: ps.append(float(wilcoxon(T,FL[k],mode='exact').pvalue) if np.any(T!=FL[k]) else 1.0)
ha=holm(np.array(ps)); m3['TCE_vs']={k:dict(diff=float((T-FL[k]).mean()),ci=boot(T-FL[k]),p=ps[j],p_holm=float(ha[j])) for j,k in enumerate(comp)}
# TCE-D at 3.2 us differential
D3={k:fl(v['diff_3.2e-06']) for k,v in R3['B'].items()}; TD=D3['TCE-D+SVM (phase-free variant)']; c3=[k for k in D3 if not k.startswith('TCE-D')]; ps=[float(wilcoxon(TD,D3[k],mode='exact').pvalue) for k in c3]; ha=holm(np.array(ps))
m3['TCED_vs_at_diff3.2']={k:dict(diff=float((TD-D3[k]).mean()),ci=boot(TD-D3[k]),p=ps[j],p_holm=float(ha[j])) for j,k in enumerate(c3)}
N3={k:fl(v['none']) for k,v in R3['B'].items()}; TN=N3['TCE-D+SVM (phase-free variant)']
m3['TCED_vs_stable']={k:dict(diff=float((TN-N3[k]).mean()),ci=boot(TN-N3[k])) for k in c3}
OUT['M3']=m3; P('M3',m3['TCE_vs']); save()
# ---------- M6: measured timing statistics and per-fold physical shift ----------
rec=M[:,0]*100+M[:,1]*10+M[:,2]; ON=np.array([tced(W[i],i,ret_on=True) for i in range(n)]); SPc=(ON-DF)/FS*1e6
def zph(i):
    d0=DF[i]; t=np.arange(len(W[i]))/FS; s=slice(d0+ms(.02),d0+ms(.22)); return np.angle((W[i][s]*np.exp(-2j*np.pi*FREQ[fr[i]]*t[s])).sum())
PH=np.array([zph(i) for i in range(n)]); csd=lambda a: float(np.sqrt(-2*np.log(np.abs(np.exp(1j*a).mean()))))
m6=dict(direct_onset_us_by_material_70k=[float(DM[(fr==2)&(y==m)].mean()/FS*1e6) for m in range(9)],direct_onset_us_by_material_80k=[float(DM[(fr==3)&(y==m)].mean()/FS*1e6) for m in range(9)],
        within_record_onset_sd_us=float(np.mean([DM[rec==r].std() for r in np.unique(rec)])/FS*1e6),within_record_phase_sd_deg=float(np.degrees(np.mean([csd(PH[rec==r]) for r in np.unique(rec)]))),
        spacing_us_by_angle={int(FREQ[f]/1e3):[float(SPc[(fr==f)&(an==a)].mean()) for a in range(6)] for f in (2,3)},
        fold_spacing_shift_us=[float(SPc[te].mean()-SPc[tr].mean()) for f,a,tr,te in folds()])
Xd=DM[:,None].astype(float); m6['onset_only_classifier']=grouped(Xd,{'t':(Xd,z)})['t']
OUT['M6']=m6; P('M6',m6); save()
# ---------- B4: per-material recall of TCE ----------
acc,cor=grouped(Xfull,{'t':(Xfull,z)},ret=True); te=fr>=2
OUT['B4_TCE_recall_by_material']={str(ns['d']['mats'][m]):float(cor['t'][te&(y==m)].mean()*100) for m in range(9)}; P('B4',OUT['B4_TCE_recall_by_material']); save()
# ---------- M9: TCE-D admissible delay range and noise ----------
def zshift(tr,tau,i=None):
    d0=d0_of(tr); c=d0+ms(.40); tail=tr[c:]; L=len(tail); buf=np.zeros(3*L); buf[L:2*L]=tail; f=np.fft.rfftfreq(3*L,1/FS); s=np.fft.irfft(np.fft.rfft(buf)*np.exp(-2j*np.pi*f*tau),3*L)
    o=tr.copy(); o[c:]=s[L:2*L]; return o
XD,_=F(tced); m9={'delay':{},'noise':{}}
for tau in (-300,-200,-100,-50,-25,25,50,75,100,125,150,200,300):
    pf=lambda tr,i,tau=tau: zshift(tr,tau*1e-6); Xt,bad=F(tced,pf)
    fail=[]
    for i in np.flatnonzero(fr>=2):
        try: o=tced(pf(W[i],i),i,ret_on=True); fail.append(abs((o-ON[i])/FS*1e6-tau)>3.2 or o+ms(.90)>len(W[i]))
        except Exception: fail.append(True)
    m9['delay'][tau]=dict(acc=grouped(XD,{'t':(Xt,bad)})['t'],onset_fail_pct=float(np.mean(fail)*100)); P('M9 delay',tau,m9['delay'][tau])
XR,_=F(lambda tr,i: tr[d0_of(tr)+ms(.55):d0_of(tr)+ms(1.5)])
for sg in (0.5,1,2,5,10):
    r2=np.random.default_rng(1); NZ=r2.normal(0,sg*1e-3,W.shape).astype(np.float32); pf=lambda tr,i: tr
    Wn=W+NZ; fo=[];fd=[]
    def Fn(fn):
        o=[]
        for i in range(n):
            try: o.append(fn(Wn[i],i))
            except Exception: o.append(None)
        d=len(next(v for v in o if v is not None)); bad=np.array([v is None or not np.all(np.isfinite(v)) for v in o]); return np.array([np.zeros(d) if b else v for v,b in zip(o,bad)]),bad
    for i in np.flatnonzero(fr>=2):
        try: fd.append(abs(d0_of(Wn[i])-DF[i])>2)
        except Exception: fd.append(True)
        try: fo.append(abs(tced(Wn[i],i,ret_on=True)-ON[i])>2)
        except Exception: fo.append(True)
    m9['noise'][sg]=dict(direct_onset_fail_pct=float(np.mean(fd)*100),echo_onset_fail_pct=float(np.mean(fo)*100),TCE=grouped(Xfull,{'t':Fn(tce)})['t'],TCED=grouped(XD,{'t':Fn(tced)})['t'],RAW_tof=grouped(XR,{'t':Fn(lambda tr,i: tr[d0_of(tr)+ms(.55):d0_of(tr)+ms(1.5)])})['t'])
    P('M9 noise',sg,m9['noise'][sg])
OUT['M9']=m9; save()
# ---------- M7: support vectors, memory, measured time ----------
XT=np.array([W[i][600:1100] for i in range(n)]); m7={}
feat={'TCE+SVM':(Xfull,lambda tr,i:tce(tr,i)),'TCE+SVM (nominal carrier)':(Xn,lambda tr,i:tce(tr,i,carrier='nom')),'TCE-D+SVM':(XD,lambda tr,i:tced(tr,i)),'Raw SVM, ToF-aligned':(XR,lambda tr,i: tr[d0_of(tr)+ms(.55):d0_of(tr)+ms(1.5)]),'Raw SVM, trigger':(XT,lambda tr,i: tr[600:1100])}
for nm,(X,fn) in feat.items():
    sv=[];tt=[];tf=[]
    for f in TESTF:
        idx=np.flatnonzero(fr==f); m=svm().fit(X[idx],y[idx]); sv.append(int(m[-1].support_vectors_.shape[0]))
        for i in idx[:200]:
            a=time.perf_counter(); v=fn(W[i],i); b=time.perf_counter(); m.predict(v[None]); c=time.perf_counter(); tf.append(b-a); tt.append(c-b)
    idx=np.flatnonzero(fr>=2); mall=svm().fit(X[idx],y[idx])
    svf=[int(svm().fit(X[tr],y[tr])[-1].support_vectors_.shape[0]) for f,a,tr,te in folds()]
    m7[nm]=dict(dim=int(X.shape[1]),sv_per_carrier_full=sv,sv_fold_mean=float(np.mean(svf)),sv_both_carriers_one_model=int(mall[-1].support_vectors_.shape[0]),feat_ms=float(np.median(tf)*1e3),predict_ms=float(np.median(tt)*1e3)); P('M7',nm,m7[nm])
for kind in ('hybrid','deep'):
    net=(ns['Hybrid']() if kind=='hybrid' else ns['Deep']()).eval(); x=torch.tensor(XT[:1],dtype=torch.float32); tt=[]
    with torch.no_grad():
        for _ in range(200): a=time.perf_counter(); net(x); tt.append(time.perf_counter()-a)
    m7[kind]=dict(params=int(sum(p.numel() for p in net.parameters())),predict_ms=float(np.median(tt)*1e3)); P('M7',kind,m7[kind])
idx=np.flatnonzero(fr==2); rf=RF(200,random_state=0).fit(XT[idx],y[idx]); tt=[]
for i in idx[:100]: a=time.perf_counter(); rf.predict(XT[i][None]); tt.append(time.perf_counter()-a)
m7['RF']=dict(nodes=int(sum(e.tree_.node_count for e in rf.estimators_)),predict_ms=float(np.median(tt)*1e3)); P('M7 RF',m7['RF'])
OUT['M7']=m7; save(); P('DONE')
