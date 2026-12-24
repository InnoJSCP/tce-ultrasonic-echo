import numpy as np, json
from scipy.signal import hilbert
src=open('final.py').read(); ns={}
exec(src[:src.index("t0=time.time(); FE={}")],ns)
W,M,y,fr,an,FS,n=ns['W'],ns['M'],ns['y'],ns['fr'],ns['an'],ns['FS'],ns['n']; d0_of=ns['d0_of']
dm=M[:,5]-M[:,4]; dfix=np.array([d0_of(W[i]) for i in range(n)])
def bug(tr):
    env=np.abs(hilbert(tr[:900])); return int(np.flatnonzero(env>0.02)[0])
dbug=np.array([bug(W[i]) for i in range(n)])
for nm,sel in (('dev',fr<2),('test',fr>=2)):
    print(nm,'meta',dm[sel].mean(),dm[sel].std(),'fix-meta maxabs',np.abs(dfix[sel]-dm[sel]).max(),'n differ',(dfix[sel]!=dm[sel]).sum(),'bug range',dbug[sel].min(),dbug[sel].max(),'bug==meta',(dbug[sel]==dm[sel]).mean())
# natural variation: within-record SD of d0 (samples) and of direct-burst phase
rec=M[:,0]*100+M[:,1]*10+M[:,2]
sd=[dm[rec==r].std() for r in np.unique(rec)]; print('within-record d0 SD samples mean/max',np.mean(sd),np.max(sd))
print('d0 by carrier',[ (dm[fr==f].mean(),dm[fr==f].std(),dm[fr==f].min(),dm[fr==f].max()) for f in range(4)])
print('d0 by angle (70k)',[ (dm[(fr==2)&(an==a)].mean().round(2)) for a in range(6)])
print('d0 by material (70k)',[ (dm[(fr==2)&(y==m)].mean().round(2)) for m in range(9)])
# echo onset spacing
def eons(tr,d0):
    env=np.abs(hilbert(tr)); a=d0+int(.55e-3*FS); b=d0+int(1.5e-3*FS); Me=env[a:b].max(); r0=d0+int(.45e-3*FS); return r0+int(np.flatnonzero(env[r0:b]>0.5*Me)[0])
sp=np.array([eons(W[i],dfix[i])-dfix[i] for i in range(n)])/FS*1e6
print('spacing us: overall',sp.mean(),sp.std(),'within-record SD mean',np.mean([sp[rec==r].std() for r in np.unique(rec)]))
for f in (2,3): print('spacing by angle f',f,[sp[(fr==f)&(an==a)].mean().round(1) for a in range(6)],'by material',[sp[(fr==f)&(y==m)].mean().round(1) for m in range(9)])
# direct phase within record
def zph(i):
    d0=dfix[i]; f0=ns['FREQ'][fr[i]]; t=np.arange(len(W[i]))/FS; s=slice(d0+int(.02e-3*FS),d0+int(.22e-3*FS)); return np.angle((W[i][s]*np.exp(-2j*np.pi*f0*t[s])).sum())
ph=np.array([zph(i) for i in range(n)])
def csd(a): return np.sqrt(-2*np.log(np.abs(np.exp(1j*a).mean())))
w=[csd(ph[rec==r]) for r in np.unique(rec)]; print('within-record phase SD deg mean/max',np.degrees(np.mean(w)),np.degrees(np.max(w)))
for f in (2,3): print('abs trigger-referenced phase SD across records deg, f',f,np.degrees(csd(ph[fr==f])), 'equiv timing ns', csd(ph[fr==f])/(2*np.pi*ns['FREQ'][f])*1e9)
