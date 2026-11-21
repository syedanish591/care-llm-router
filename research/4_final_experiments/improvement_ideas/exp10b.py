import sys,json,pickle,time; sys.path.insert(0,'.'); from base import *
from sklearn.model_selection import StratifiedGroupKFold
ind,ood=load(); C=pickle.load(open('cache_scores.pkl','rb')); W=ind.wrong.values; t0=time.time()
# per split: stage-1 (CONF only) scores for cal/test + inner-OOF stage-1 scores on train
S1=[]
for s in range(100):
    tr,ca,te=splits(ind,s); d={}
    for f in FEATS:
        trf=tr[tr.fmtk==f]; c=ca[ca.fmtk==f]; t=te[te.fmtk==f]
        m1=mdl().fit(trf[CONF],trf.wrong); o=np.zeros(len(trf))
        for a,b in StratifiedGroupKFold(3,shuffle=True,random_state=0).split(trf,trf.wrong,trf.gid):
            o[b]=mdl().fit(trf.iloc[a][CONF],trf.iloc[a].wrong).predict_proba(trf.iloc[b][CONF])[:,1]
        d[f]=(o,trf.wrong.values,m1.predict_proba(c[CONF])[:,1],m1.predict_proba(t[CONF])[:,1])
    S1.append(d)
print('stage1 cached',round(time.time()-t0),flush=True)
def choose_ab(s1,w,alpha,a_frac,b_rate):
    o=np.argsort(s1); ss=s1[o]; ww=w[o]; cm=np.cumsum(ww)/np.arange(1,len(ww)+1)
    ok=np.where(cm<=a_frac*alpha)[0]; ok=ok[ok>=29]; a=ss[ok[-1]] if len(ok) else -np.inf
    rc=np.cumsum(ww[::-1])/np.arange(1,len(ww)+1); okb=np.where(rc>=b_rate)[0]; okb=okb[okb>=29]
    b=ss[::-1][okb[-1]] if len(okb) else np.inf
    return a,b
def run(alpha,a_frac,b_rate,mode='two'):
    T=[]
    for d,d1 in zip(C,S1):
        lam={}; parts={}; band=[]
        for f,(ci,cs,ti,ts) in d.items():
            o,wtr,c1,t1=d1[f]
            if mode=='conf_only':
                lam[f]=pick(c1,W[ci],alpha,DELTA/2); parts[f]=(ind.loc[ti],t1); band.append(np.zeros(len(ti))); continue
            a,b=choose_ab(o,wtr,alpha,a_frac,b_rate)
            comp=lambda s1,s2: np.where(s1<=a,-1+s1,np.where(s1>=b,2+s1,s2))
            lam[f]=pick(comp(c1,cs),W[ci],alpha,DELTA/2); parts[f]=(ind.loc[ti],comp(t1,ts)); band.append((t1>a)&(t1<b))
        e=evaluate(parts,lam); bb=np.concatenate(band); e['needs_extra_passes']=bb.mean(); e['avg_small_passes']=1+3*bb.mean(); T.append(e)
    return summarize(T,alpha)
R={}
for alpha in ALPHAS:
    R[str(alpha)]={'conf_only (1 pass, no extra signals)':run(alpha,0,0,'conf_only')}
    for af,br in [(0.3,0.85),(0.5,0.75),(0.7,0.6)]:
        R[str(alpha)][f'two-stage fast-keep err<={af}*alpha, fast-escalate wrong>={br}']=run(alpha,af,br)
    for k,v in R[str(alpha)].items(): print(alpha,k,{x:v.get(x) for x in ['kept','kept_err','sys_acc','viol','kept_mc','kept_nonmc','needs_extra_passes','avg_small_passes']},flush=True)
json.dump(R,open('r10_twostage.json','w'),indent=1); print('secs',round(time.time()-t0))
