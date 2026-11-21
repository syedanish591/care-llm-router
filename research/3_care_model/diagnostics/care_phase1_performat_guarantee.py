import pandas as pd, numpy as np, json, sys, warnings; warnings.filterwarnings('ignore')
from scipy.stats import beta
from sklearn.model_selection import GroupShuffleSplit
from sklearn.ensemble import HistGradientBoostingClassifier as H
d=pd.read_csv('phaseB_unified_fmt.csv'); d['wrong']=(~d.small_ok.astype(bool)).astype(int)
d['mc']=(d.format=='mc_letter').astype(int)
CONF=['lp_mean','lp_min','lp_first5_mean','lp_ntokens','first_margin','first_entropy','first_top1_prob','mean_margin','min_margin','mean_entropy','max_entropy','small_completion_tokens','ans_len']
SC=['sc_agree','sc_nuniq','sc_match_greedy','sc_unparsed']
d[SC]=d[SC].fillna(0)
PERM=['perm_agree','perm_nuniq','perm_match_orig','perm_unparsed']
import os
USEPERM=os.environ.get('PERM','1')=='1'
d=d.merge(pd.read_csv('care_perm.csv').drop_duplicates('query'),on='query',how='left'); d[PERM]=d[PERM].fillna(0)
ind=d[d.ood==0].reset_index(drop=True); ood=d[d.ood==1].reset_index(drop=True)
ind['gid']=ind.group.astype('category').cat.codes
def cp_upper(k,n,delta): return 1.0 if n==0 else (beta.ppf(1-delta,k+1,n-k) if k<n else 1.0)
def pick(s,w,alpha,delta,min_keep=30):
    o=np.argsort(s); ss=s[o]; ww=w[o]; cum=np.cumsum(ww); best=-np.inf; L=len(ss)
    if os.environ.get('GRID','0')=='1':
        idx=sorted(set(int(round(q*L))-1 for q in np.arange(0.05,1.0001,0.05)))   # 20 label-free grid points
    else: idx=range(L)
    for i in idx:
        n=i+1
        if n<min_keep or i<0: continue
        if i+1<L and ss[i+1]==ss[i]: continue
        if cp_upper(cum[i],n,delta)<=alpha: best=ss[i]
        else: break
    return best
def fit(tr,cols):
    return H(max_iter=120,max_depth=3,learning_rate=0.06,min_samples_leaf=20,random_state=0).fit(tr[cols],tr.wrong)
def run(seed,alpha,delta=0.10):
    rng=np.random.RandomState(seed); g=ind.gid.values; ug=rng.permutation(np.unique(g)); n=len(ug)
    TR=float(os.environ.get('TR','.5')); CA=float(os.environ.get('CA','.2')); gtr=set(ug[:int(TR*n)]); gca=set(ug[int(TR*n):int((TR+CA)*n)])
    tr=ind[ind.gid.isin(gtr)]; ca=ind[ind.gid.isin(gca)]; te=ind[~ind.gid.isin(gtr|gca)]
    sc={};  
    for m in (0,1):
        cols=(CONF+(PERM if USEPERM else [])) if m else CONF+SC
        mdl=fit(tr[tr.mc==m],cols)
        for nm,df in (('ca',ca),('te',te),('ood',ood)):
            s=df[df.mc==m]; sc[(nm,m)]=(mdl.predict_proba(s[cols])[:,1] if len(s) else np.zeros(0),s.wrong.values)
    out={}
    # global: pool both formats, one threshold on raw risk score
    s_ca=np.r_[sc[('ca',0)][0],sc[('ca',1)][0]]; w_ca=np.r_[sc[('ca',0)][1],sc[('ca',1)][1]]
    lam=pick(s_ca,w_ca,alpha,delta)
    def ev(lams,name,nm='te'):
        k=n=0; r={}
        for m in (0,1):
            s,w=sc[(nm,m)]; keep=s<=lams[m]; r[m]=(w[keep].sum(),keep.sum(),len(s)); 
        K=sum(r[m][0] for m in r); N=sum(r[m][1] for m in r); T=sum(r[m][2] for m in r)
        return dict(risk=K/max(N,1),cov=N/T,rm=[r[m][0]/max(r[m][1],1) for m in (0,1)],nm=[r[m][1] for m in (0,1)],tot=[r[m][2] for m in (0,1)])
    out['global']=ev({0:lam,1:lam},'global'); out['global_ood']=ev({0:lam,1:lam},'g','ood')
    lams={m:pick(sc[('ca',m)][0],sc[('ca',m)][1],alpha,delta/2) for m in (0,1)}
    out['perfmt']=ev(lams,'pf'); out['perfmt_ood']=ev(lams,'pf','ood')
    return out
if __name__=='__main__':
    alpha=float(sys.argv[1]); N=int(sys.argv[2]); res=[run(s,alpha) for s in range(N)]
    json.dump(res,open(f'/tmp/p1d_{os.environ.get('PERM','1')}_{alpha}.json','w'),default=float)
    for k in ('global','perfmt'):
        R=[r[k] for r in res]; ro=np.array([r['risk'] for r in R]); cov=np.array([r['cov'] for r in R])
        rm=np.array([[x if x==x else 0 for x in r['rm']] for r in R]); nm=np.array([r['nm'] for r in R])
        ok=nm>=20
        print(f"alpha={alpha} {k:7s} cov={cov.mean():.3f} risk mean={ro.mean():.3f} p90={np.quantile(ro,.9):.3f} viol_overall={np.mean(ro>alpha):.3f} | "
              f"NONMC risk={rm[:,0].mean():.3f} viol={np.mean(rm[:,0]>alpha):.3f} cov={np.mean([r['tot'] and r['nm'][0]/r['tot'][0] for r in R]):.3f} | MC risk={rm[:,1].mean():.3f} viol={np.mean(rm[:,1]>alpha):.3f} cov={np.mean([r['nm'][1]/r['tot'][1] for r in R]):.3f}")
