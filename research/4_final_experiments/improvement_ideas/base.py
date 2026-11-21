import pandas as pd, numpy as np, warnings; warnings.filterwarnings('ignore')
from scipy.stats import beta
from sklearn.ensemble import HistGradientBoostingClassifier as H
D='/mnt/user-data/outputs/'
CONF=['lp_mean','lp_min','lp_first5_mean','lp_ntokens','first_margin','first_entropy','first_top1_prob','mean_margin','min_margin','mean_entropy','max_entropy','small_completion_tokens','ans_len']
SC=['sc_agree','sc_nuniq','sc_match_greedy','sc_unparsed']; PERM=['perm_agree','perm_nuniq','perm_match_orig','perm_unparsed']
FEATS={'mc':CONF+PERM,'nonmc':CONF+SC}
ALPHAS=[0.10,0.15,0.20]; DELTA=0.10; MIN_KEEP=30
def load():
    d=pd.read_csv(D+'phaseB_unified_fmt.csv'); p=pd.read_csv(D+'care_perm.csv').drop_duplicates('query')
    d=d.merge(p,on='query',how='left'); d['has_perm']=d.perm_agree.notna().astype(int); d[SC+PERM]=d[SC+PERM].fillna(0)
    d['wrong']=(~d.small_ok.astype(bool)).astype(int); d['lok']=d.large_ok.astype(bool).astype(int)
    d['fmtk']=np.where(d.format=='mc_letter','mc','nonmc')
    ind=d[d.ood==0].reset_index(drop=True); ood=d[d.ood==1].reset_index(drop=True); ind['gid']=ind.group.astype('category').cat.codes
    return ind,ood
def mdl(): return H(max_iter=120,max_depth=3,learning_rate=0.06,min_samples_leaf=20,random_state=0)
def cpu(k,n,dl): return 1.0 if n==0 or k>=n else beta.ppf(1-dl,k+1,n-k)
def pick(s,w,alpha,dl,grid=np.arange(0.05,1.0001,0.05),ucb=cpu,min_keep=MIN_KEEP):
    o=np.argsort(s,kind='stable'); ss=s[o]; cum=np.cumsum(w[o]); L=len(ss); best=-np.inf
    for i in sorted(set(int(round(q*L))-1 for q in grid)):
        n=i+1
        if n<min_keep or i<0 or (i+1<L and ss[i+1]==ss[i]): continue
        if ucb(cum[i],n,dl)<=alpha: best=ss[i]
        else: break
    return best
def splits(ind,seed):
    rng=np.random.RandomState(seed); ug=rng.permutation(ind.gid.unique()); n=len(ug)
    a=set(ug[:int(.45*n)]); b=set(ug[int(.45*n):int(.80*n)])
    return ind[ind.gid.isin(a)],ind[ind.gid.isin(b)],ind[~ind.gid.isin(a|b)]
def summarize(T,alpha):
    g=lambda k:np.mean([t[k] for t in T])
    out=dict(kept=g('cov'),kept_err=g('risk'),sys_acc=g('sys'),viol=np.mean([t['risk']>alpha for t in T]))
    for f in ['mc','nonmc']:
        out['kept_'+f]=np.nanmean([t['per'][f][1] for t in T]); out['viol_'+f]=np.mean([t['per'][f][0]>alpha for t in T])
    for k in T[0]:
        if k not in ('cov','risk','sys','per'): out[k]=g(k)
    return {k:round(float(v),4) for k,v in out.items()}
def evaluate(parts,lam):
    """parts: {f:(df,score)}; keep iff score<=lam[f]"""
    K=N=Tt=0; sa=0; per={}; fe=0; esc=0
    for f,(t,s) in parts.items():
        keep=s<=lam[f]; w=t.wrong.values
        K+=w[keep].sum(); N+=keep.sum(); Tt+=len(t); sa+=np.where(keep,1-w,t.lok.values).sum()
        fe+=((~keep)&(w==0)).sum(); esc+=(~keep).sum()
        per[f]=(w[keep].sum()/max(keep.sum(),1), keep.mean())
    return dict(risk=K/max(N,1),cov=N/Tt,sys=sa/Tt,per=per,false_esc_share=fe/max(esc,1),false_esc_of_all=fe/Tt)
