"""care_final.py -- final CARE model: per-format risk scorers + per-format fixed-sequence (LTT) thresholds.
Outputs: care_model.joblib, care_thresholds.json, final_results.json (+ prints the results table)."""
import pandas as pd, numpy as np, json, joblib, warnings, os, sys; warnings.filterwarnings('ignore')
from scipy.stats import beta
from sklearn.ensemble import HistGradientBoostingClassifier as H
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
CONF=['lp_mean','lp_min','lp_first5_mean','lp_ntokens','first_margin','first_entropy','first_top1_prob','mean_margin','min_margin','mean_entropy','max_entropy','small_completion_tokens','ans_len']
SC=['sc_agree','sc_nuniq','sc_match_greedy','sc_unparsed']; PERM=['perm_agree','perm_nuniq','perm_match_orig','perm_unparsed']
FEATS={'mc':CONF+PERM,'nonmc':CONF+SC}
ALPHAS=[0.10,0.15,0.20]; DELTA=0.10; MIN_KEEP=30
d=pd.read_csv('phaseB_unified_fmt.csv'); p=pd.read_csv('care_perm.csv').drop_duplicates('query')
d=d.merge(p,on='query',how='left'); d[SC+PERM]=d[SC+PERM].fillna(0)
d['wrong']=(~d.small_ok.astype(bool)).astype(int); d['lok']=d.large_ok.astype(bool).astype(int)
d['fmtk']=np.where(d.format=='mc_letter','mc','nonmc')
ind=d[d.ood==0].reset_index(drop=True); ood=d[d.ood==1].reset_index(drop=True); ind['gid']=ind.group.astype('category').cat.codes
def mdl(): return H(max_iter=120,max_depth=3,learning_rate=0.06,min_samples_leaf=20,random_state=0)
def cpu(k,n,dl): return 1.0 if n==0 or k>=n else beta.ppf(1-dl,k+1,n-k)
def pick(s,w,alpha,dl):
    o=np.argsort(s); ss=s[o]; cum=np.cumsum(w[o]); L=len(ss); best=-np.inf
    for i in sorted(set(int(round(q*L))-1 for q in np.arange(0.05,1.0001,0.05))):
        n=i+1
        if n<MIN_KEEP or i<0 or (i+1<L and ss[i+1]==ss[i]): continue
        if cpu(cum[i],n,dl)<=alpha: best=ss[i]
        else: break
    return best
def sysacc(df,keep): return float(np.where(keep,1-df.wrong,df.lok).mean())
res={'n_in':len(ind),'n_ood':len(ood)}
# ---- 1. repeated-split guarantee test (train 45 / cal 35 / test 20), per-format, 100 splits
def split_run(seed,alpha):
    rng=np.random.RandomState(seed); ug=rng.permutation(ind.gid.unique()); n=len(ug)
    a=set(ug[:int(.45*n)]); b=set(ug[int(.45*n):int(.80*n)])
    tr=ind[ind.gid.isin(a)]; ca=ind[ind.gid.isin(b)]; te=ind[~ind.gid.isin(a|b)]
    lam={}; sc_te={}; sc_ood={}
    for f in FEATS:
        m=mdl().fit(tr[tr.fmtk==f][FEATS[f]],tr[tr.fmtk==f].wrong); c=ca[ca.fmtk==f]
        lam[f]=pick(m.predict_proba(c[FEATS[f]])[:,1],c.wrong.values,alpha,DELTA/2)
        t=te[te.fmtk==f]; sc_te[f]=(t,m.predict_proba(t[FEATS[f]])[:,1])
        o=ood[ood.fmtk==f]; sc_ood[f]=(o,m.predict_proba(o[FEATS[f]])[:,1]) if len(o) else (o,np.zeros(0))
    def ev(sc):
        K=N=T=0; sa=0; per={}
        for f,(t,s) in sc.items():
            keep=s<=lam[f]; K+=t.wrong.values[keep].sum(); N+=keep.sum(); T+=len(t); sa+=np.where(keep,1-t.wrong.values,t.lok.values).sum()
            per[f]=(t.wrong.values[keep].sum()/max(keep.sum(),1), keep.mean() if len(t) else np.nan)
        return dict(risk=K/max(N,1),cov=N/T,sys=sa/T,per=per)
    return ev(sc_te),ev(sc_ood)
for alpha in ALPHAS:
    R=[split_run(s,alpha) for s in range(100)]; T=[r[0] for r in R]; O=[r[1] for r in R]
    row=dict(cov=np.mean([t['cov'] for t in T]),risk=np.mean([t['risk'] for t in T]),sys_acc=np.mean([t['sys'] for t in T]),
        viol_overall=np.mean([t['risk']>alpha for t in T]),
        viol_mc=np.mean([t['per']['mc'][0]>alpha for t in T]),viol_nonmc=np.mean([t['per']['nonmc'][0]>alpha for t in T]),
        cov_mc=np.nanmean([t['per']['mc'][1] for t in T]),cov_nonmc=np.nanmean([t['per']['nonmc'][1] for t in T]),
        ood_cov=np.mean([o['cov'] for o in O]),ood_risk=np.mean([o['risk'] for o in O]),ood_sys=np.mean([o['sys'] for o in O]))
    res[f'split_alpha_{alpha}']={k:round(float(v),4) for k,v in row.items()}
# ---- 2. OOF scores -> thresholds on all in-dist rows; final model on all data
oof=np.zeros(len(ind)); auc={}
for f in FEATS:
    idx=np.where(ind.fmtk==f)[0]; sub=ind.iloc[idx]
    for tr,te in StratifiedGroupKFold(5,shuffle=True,random_state=0).split(sub,sub.wrong,sub.gid):
        oof[idx[te]]=mdl().fit(sub.iloc[tr][FEATS[f]],sub.iloc[tr].wrong).predict_proba(sub.iloc[te][FEATS[f]])[:,1]
    auc[f]=round(roc_auc_score(sub.wrong,oof[idx]),4)
ind['oof']=oof; res['oof_auc_by_format']=auc; res['oof_auc_overall_pooled']=round(roc_auc_score(ind.wrong,oof),4)
models={f:mdl().fit(ind[ind.fmtk==f][FEATS[f]],ind[ind.fmtk==f].wrong) for f in FEATS}
th={}; tab={}
small_acc=1-ind.wrong.mean(); large_acc=ind.lok.mean()
# the 2 looping rows from the collector (forced escalation) are counted as escalated in the system numbers
full=pd.read_csv('care_full_results.csv'); lp=full[full.small_loop.fillna(0)==1]; n_loop=len(lp); loop_large=float(lp.large_correct.astype(float).mean()) if n_loop else 0
for alpha in ALPHAS:
    lam={f:pick(ind[ind.fmtk==f].oof.values,ind[ind.fmtk==f].wrong.values,alpha,DELTA/2) for f in FEATS}
    keep=np.array([r.oof<=lam[r.fmtk] for r in ind.itertuples()])
    N=len(ind)+n_loop; kept=keep.sum(); esc=1-kept/N
    sysc=(np.where(keep,1-ind.wrong,ind.lok).sum()+loop_large*n_loop)/N
    rnd=(1-esc)*small_acc+esc*large_acc
    th[str(alpha)]={f:(None if not np.isfinite(v) else float(v)) for f,v in lam.items()}
    tab[str(alpha)]=dict(share_escalated=round(float(esc),4),kept_error=round(float(ind.wrong.values[keep].mean()),4),system_acc=round(float(sysc),4),random_router_acc_same_escalation=round(float(rnd),4),
        kept_error_mc=round(float(ind[(ind.fmtk=='mc')&keep].wrong.mean()) if ((ind.fmtk=='mc')&keep).any() else float('nan'),4),kept_error_nonmc=round(float(ind[(ind.fmtk=='nonmc')&keep].wrong.mean()),4))
res['artifact_thresholds_oof']=tab; res['always_small_acc']=round(float(small_acc),4); res['always_large_acc']=round(float(large_acc),4); res['loop_rows_forced_escalated']=n_loop
joblib.dump({'models':models,'features':FEATS},'care_model.joblib')
json.dump({'thresholds':th,'delta':DELTA,'min_keep':MIN_KEEP,'rule':'keep small answer iff risk<=threshold for the query format; loop/empty/unparsed small answer => escalate','alphas':ALPHAS},open('care_thresholds.json','w'),indent=1)
json.dump(res,open('final_results.json','w'),indent=1); print(json.dumps(res,indent=1))
