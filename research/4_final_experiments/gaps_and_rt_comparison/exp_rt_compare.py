"""CARE vs Rational Tuning (Zellinger & Thomson, TMLR 2025), two-model cascade, same data, same 100 splits."""
exec(open('exp_cert_lodo.py').read().split("R={}")[0])
import json
from scipy.stats import wilcoxon
from sklearn.linear_model import LogisticRegression
rt=pd.read_csv(D+'care_rtsignal.csv').drop_duplicates('query')
d=d.merge(rt[['query','rt_pY']],on='query',how='left')
ind=d[d.ood==0].reset_index(drop=True).copy()
# RT raw signal: MC = max answer-choice probability (original order); generation = P(Y) of the verification prompt
ind['rt_raw']=np.where(ind.fmtk=='mc',ind.rt_mc_conf,ind.rt_pY.fillna(0.0)).astype(float)
def xi(p,mc):
    p=np.clip(p,1e-12,1-1e-12)
    return np.log(1/(1-p)) if mc else np.where(p>=0.5,np.log(1/(1-p)),-np.log(1/p))
ind['rt_xi']=[float(xi(np.array([p]),f=='mc')[0]) for p,f in zip(ind.rt_raw,ind.fmtk)]
BENCH={'MMLU':'mc','GSM8K':'nonmc','Arithmetic':'nonmc','Factual':'nonmc'}
def splits(seed):
    rng=np.random.RandomState(seed); ug=rng.permutation(ind.gid.unique()); n=len(ug)
    a=set(ug[:int(.45*n)]); b=set(ug[int(.45*n):int(.80*n)])
    return ind[ind.gid.isin(a)].copy(),ind[ind.gid.isin(b)].copy(),ind[~ind.gid.isin(a|b)].copy()
def curve_auc(keep_score,w,lok):
    # keep_score: higher = keep small answer. sweep escalation rate e in [0,1]
    o=np.argsort(-keep_score,kind='stable'); n=len(o); w=w[o]; lok=lok[o]
    errs=[]
    for k in range(n,-1,-1):                       # k = number kept
        errs.append((w[:k].sum()+(1-lok[k:]).sum())/n)
    e=np.linspace(0,1,n+1); return float(np.trapezoid(errs,e)), np.array(errs)
def ece(p_correct,correct,bins=10):
    q=np.quantile(p_correct,np.linspace(0,1,bins+1)); idx=np.clip(np.searchsorted(q,p_correct,side='right')-1,0,bins-1)
    return float(sum(abs(p_correct[idx==b].mean()-correct[idx==b].mean())*(idx==b).mean() for b in range(bins) if (idx==b).any()))
ALPHAS=[0.10,0.15,0.20]
rec=[]
for s in range(100):
    tr,ca,te=splits(s); add_knn(tr,[ca,te])
    # ---- CARE (v4 stage-2 risk per format, LTT threshold on cal)
    care_risk=pd.Series(index=te.index,dtype=float); care_lam={}; care_cal={}
    rtlr={}
    for f in ('mc','nonmc'):
        m=mdl().fit(tr[tr.fmtk==f][STAGE2[f]],tr[tr.fmtk==f].wrong)
        c=ca[ca.fmtk==f]; care_cal[f]=(m.predict_proba(c[STAGE2[f]])[:,1],c.wrong.values)
        t=te[te.fmtk==f]; care_risk.loc[t.index]=m.predict_proba(t[STAGE2[f]])[:,1]
    # ---- RT: logistic calibration on transformed signal, PER BENCHMARK, fitted on train+cal (80%)
    trca=pd.concat([tr,ca]); rt_phi=pd.Series(index=te.index,dtype=float); rt_phi_trca=pd.Series(index=trca.index,dtype=float)
    for bnm in BENCH:
        x=trca[trca.source==bnm]; t=te[te.source==bnm]
        if x.wrong.nunique()<2:                      # e.g. Factual: small model never wrong -> constant confidence
            c=float(1-x.wrong.mean()); rt_phi.loc[t.index]=c; rt_phi_trca.loc[x.index]=c; continue
        lr=LogisticRegression().fit(x[['rt_xi']],1-x.wrong)
        if len(t): rt_phi.loc[t.index]=lr.predict_proba(t[['rt_xi']])[:,1]
        rt_phi_trca.loc[x.index]=lr.predict_proba(x[['rt_xi']])[:,1]
    for scope,mask in [('MMLU',te.source=='MMLU'),('GSM8K',te.source=='GSM8K'),('Arithmetic',te.source=='Arithmetic'),('All non-MC',te.fmtk=='nonmc'),('All',te.source.notna())]:
        t=te[mask]; w=t.wrong.values; lk=t.lok.values
        a_c,_=curve_auc(-care_risk.loc[t.index].values,w,lk); a_r,_=curve_auc(rt_phi.loc[t.index].values,w,lk)
        r={'split':s,'scope':scope,'auc_CARE':a_c,'auc_RT':a_r,
           'ece_CARE':ece(1-care_risk.loc[t.index].values,1-w),'ece_RT':ece(rt_phi.loc[t.index].values,1-w)}
        rec.append(r)
    # ---- fixed-target behaviour (whole test set, per-format guarantee for CARE)
    for a in ALPHAS:
        out={'split':s,'scope':'target %.2f'%a}
        K={}
        for f in ('mc','nonmc'):
            sc,wc=care_cal[f]; lam=pick(sc,wc,a,DELTA/2); t=te[te.fmtk==f]
            K[('CARE',f)]=care_risk.loc[t.index].values<=lam
            # RT "own rule" (Appendix E): keep if calibrated confidence >= 1 - alpha
            K[('RT_rule',f)]=rt_phi.loc[t.index].values>=1-a
            # RT + empirical plug-in: largest keep set on train+cal with empirical kept error <= alpha
            x=trca[trca.fmtk==f]; ph=rt_phi_trca.loc[x.index].values; o=np.argsort(-ph); cw=np.cumsum(x.wrong.values[o])/np.arange(1,len(o)+1)
            okk=np.where(cw<=a)[0]; okk=okk[okk>=29]; thr=ph[o][okk[-1]] if len(okk) else np.inf
            K[('RT_plugin',f)]=rt_phi.loc[t.index].values>=thr
            # ablation: RT signal + CARE's Learn-then-Test threshold (calibrated on the cal split only)
            xc=ca[ca.fmtk==f]; lam2=pick(-rt_phi_trca.loc[xc.index].values,xc.wrong.values,a,DELTA/2)
            K[('RTsignal+LTT',f)]=-rt_phi.loc[t.index].values<=lam2
        for meth in ('CARE','RT_rule','RT_plugin','RTsignal+LTT'):
            kept=np.concatenate([K[(meth,f)] for f in ('mc','nonmc')]); w=np.concatenate([te[te.fmtk==f].wrong.values for f in ('mc','nonmc')])
            lk=np.concatenate([te[te.fmtk==f].lok.values for f in ('mc','nonmc')])
            ke=w[kept].mean() if kept.any() else 0.0
            out[meth+'_kept']=kept.mean(); out[meth+'_kepterr']=ke; out[meth+'_viol']=float(ke>a); out[meth+'_sysacc']=np.where(kept,1-w,lk).mean()
            for f in ('mc','nonmc'):
                kf=K[(meth,f)]; wf=te[te.fmtk==f].wrong.values; out[meth+'_viol_'+f]=float((wf[kf].mean() if kf.any() else 0)>a); out[meth+'_kept_'+f]=kf.mean()
        rec.append(out)
    if s%20==0: print('split',s,flush=True)
df=pd.DataFrame(rec); df.to_csv('r_rt_compare_raw.csv',index=False)
S={}
for scope in ('MMLU','GSM8K','Arithmetic','All non-MC','All'):
    x=df[df.scope==scope]
    S[scope]={'AUC_CARE':round(x.auc_CARE.mean(),4),'AUC_RT':round(x.auc_RT.mean(),4),'AUC_reduction_%':round(100*(x.auc_CARE.mean()-x.auc_RT.mean())/x.auc_RT.mean(),2),
              'wilcoxon_p':float('%.2g'%wilcoxon(x.auc_CARE,x.auc_RT).pvalue),'CARE_better_in_splits':int((x.auc_CARE<x.auc_RT).sum()),
              'ECE_CARE':round(x.ece_CARE.mean(),4),'ECE_RT':round(x.ece_RT.mean(),4)}
for a in ALPHAS:
    x=df[df.scope=='target %.2f'%a]; S['target %.2f'%a]={m:{'kept':round(x[m+'_kept'].mean(),4),'kept_err':round(x[m+'_kepterr'].mean(),4),'sys_acc':round(x[m+'_sysacc'].mean(),4),
        'violation':round(x[m+'_viol'].mean(),3),'viol_mc':round(x[m+'_viol_mc'].mean(),3),'viol_nonmc':round(x[m+'_viol_nonmc'].mean(),3),
        'kept_mc':round(x[m+'_kept_mc'].mean(),4),'kept_nonmc':round(x[m+'_kept_nonmc'].mean(),4)} for m in ('CARE','RT_rule','RT_plugin','RTsignal+LTT')}
json.dump(S,open('r_rt_compare.json','w'),indent=1); print(json.dumps(S,indent=1))
