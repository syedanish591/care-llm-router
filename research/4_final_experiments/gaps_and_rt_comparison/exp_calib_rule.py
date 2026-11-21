"""Rational Tuning's own protocol: per benchmark, n=300 training examples (and n=30 balanced), rest = test, 100 seeds."""
exec(open('exp_rt_compare.py').read().split("def splits(seed)")[0])
import json
from scipy.stats import wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
def curve_auc(keep_score,w,lok):
    o=np.argsort(-keep_score,kind='stable'); n=len(o); w=w[o]; lok=lok[o]
    errs=[(w[:k].sum()+(1-lok[k:]).sum())/n for k in range(n,-1,-1)]
    return float(np.trapezoid(errs,np.linspace(0,1,n+1)))
def ece(p,c,bins=10):
    q=np.quantile(p,np.linspace(0,1,bins+1)); idx=np.clip(np.searchsorted(q,p,side='right')-1,0,bins-1)
    return float(sum(abs(p[idx==b].mean()-c[idx==b].mean())*(idx==b).mean() for b in range(bins) if (idx==b).any()))
def fit_rt(tr,col='rt_xi'):
    return LogisticRegression().fit(tr[[col]],1-tr.wrong)
def care_model(tr,feats,small):
    if small: return make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),LogisticRegression(C=0.5,max_iter=2000)).fit(tr[feats],tr.wrong)
    return mdl().fit(tr[feats],tr.wrong)
ind['rt_raw_clip']=ind.rt_raw.clip(1e-6,1-1e-6)

from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import StratifiedKFold
def brier(p_wrong,w): return float(np.mean((p_wrong-w)**2))
def logit(p): p=np.clip(p,1e-6,1-1e-6); return np.log(p/(1-p))
def oof_raw(tr,feats,small,k=5):
    o=np.zeros(len(tr)); y=tr.wrong.values
    for a,b in StratifiedKFold(k,shuffle=True,random_state=0).split(tr,y):
        if len(np.unique(y[a]))<2: o[b]=y[a].mean(); continue
        o[b]=care_model(tr.iloc[a],feats,small).predict_proba(tr.iloc[b][feats])[:,1]
    return o
def fit_cal(o,y,kind):
    if kind=='platt':
        lr=LogisticRegression(C=1e4).fit(logit(o).reshape(-1,1),y); return lambda r: lr.predict_proba(logit(r).reshape(-1,1))[:,1]
    iso=IsotonicRegression(y_min=0.0,y_max=1.0,out_of_bounds='clip').fit(o,y); return lambda r: iso.predict(r)
rec=[]
for B in ['MMLU','GSM8K','Arithmetic']:
    pool=ind[ind.source==B].reset_index(drop=True); f=pool.fmtk.iloc[0]
    for n in (300,30):
        for s in range(100):
            rng=np.random.RandomState(1000+s)
            if n==300:
                ug=rng.permutation(pool.gid.unique()); cum=pool.groupby('gid').size().loc[ug].cumsum(); g=set(cum.index[cum<=300]); tri=pool.gid.isin(g)
            else:
                c=pool.index[pool.wrong==0].values; w_=pool.index[pool.wrong==1].values
                pick_=np.r_[rng.choice(c,15,replace=False),rng.choice(w_,15,replace=False)]; tri=pool.index.isin(pick_)
            tr=pool[tri].copy(); te=pool[~tri].copy(); add_knn(tr,[te])
            w=te.wrong.values; lk=te.lok.values; small=n<100
            phi=fit_rt(tr).predict_proba(te[['rt_xi']])[:,1]
            r={'bench':B,'n':n,'seed':s,'ece_RT':ece(phi,1-w),'brier_RT':brier(1-phi,w),'auc_RT':curve_auc(phi,w,lk)}
            for nm,feats in (('CARE',STAGE2[f]),('Fast',STAGE1[f])):
                raw=care_model(tr,feats,small).predict_proba(te[feats])[:,1]
                o=oof_raw(tr,feats,small); y=tr.wrong.values
                pl=fit_cal(o,y,'platt')(raw); iso=fit_cal(o,y,'iso')(raw)
                # deployed rule: cross-fit Platt over the OOF risks; use it only if held-out ECE AND Brier both drop
                cf=np.zeros(len(o))
                for a_,b_ in StratifiedKFold(5,shuffle=True,random_state=1).split(o.reshape(-1,1),y):
                    cf[b_]=fit_cal(o[a_],y[a_],'platt')(o[b_]) if len(np.unique(y[a_]))>1 else o[b_]
                use=(ece(1-cf,1-y)<ece(1-o,1-y)) and (brier(cf,y)<brier(o,y))
                auto=pl if use else raw
                r[nm+'_platt_used']=int(use)
                r.update({nm+'_auc_raw':curve_auc(-raw,w,lk),nm+'_auc_iso_scores':curve_auc(-iso,w,lk),nm+'_auc_platt_scores':curve_auc(-pl,w,lk),
                          nm+'_ece_raw':ece(1-raw,1-w),nm+'_ece_platt':ece(1-pl,1-w),nm+'_ece_iso':ece(1-iso,1-w),nm+'_ece_auto':ece(1-auto,1-w),
                          nm+'_brier_raw':brier(raw,w),nm+'_brier_platt':brier(pl,w),nm+'_brier_iso':brier(iso,w),nm+'_brier_auto':brier(auto,w)})
            rec.append(r)
        print(B,n,'done',flush=True)
df=pd.DataFrame(rec); df.to_csv('r_calib_rule_raw.csv',index=False)
S={}
for (B,n),x in df.groupby(['bench','n']):
    e={'ECE_RT':round(100*x.ece_RT.mean(),2),'Brier_RT':round(x.brier_RT.mean(),4)}
    for nm in ('CARE','Fast'):
        for k in ('raw','platt','iso','auto'):
            e['ECE_%s_%s'%(nm,k)]=round(100*x[nm+'_ece_'+k].mean(),2); e['Brier_%s_%s'%(nm,k)]=round(x[nm+'_brier_'+k].mean(),4)
        e[nm+'_platt_used_in']=int(x[nm+'_platt_used'].sum())
        e[nm+'_ECE_auto_vs_raw_worse_in']=int((x[nm+'_ece_auto']>x[nm+'_ece_raw']+1e-12).sum())
        e[nm+'_brier_auto_vs_raw_worse_in']=int((x[nm+'_brier_auto']>x[nm+'_brier_raw']+1e-12).sum())
        e[nm+'_p_brier_auto_vs_RT']=float('%.2g'%wilcoxon(x[nm+'_brier_auto'],x.brier_RT).pvalue)
        e[nm+'_brier_auto_better_than_RT_in']=int((x[nm+'_brier_auto']<x.brier_RT).sum())
        e[nm+'_ECE_auto_better_than_RT_in']=int((x[nm+'_ece_auto']<x.ece_RT).sum())
        e[nm+'_p_ECE_auto_vs_RT']=float('%.2g'%wilcoxon(x[nm+'_ece_auto'],x.ece_RT).pvalue)
        e[nm+'_AUC_raw']=round(x[nm+'_auc_raw'].mean(),4); e[nm+'_AUC_platt_scores']=round(x[nm+'_auc_platt_scores'].mean(),4); e[nm+'_AUC_iso_scores']=round(x[nm+'_auc_iso_scores'].mean(),4)
        e[nm+'_max_abs_AUC_change_platt']=float('%.2g'%np.max(np.abs(x[nm+'_auc_platt_scores']-x[nm+'_auc_raw'])))
    e['AUC_RT']=round(x.auc_RT.mean(),4)
    S['%s n=%d'%(B,n)]=e
json.dump(S,open('r_calib_rule.json','w'),indent=1); print(json.dumps(S,indent=1))
