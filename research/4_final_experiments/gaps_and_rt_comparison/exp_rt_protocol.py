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
            w=te.wrong.values; lk=te.lok.values
            lr=fit_rt(tr); phi=lr.predict_proba(te[['rt_xi']])[:,1]
            lr0=fit_rt(tr,'rt_raw_clip'); phi0=lr0.predict_proba(te[['rt_raw_clip']])[:,1]
            m2=care_model(tr,STAGE2[f],n<100); r2=m2.predict_proba(te[STAGE2[f]])[:,1]
            m1=care_model(tr,STAGE1[f],n<100); r1=m1.predict_proba(te[STAGE1[f]])[:,1]
            rec.append({'bench':B,'n':n,'seed':s,'auc_RT':curve_auc(phi,w,lk),'auc_CARE':curve_auc(-r2,w,lk),'auc_CAREfast':curve_auc(-r1,w,lk),
                        'ece_RT':ece(phi,1-w),'ece_RT_noTF':ece(phi0,1-w),'ece_CARE':ece(1-r2,1-w),'ece_CAREfast':ece(1-r1,1-w),'n_test':len(te)})
        print(B,n,'done',flush=True)
df=pd.DataFrame(rec); df.to_csv('r_rt_protocol_raw.csv',index=False)
S={}
for (B,n),x in df.groupby(['bench','n']):
    S['%s n=%d'%(B,n)]={'n_test':int(x.n_test.mean()),'AUC_RT':round(x.auc_RT.mean(),4),'AUC_CARE':round(x.auc_CARE.mean(),4),'AUC_CARE_fast':round(x.auc_CAREfast.mean(),4),
      'dAUC_CARE_%':round(100*(x.auc_CARE.mean()/x.auc_RT.mean()-1),2),'p_CARE':float('%.2g'%wilcoxon(x.auc_CARE,x.auc_RT).pvalue),'CARE_wins':int((x.auc_CARE<x.auc_RT).sum()),
      'dAUC_fast_%':round(100*(x.auc_CAREfast.mean()/x.auc_RT.mean()-1),2),'p_fast':float('%.2g'%wilcoxon(x.auc_CAREfast,x.auc_RT).pvalue),'fast_wins':int((x.auc_CAREfast<x.auc_RT).sum()),
      'ECE_RT':round(100*x.ece_RT.mean(),2),'ECE_RT_noTF':round(100*x.ece_RT_noTF.mean(),2),'ECE_CARE':round(100*x.ece_CARE.mean(),2),'ECE_CARE_fast':round(100*x.ece_CAREfast.mean(),2)}
# model-level table (Table 1 analog) on all in-distribution rows of each benchmark
T1={}
for B in ['MMLU','GSM8K','Arithmetic']:
    x=ind[ind.source==B]
    T1[B]={'Phi-3-mini %Corr':round(100*(1-x.wrong.mean()),1),'gpt-oss-120b %Corr':round(100*x.lok.mean(),1),'Phi-3-mini %Cert (raw conf >= 0.999)':round(100*(x.rt_raw>=0.999).mean(),2),
           'n':len(x)}
S['table1']=T1
json.dump(S,open('r_rt_protocol.json','w'),indent=1); print(json.dumps(S,indent=1))
