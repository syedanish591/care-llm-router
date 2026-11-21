import pandas as pd, numpy as np, warnings; warnings.filterwarnings('ignore')
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import HistGradientBoostingClassifier as H
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
d=pd.read_csv('phaseB_unified_fmt.csv'); p=pd.read_csv('care_perm.csv').drop_duplicates('query')
d['wrong']=(~d.small_ok.astype(bool)).astype(int)
CONF=['lp_mean','lp_min','lp_first5_mean','lp_ntokens','first_margin','first_entropy','first_top1_prob','mean_margin','min_margin','mean_entropy','max_entropy','small_completion_tokens','ans_len']
PERM=['perm_agree','perm_nuniq','perm_match_orig','perm_unparsed']
m=d[d.format=='mc_letter'].merge(p,on='query'); print(len(p),len(m),'merged; ood:',m.ood.sum(),'wrong rate',m.wrong.mean().round(3))
m['gid']=m.group.fillna(m['query']).astype('category').cat.codes
print("single-feature AUROC (wrong):",{c:round(max(roc_auc_score(m.wrong,m[c]),1-roc_auc_score(m.wrong,m[c])),3) for c in PERM+['lp_mean']})
print("wrong rate by perm_agree:",m.groupby('perm_agree').wrong.agg(['mean','count']).round(3).to_dict('index'))
def cv(cols,seed,df):
    o=np.zeros(len(df))
    for tr,te in StratifiedGroupKFold(5,shuffle=True,random_state=seed).split(df,df.wrong,df.gid):
        o[te]=H(max_iter=100,max_depth=3,learning_rate=0.06,min_samples_leaf=15,random_state=0).fit(df.iloc[tr][cols],df.wrong.iloc[tr]).predict_proba(df.iloc[te][cols])[:,1]
    return roc_auc_score(df.wrong,o)
for name,df in (('in-dist MMLU',m[m.ood==0].reset_index(drop=True)),('all incl ARC',m.reset_index(drop=True))):
    a=np.array([[cv(CONF,s,df),cv(CONF+PERM,s,df)] for s in range(10)])
    dl=a[:,1]-a[:,0]; print(f"{name} n={len(df)}: AUROC conf={a[:,0].mean():.3f}  conf+perm={a[:,1].mean():.3f}  gain={dl.mean():+.3f} (min {dl.min():+.3f}, max {dl.max():+.3f} over 10 CV seeds)")
# bootstrap CI of gain on in-dist using a fixed OOF pass
df=m[m.ood==0].reset_index(drop=True); rng=np.random.RandomState(0)
def oof(cols):
    o=np.zeros(len(df))
    for tr,te in StratifiedGroupKFold(5,shuffle=True,random_state=0).split(df,df.wrong,df.gid):
        o[te]=H(max_iter=100,max_depth=3,learning_rate=0.06,min_samples_leaf=15,random_state=0).fit(df.iloc[tr][cols],df.wrong.iloc[tr]).predict_proba(df.iloc[te][cols])[:,1]
    return o
a,b=oof(CONF),oof(CONF+PERM); g=[]
for _ in range(1000):
    i=rng.randint(0,len(df),len(df)); 
    if df.wrong.iloc[i].nunique()<2: continue
    g.append(roc_auc_score(df.wrong.iloc[i],b[i])-roc_auc_score(df.wrong.iloc[i],a[i]))
print("bootstrap gain 95% CI:",np.percentile(g,[2.5,97.5]).round(3))
