import pandas as pd, numpy as np, warnings, json; warnings.filterwarnings('ignore')
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingClassifier as H
from sklearn.model_selection import StratifiedGroupKFold
from scipy.stats import rankdata
Z=np.load('/mnt/user-data/uploads/probe_feats.npz'); pin=pd.read_csv('/mnt/user-data/outputs/probe_input.csv')
d=pd.read_csv('phaseB_unified_fmt.csv'); perm=pd.read_csv('care_perm.csv').drop_duplicates('query')
CONF=['lp_mean','lp_min','lp_first5_mean','lp_ntokens','first_margin','first_entropy','first_top1_prob','mean_margin','min_margin','mean_entropy','max_entropy','small_completion_tokens','ans_len']
SC=['sc_agree','sc_nuniq','sc_match_greedy','sc_unparsed']; PERM=['perm_agree','perm_nuniq','perm_match_orig','perm_unparsed']
d=d.merge(perm,on='query',how='left'); d[SC+PERM]=d[SC+PERM].fillna(0)
d=d.drop_duplicates('query').reset_index(drop=True); assert (d['query'].values==pin['query'].values).all()
d['wrong']=pin.wrong.values; d['fmtk']=pin.fmtk.values; d['gid']=pin.gid.values; d['ood']=pin.ood.values; d['row']=np.arange(len(d))
ind=d[d.ood==0].reset_index(drop=True)
FE={'mc':CONF+PERM,'nonmc':CONF+SC}
def gbm(): return H(max_iter=120,max_depth=3,learning_rate=0.06,min_samples_leaf=20,random_state=0)
out={}
for f in ('mc','nonmc'):
    s=ind[ind.fmtk==f].reset_index(drop=True); y=s.wrong.values; g=s.gid.values
    folds=list(StratifiedGroupKFold(5,shuffle=True,random_state=0).split(s,y,g))
    base=np.zeros(len(s))
    for tr,te in folds: base[te]=gbm().fit(s.iloc[tr][FE[f]],y[tr]).predict_proba(s.iloc[te][FE[f]])[:,1]
    print(f"\n=== {f} n={len(s)} wrong={y.mean():.3f}  existing-model OOF AUROC={roc_auc_score(y,base):.3f}")
    best=None; table=[]
    for kind in ('last','mean'):
        for L in (8,12,16,20,24,28,32):
            X=Z[f'{kind}_{L}'][s.row.values].astype('float32'); o=np.zeros(len(s))
            for tr,te in folds:
                m=make_pipeline(StandardScaler(),LogisticRegression(C=0.002,max_iter=300)).fit(X[tr],y[tr]); o[te]=m.predict_proba(X[te])[:,1]
            a=roc_auc_score(y,o); rk=(rankdata(o)+rankdata(base))/2; ar=roc_auc_score(y,rk)
            table.append((kind,L,a,ar)); 
            if best is None or a>best[2]: best=(kind,L,a,ar,o)
    for k,L,a,ar in table: print(f"  {k:4s} L{L:<2d} probe-alone AUROC={a:.3f}   rank-avg with existing={ar:.3f} ({ar-roc_auc_score(y,base):+.3f})")
    kind,L,a,ar,o=best; print(f"  BEST probe: {kind} L{L} alone={a:.3f}; avg-with-existing={ar:.3f}")
    # stack: GBM on existing features + probe OOF prob (probe OOF made on same folds => slight optimism; also report logistic stack of two scores)
    s2=s.copy(); s2['probe']=o; st=np.zeros(len(s))
    for tr,te in folds: st[te]=gbm().fit(s2.iloc[tr][FE[f]+['probe']],y[tr]).predict_proba(s2.iloc[te][FE[f]+['probe']])[:,1]
    lg=np.zeros(len(s)); Xs=np.c_[np.log(base/(1-base+1e-9)+1e-9),np.log(o/(1-o+1e-9)+1e-9)]
    for tr,te in folds: lg[te]=LogisticRegression().fit(Xs[tr],y[tr]).predict_proba(Xs[te])[:,1]
    print(f"  stacked GBM(existing+probe)={roc_auc_score(y,st):.3f}   logistic(2 scores)={roc_auc_score(y,lg):.3f}   baseline={roc_auc_score(y,base):.3f}")
    out[f]=dict(base=roc_auc_score(y,base),best=(kind,L,a),avg=ar,stack_gbm=roc_auc_score(y,st),stack_lr=roc_auc_score(y,lg))
json.dump(out,open('/tmp/p5.json','w'),default=float)
