import pandas as pd, numpy as np
from sklearn.metrics import roc_auc_score
d=pd.read_csv('phaseB_unified_fmt.csv'); full=pd.read_csv('care_full_results.csv'); g1=pd.read_csv('care_greedy_small.csv')
d['wrong']=(~d.small_ok.astype(bool)).astype(int)
print("== loops/errors in collector file")
print(full[['small_loop','small_error']].notna().sum().to_dict(), full.small_decoding.value_counts().to_dict())
lp=full[full.small_loop.fillna(0)==1]; print("loop rows:",len(lp), "in unified:", d['query'].isin(lp['query']).sum())
print("== label flip between greedy runs (run1 small_correct_g vs unified small_ok)")
m=d.merge(g1[['query','small_correct_g']].drop_duplicates('query'),on='query')
m['r1']=m.small_correct_g.astype(bool); m['r2']=m.small_ok.astype(bool)
print(len(m),"agree",(m.r1==m.r2).mean())
m['flip']=(m.r1!=m.r2).astype(int)
print(m.groupby('format').flip.agg(['mean','sum','count']))
print(m.groupby('tier').flip.agg(['mean','sum','count']))
m['conf_bin']=pd.qcut(m.lp_mean,5,labels=False)
print(m.groupby('conf_bin').flip.agg(['mean','count']))
print("flip rate when run2 wrong vs right:",m.groupby('r2').flip.mean().to_dict())
from scipy.stats import chi2_contingency
print("chi2 flip~tier p=",chi2_contingency(pd.crosstab(m.tier,m.flip))[1], " flip~conf_bin p=",chi2_contingency(pd.crosstab(m.conf_bin,m.flip))[1])
print("== era: row order in collector file")
full['pos']=np.arange(len(full)); full['era']=pd.qcut(full.pos,3,labels=['early','mid','late'])
print(full.groupby(['tier','era'],observed=True).small_correct.agg(['mean','count']).to_string())
print("== single-feature AUROC for wrong (in-dist)")
ind=d[d.ood==0]
for c in ['lp_mean','lp_min','first_margin','first_entropy','mean_entropy','max_entropy','ans_len','small_completion_tokens','sc_agree']:
    x=ind[c].fillna(0); a=roc_auc_score(ind.wrong,x); print(f"{c:26s} {max(a,1-a):.3f}")
print("by format AUROC lp_mean:",{f:round(max(roc_auc_score(s.wrong,s.lp_mean),1-roc_auc_score(s.wrong,s.lp_mean)),3) for f,s in ind.groupby('format') if s.wrong.nunique()>1})
