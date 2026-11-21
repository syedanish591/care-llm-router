exec(open('exp_cert_lodo.py').read().split("R={}")[0])
import json
from care_router.monitor import drift_report
from sklearn.model_selection import StratifiedGroupKFold
ind=d[d.ood==0].reset_index(drop=True); arc=d[d.ood==1].reset_index(drop=True)
rng=np.random.RandomState(0); ug=rng.permutation(ind.gid.unique()); A=set(ug[:int(.8*len(ug))])
tr=ind[ind.gid.isin(A)].copy(); ho=ind[~ind.gid.isin(A)].copy(); arc=arc.copy(); add_knn(tr,[ho,arc])
art={'reference':{}}; M={}; p01=np.quantile(tr.knn_sim_top,0.01)
for f in ('mc','nonmc'):
    t=tr[tr.fmtk==f]; o=np.zeros(len(t))
    for a,b in StratifiedGroupKFold(5,shuffle=True,random_state=0).split(t,t.wrong,t.gid):
        o[b]=mdl().fit(t.iloc[a][STAGE1[f]],t.iloc[a].wrong).predict_proba(t.iloc[b][STAGE1[f]])[:,1]
    M[f]=mdl().fit(t[STAGE1[f]],t.wrong)
    art['reference'][f]={'risk_stage1_deciles':list(np.quantile(o,np.linspace(0,1,11))),'knn_sim_top_deciles':list(np.quantile(t.knn_sim_top,np.linspace(0,1,11)))}
def recs(df,f):
    r1=M[f].predict_proba(df[STAGE1[f]])[:,1]
    return [{'format':f,'risk_stage1':float(a),'similarity':float(b),'novel_query':bool(b<p01),'decision':'keep_small'} for a,b in zip(r1,df.knn_sim_top)]
out={'held-out in-distribution (MC)':drift_report(recs(ho[ho.fmtk=='mc'],'mc'),art),
     'held-out in-distribution (non-MC)':drift_report(recs(ho[ho.fmtk=='nonmc'],'nonmc'),art),
     'ARC (new dataset)':drift_report(recs(arc,'mc'),art),
     'GSM8K-only traffic (held-out)':drift_report(recs(ho[ho.source=='GSM8K'],'nonmc'),art),
     'Arithmetic-only traffic (held-out)':drift_report(recs(ho[ho.source=='Arithmetic'],'nonmc'),art)}
for k2,v in out.items(): print(k2,'|',v['status'],'|',{f:{kk:vv for kk,vv in x.items() if kk not in('requests','escalation_rate')} for f,x in v['formats'].items() if x.get('requests')})
json.dump(out,open('r_drift_real.json','w'),indent=1)
