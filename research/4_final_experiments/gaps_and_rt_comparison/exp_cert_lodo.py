import sys, json, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
sys.path[:0]=['lib','.']
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from care_router.train import mdl, pick, DELTA, LET
from care_router.features import STAGE1, STAGE2, KN, OS2, SC, PERM, embed, knn_features, os_features, orig_index
D='data/'
d=pd.read_csv(D+'phaseB_unified_fmt.csv'); p=pd.read_csv(D+'care_perm.csv').drop_duplicates('query')
d=d.merge(p,on='query',how='left'); d[SC+PERM]=d[SC+PERM].fillna(0)
d['wrong']=(~d.small_ok.astype(bool)).astype(int); d['lok']=d.large_ok.astype(bool).astype(int)
d['fmtk']=np.where(d.format=='mc_letter','mc','nonmc')
o=pd.read_csv(D+'care_optscore.csv').drop_duplicates('query').merge(d[['query','small_answer_g']].drop_duplicates('query'),on='query')
rows=[]
for _,r in o.iterrows():
    P=[[r['s%d_p%s'%(s,L)] for L in LET] for s in range(4)]; f=os_features(P,orig_index(r['small_answer_g'])); f.pop('os_argmax_letter',None)
    f['query']=r['query']; f['rt_mc_conf']=max(P[0]); rows.append(f)
d=d.merge(pd.DataFrame(rows),on='query',how='left'); d[OS2]=d[OS2].fillna(0)
d['gid']=d.group.astype('category').cat.codes.astype('int64')
m_=d.gid<0; d.loc[m_,'gid']=100000+np.arange(m_.sum())
d['source']=np.where(d.ood==1,'ARC',d.tier.map({'medium_mmlu':'MMLU','hard_math':'GSM8K','easy_arithmetic':'Arithmetic','easy_factual':'Factual'}))
def add_knn(tr,others):
    tf=TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True,max_features=40000).fit(tr['query'])
    k={'tfidf':tf,'svd':TruncatedSVD(min(128,tf.transform(tr['query']).shape[1]-1),random_state=0).fit(tf.transform(tr['query']))}
    E=embed(k,tr['query']); tr[KN]=knn_features(E,E,tr.wrong.values,tr.gid.values,tr.gid.values)
    for x in others: x[KN]=knn_features(embed(k,x['query']),E,tr.wrong.values,tr.gid.values)
R={}
# ---------------- #8 certainty analysis (in-distribution, OOF stage-2 risk)
ind=d[d.ood==0].reset_index(drop=True).copy(); add_knn(ind,[])
oof=np.zeros(len(ind))
for f in ('mc','nonmc'):
    idx=np.where(ind.fmtk==f)[0]; sub=ind.iloc[idx]
    for a,b in StratifiedGroupKFold(5,shuffle=True,random_state=0).split(sub,sub.wrong,sub.gid):
        oof[idx[b]]=mdl().fit(sub.iloc[a][STAGE2[f]],sub.iloc[a].wrong).predict_proba(sub.iloc[b][STAGE2[f]])[:,1]
ind['risk']=oof
cert={}
for f,sig in [('mc','rt_mc_conf'),('mc','first_top1_prob'),('nonmc','first_top1_prob')]:
  s0=ind[ind.fmtk==f]; cert['quantiles %s %s'%(f,sig)]={str(q):round(float(s0[sig].quantile(q)),4) for q in (0.5,0.75,0.9,0.95,0.99,1.0)}
  for thr in (0.90,0.95,'top10%'):
    s=s0; t=float(s[sig].quantile(0.9)) if thr=='top10%' else thr; c=s[s[sig]>=t]
    e={'threshold':round(t,4),'rows':len(s),'near_certain_share':round(len(c)/len(s),4),'error_when_near_certain':round(c.wrong.mean(),4) if len(c) else None,
       'error_overall':round(s.wrong.mean(),4),'wrong_answers_among_near_certain':int(c.wrong.sum())}
    if len(c)>20 and c.wrong.nunique()>1:
        e['auroc_signal_itself_within_near_certain']=round(roc_auc_score(c.wrong,-c[sig]),4)
        e['auroc_CARE_risk_within_near_certain']=round(roc_auc_score(c.wrong,c.risk),4)
        for g in (['perm_agree','os_top','knn_wrong_w'] if f=='mc' else ['sc_agree','sc_match_greedy','knn_wrong_w']):
            e['auroc_%s_within'%g]=round(roc_auc_score(c.wrong,-c[g] if g!='knn_wrong_w' else c[g]),4)
    cert['%s | %s >= %s'%(f,sig,thr)]=e
R['certainty']=cert; print(json.dumps(cert,indent=1),flush=True)
# ---------------- #16 leave-one-dataset-out
def run_lodo(train_sources, test_source, f, alphas=(0.10,0.15,0.20), reps=20):
    pool=d[(d.source.isin(train_sources))&(d.fmtk==f)].reset_index(drop=True); test=d[(d.source==test_source)&(d.fmtk==f)].reset_index(drop=True)
    out={a:[] for a in alphas}
    for rep in range(reps):
        rng=np.random.RandomState(rep); ug=rng.permutation(pool.gid.unique()); cut=set(ug[:int(.56*len(ug))])
        tr=pool[pool.gid.isin(cut)].copy(); ca=pool[~pool.gid.isin(cut)].copy(); te=test.copy(); add_knn(tr,[ca,te])
        m=mdl().fit(tr[STAGE2[f]],tr.wrong); sc=m.predict_proba(ca[STAGE2[f]])[:,1]; st=m.predict_proba(te[STAGE2[f]])[:,1]
        for a in alphas:
            lam=pick(sc,ca.wrong.values,a,DELTA/2); keep=st<=lam; w=te.wrong.values
            out[a].append((keep.mean(), w[keep].mean() if keep.any() else np.nan, roc_auc_score(w,st)))
    res={}
    for a in alphas:
        k=np.array(out[a]); res[str(a)]={'kept_local':round(np.nanmean(k[:,0]),4),'kept_error':round(np.nanmean(k[:,1]),4) if np.isfinite(k[:,1]).any() else None,
             'violation_rate':round(np.mean([x>a for x in k[:,1] if np.isfinite(x)]),4) if np.isfinite(k[:,1]).any() else None,'auroc_on_heldout':round(k[:,2].mean(),4)}
    return {'train_on':train_sources,'test_on':test_source,'n_train_pool':len(pool),'n_test':len(test),'test_small_error':round(test.wrong.mean(),4),'by_target':res}
L={}
L['MC: calibrate on MMLU -> test ARC']=run_lodo(['MMLU'],'ARC','mc')
L['MC: calibrate on ARC -> test MMLU']=run_lodo(['ARC'],'MMLU','mc')
L['NonMC: calibrate on Arithmetic+Factual -> test GSM8K']=run_lodo(['Arithmetic','Factual'],'GSM8K','nonmc')
L['NonMC: calibrate on GSM8K+Factual -> test Arithmetic']=run_lodo(['GSM8K','Factual'],'Arithmetic','nonmc')
L['NonMC: calibrate on GSM8K+Arithmetic -> test Factual (43 rows, indicative)']=run_lodo(['GSM8K','Arithmetic'],'Factual','nonmc')
R['lodo']=L
for k,v in L.items(): print(k, v['n_train_pool'], v['n_test'], 'small err', v['test_small_error'], v['by_target'],flush=True)
json.dump(R,open('r_cert_lodo.json','w'),indent=1)
