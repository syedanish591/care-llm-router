import sys,json,pickle,time; sys.path.insert(0,'.'); from base import *
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import normalize
ind,ood=load(); W=ind.wrong.values; t0=time.time(); C=pickle.load(open('cache_scores.pkl','rb'))
KN=['knn_wrong','knn_wrong_w','knn_sim_mean','knn_sim_top']
def emb_model(texts):
    v=TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True,max_features=40000).fit(texts)
    svd=TruncatedSVD(128,random_state=0).fit(v.transform(texts)); return lambda x: normalize(svd.transform(v.transform(x)))
def knn(Eq,Etr,wtr,gtr,gq=None,k=15):
    S=Eq@Etr.T
    if gq is not None: S[gq[:,None]==gtr[None,:]]=-9
    idx=np.argsort(-S,axis=1)[:,:k]; sims=np.take_along_axis(S,idx,1); ws=np.clip(sims,0,None)+1e-6
    return np.c_[wtr[idx].mean(1),(wtr[idx]*ws).sum(1)/ws.sum(1),sims.mean(1),sims[:,0]]
def qmodel(tr):
    v=TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True).fit(tr['query'])
    lr=LogisticRegression(C=2,max_iter=2000).fit(v.transform(tr['query']),tr.wrong); return lambda d: lr.predict_proba(v.transform(d['query']))[:,1]
R={}
# ---- OOF AUROC
oq=np.zeros(len(ind)); ob=np.zeros(len(ind)); ok=np.zeros(len(ind)); okn=np.zeros(len(ind))
for a,b in StratifiedGroupKFold(5,shuffle=True,random_state=0).split(ind,ind.wrong,ind.gid):
    tr=ind.iloc[a].copy(); te=ind.iloc[b].copy(); oq[b]=qmodel(tr)(te)
    E=emb_model(tr['query']); Etr=E(tr['query'])
    tr[KN]=knn(Etr,Etr,tr.wrong.values,tr.gid.values,tr.gid.values); te[KN]=knn(E(te['query']),Etr,tr.wrong.values,tr.gid.values)
    for f in FEATS:
        ia=(tr.fmtk==f).values; ib=(te.fmtk==f).values; pos=b[ib]
        ob[pos]=mdl().fit(tr[ia][FEATS[f]],tr[ia].wrong).predict_proba(te[ib][FEATS[f]])[:,1]
        ok[pos]=mdl().fit(tr[ia][FEATS[f]+KN],tr[ia].wrong).predict_proba(te[ib][FEATS[f]+KN])[:,1]
    okn[b]=te.knn_wrong_w.values
R['oof_auc']={'query_only_tfidf_lr':round(roc_auc_score(W,oq),4),'knn_history_alone':round(roc_auc_score(W,okn),4),
  'pooled':{'baseline':round(roc_auc_score(W,ob),4),'with_knn':round(roc_auc_score(W,ok),4)}}
for f in FEATS:
    m=(ind.fmtk==f).values; R['oof_auc'][f]={'baseline':round(roc_auc_score(W[m],ob[m]),4),'with_knn':round(roc_auc_score(W[m],ok[m]),4),'query_only':round(roc_auc_score(W[m],oq[m]),4),'knn_alone':round(roc_auc_score(W[m],okn[m]),4)}
print(R['oof_auc'],round(time.time()-t0),flush=True)
# ---- per split cache: kNN-model scores, gate scores
K=[]
for s in range(100):
    tr,ca,te=[x.copy() for x in splits(ind,s)]
    E=emb_model(tr['query']); Etr=E(tr['query']); tr[KN]=knn(Etr,Etr,tr.wrong.values,tr.gid.values,tr.gid.values)
    for x in (ca,te): x[KN]=knn(E(x['query']),Etr,tr.wrong.values,tr.gid.values)
    o=np.zeros(len(tr))
    for a,b in StratifiedGroupKFold(3,shuffle=True,random_state=0).split(tr,tr.wrong,tr.gid): o[b]=qmodel(tr.iloc[a])(tr.iloc[b])
    qf=qmodel(tr); d={'oof_q':o,'w_tr':tr.wrong.values,'q_ca':pd.Series(qf(ca),ca.index),'q_te':pd.Series(qf(te),te.index)}
    for f in FEATS:
        trf=tr[tr.fmtk==f]; m=mdl().fit(trf[FEATS[f]+KN],trf.wrong); c=ca[ca.fmtk==f]; t=te[te.fmtk==f]
        d[f]=(c.index.values,m.predict_proba(c[FEATS[f]+KN])[:,1],t.index.values,m.predict_proba(t[FEATS[f]+KN])[:,1])
    K.append(d)
print('split cache',round(time.time()-t0),flush=True)
def gate_thr(o,w,rate):
    oo=np.argsort(-o); rc=np.cumsum(w[oo])/np.arange(1,len(oo)+1); okk=np.where(rc>=rate)[0]; okk=okk[okk>=19]
    return o[oo][okk[-1]] if len(okk) else np.inf
def run(alpha,src,gate=None):
    T=[]
    for d,k in zip(C if src=='base' else K,K):
        g=gate_thr(k['oof_q'],k['w_tr'],gate) if gate else np.inf
        lam={}; parts={}; gl=[]
        for f in FEATS:
            ci,cs,ti,ts=d[f]
            gc=k['q_ca'].loc[ci].values>=g; gt=k['q_te'].loc[ti].values>=g
            lam[f]=pick(np.where(gc,np.inf,cs),W[ci],alpha,DELTA/2); parts[f]=(ind.loc[ti],np.where(gt,np.inf,ts)); gl.append(np.c_[gt,W[ti]])
        e=evaluate(parts,lam); G=np.concatenate(gl); e['gated_share']=G[:,0].mean(); e['gated_but_small_right']=((G[:,0]==1)&(G[:,1]==0)).mean(); T.append(e)
    return summarize(T,alpha)
for alpha in ALPHAS:
    R[str(alpha)]={'baseline':run(alpha,'base'),'idea8 +kNN history':run(alpha,'knn'),
                   'idea11 gate >=85% wrong':run(alpha,'base',0.85),'idea11 gate >=75% wrong':run(alpha,'base',0.75)}
    for kk,v in R[str(alpha)].items(): print(alpha,kk,{x:v.get(x) for x in ['kept','kept_err','sys_acc','viol','kept_mc','kept_nonmc','gated_share','gated_but_small_right']},flush=True)
json.dump(R,open('r11_8.json','w'),indent=1); print('secs',round(time.time()-t0))
