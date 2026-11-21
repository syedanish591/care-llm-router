"""care_final_v3.py -- CARE v3 = v2 + multiple-choice answers by MAJORITY over the 4 option orders (when the extra passes run).
Labels: wrong_maj = correctness of the majority answer (care_perm_answers.csv; elsewhere majority == original).
A fast-kept MC row returns the original answer (no permutations were run), so its label stays `wrong`.
CARE v2 base: two-stage risk scoring + multiple-choice skip rule at strict targets + similar-question history.
Two-stage only at the 15%/20% targets. Stage 1 (1 small-model pass): confidence features + kNN history  -> s1
   s1 <= a  : keep immediately          s1 >= b : escalate immediately
   otherwise: run the 3 extra passes, stage 2 (all features + kNN) -> s2
Composite score r = (-1+s1 | s2 | 2+s1); one threshold per format via fixed-sequence LTT (Clopper-Pearson, delta/2 per format).
MC rule: if no certifiable MC threshold exists at a target (10%), MC queries skip the small model and go straight to the large model.
Outputs: care_model_v3.joblib, care_thresholds_v3.json, final_results_v3.json"""
import sys,json,time,joblib; sys.path.insert(0,'.'); from base import *
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
KN=['knn_wrong','knn_wrong_w','knn_sim_mean','knn_sim_top']; K_NN=15
S1F={f:CONF+KN for f in FEATS}; S2F={f:FEATS[f]+KN for f in FEATS}
A_FRAC,B_RATE=0.5,0.75; MC_SKIP_ALPHAS=[0.10]; TWO_STAGE_ALPHAS=[0.15,0.20]   # at 10% the fast lanes cost ~8 points of coverage, so all non-skipped rows get the extra passes
t0=time.time(); ind,ood=load(); ood['gid']=-1-np.arange(len(ood))
G=pd.read_csv('perm_answers_graded.csv')[['query','maj_ok']].drop_duplicates('query')
for x in (ind,ood):
    mm=x[['query']].merge(G,on='query',how='left')
    x['wrong_maj']=np.where(mm.maj_ok.notna().values&(x.fmtk.values=='mc'),1-mm.maj_ok.fillna(0).astype(int).values,x.wrong.values)
print('MC acc original %.4f  majority %.4f'%(1-ind[ind.fmtk=='mc'].wrong.mean(),1-ind[ind.fmtk=='mc'].wrong_maj.mean()),flush=True)
def eff(t,s1,a,b): t=t.copy(); t['wrong']=np.where(s1<=a,t.wrong.values,t.wrong_maj.values); return t
class Emb:
    def __init__(s,texts):
        s.v=TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True,max_features=40000).fit(texts)
        s.svd=TruncatedSVD(128,random_state=0).fit(s.v.transform(texts))
    def __call__(s,x): return normalize(s.svd.transform(s.v.transform(x)))
def knn(Eq,Etr,wtr,gtr,gq=None,k=K_NN):
    S=Eq@Etr.T
    if gq is not None: S[gq[:,None]==gtr[None,:]]=-9
    idx=np.argsort(-S,axis=1)[:,:k]; sims=np.take_along_axis(S,idx,1); ws=np.clip(sims,0,None)+1e-6
    return np.c_[wtr[idx].mean(1),(wtr[idx]*ws).sum(1)/ws.sum(1),sims.mean(1),sims[:,0]]
def add_knn(tr,others):
    E=Emb(tr['query']); Etr=E(tr['query']); tr[KN]=knn(Etr,Etr,tr.wrong.values,tr.gid.values,tr.gid.values)
    for x in others: x[KN]=knn(E(x['query']),Etr,tr.wrong.values,tr.gid.values)
    return E,Etr
def oof1(df,f,k=3):
    o=np.zeros(len(df))
    for a,b in StratifiedGroupKFold(k,shuffle=True,random_state=0).split(df,df.wrong,df.gid):
        o[b]=mdl().fit(df.iloc[a][S1F[f]],df.iloc[a].wrong).predict_proba(df.iloc[b][S1F[f]])[:,1]
    return o
def choose_ab(s1,w,alpha):
    if alpha not in TWO_STAGE_ALPHAS: return -np.inf,np.inf
    o=np.argsort(s1); ss=s1[o]; ww=w[o]; cm=np.cumsum(ww)/np.arange(1,len(ww)+1)
    ok=np.where(cm<=A_FRAC*alpha)[0]; ok=ok[ok>=29]; a=ss[ok[-1]] if len(ok) else -np.inf
    rc=np.cumsum(ww[::-1])/np.arange(1,len(ww)+1); okb=np.where(rc>=B_RATE)[0]; okb=okb[okb>=29]
    b=ss[::-1][okb[-1]] if len(okb) else np.inf
    return float(a),float(b)
def comp(s1,s2,a,b): return np.where(s1<=a,-1+s1,np.where(s1>=b,2+s1,s2))
def ev(parts,lam,skip):
    e=evaluate({f:(t,r) for f,(t,r,_) in parts.items()},lam); passes=[]
    for f,(t,r,band) in parts.items(): passes.append(np.zeros(len(t)) if skip[f] else 1+3*band)
    p=np.concatenate(passes); e['avg_small_passes']=p.mean(); e['small_model_skipped']=(p==0).mean(); return e
# ---------------- 1. 100-split evaluation (in-distribution test + ARC OOD)
res={'design':dict(stage1=S1F['mc'],a_frac=A_FRAC,b_rate=B_RATE,mc_skip_alphas=MC_SKIP_ALPHAS,two_stage_alphas=TWO_STAGE_ALPHAS,knn_k=K_NN,embedding='TF-IDF(1-2gram)+SVD128 (no neural embedding available offline)')}
SPL=[]
for s in range(100):
    tr,ca,te=[x.copy() for x in splits(ind,s)]; oo=ood.copy(); add_knn(tr,[ca,te,oo]); d={}
    for f in FEATS:
        trf=tr[tr.fmtk==f]; m1=mdl().fit(trf[S1F[f]],trf.wrong); m2=mdl().fit(trf[S2F[f]],trf.wrong_maj); o1=oof1(trf,f)
        sc=lambda x:(m1.predict_proba(x[S1F[f]])[:,1],m2.predict_proba(x[S2F[f]])[:,1]) if len(x) else (np.zeros(0),np.zeros(0))
        d[f]=dict(o1=o1,wtr=trf.wrong.values,ca=(ca[ca.fmtk==f],*sc(ca[ca.fmtk==f])),te=(te[te.fmtk==f],*sc(te[te.fmtk==f])),ood=(oo[oo.fmtk==f],*sc(oo[oo.fmtk==f])))
    SPL.append(d)
print('split models',round(time.time()-t0),flush=True)
for alpha in ALPHAS:
    T=[];O=[]
    for d in SPL:
        lam={};pt={};po={};skip={}
        for f in FEATS:
            a,b=choose_ab(d[f]['o1'],d[f]['wtr'],alpha); c,c1,c2=d[f]['ca']
            lam[f]=pick(comp(c1,c2,a,b),eff(c,c1,a,b).wrong.values,alpha,DELTA/2)
            skip[f]=(f=='mc' and alpha in MC_SKIP_ALPHAS)
            if skip[f]: lam[f]=-np.inf
            for key,dst in (('te',pt),('ood',po)):
                t,t1,t2=d[f][key]; dst[f]=(eff(t,t1,a,b),comp(t1,t2,a,b),(t1>a)&(t1<b))
        T.append(ev(pt,lam,skip)); O.append(ev(po,lam,skip))
    r=summarize(T,alpha); ro=summarize(O,alpha)
    r.update({'ood_kept':ro['kept'],'ood_kept_err':ro['kept_err'],'ood_sys_acc':ro['sys_acc']})
    res[f'split_alpha_{alpha}']=r; print(alpha,r,flush=True)
# ---------------- 2. final artifact: OOF on all in-dist rows -> a,b and thresholds; models on all rows
E,Etr=add_knn(ind,[]); o1=np.zeros(len(ind)); o2=np.zeros(len(ind)); auc={}
for f in FEATS:
    idx=np.where(ind.fmtk==f)[0]; sub=ind.iloc[idx]
    for a,b in StratifiedGroupKFold(5,shuffle=True,random_state=0).split(sub,sub.wrong,sub.gid):
        o1[idx[b]]=mdl().fit(sub.iloc[a][S1F[f]],sub.iloc[a].wrong).predict_proba(sub.iloc[b][S1F[f]])[:,1]
        o2[idx[b]]=mdl().fit(sub.iloc[a][S2F[f]],sub.iloc[a].wrong_maj).predict_proba(sub.iloc[b][S2F[f]])[:,1]
    auc[f]={'stage1':round(roc_auc_score(sub.wrong,o1[idx]),4),'stage2':round(roc_auc_score(sub.wrong_maj,o2[idx]),4)}
res['oof_auc']=auc
models={f:{'stage1':mdl().fit(ind[ind.fmtk==f][S1F[f]],ind[ind.fmtk==f].wrong),'stage2':mdl().fit(ind[ind.fmtk==f][S2F[f]],ind[ind.fmtk==f].wrong_maj)} for f in FEATS}
th={}; tab={}; W=ind.wrong.values; Lk=ind.lok.values
for alpha in ALPHAS:
    th[str(alpha)]={}; keep=np.zeros(len(ind),bool); WE=W.copy(); passes=np.zeros(len(ind))
    for f in FEATS:
        m=(ind.fmtk==f).values; a,b=choose_ab(o1[m],W[m],alpha); r=comp(o1[m],o2[m],a,b); we=np.where(o1[m]<=a,W[m],ind.wrong_maj.values[m])
        skip=(f=='mc' and alpha in MC_SKIP_ALPHAS); lam=-np.inf if skip else pick(r,we,alpha,DELTA/2)
        th[str(alpha)][f]={'skip_small_model':bool(skip or not np.isfinite(lam)),'fast_keep_if_s1_le':(None if not np.isfinite(a) else a),'fast_escalate_if_s1_ge':(None if not np.isfinite(b) else b),'threshold':(None if not np.isfinite(lam) else float(lam))}
        keep[m]=r<=lam; WE[m]=we; passes[m]=0 if skip else 1+3*((o1[m]>a)&(o1[m]<b))
    tab[str(alpha)]=dict(share_escalated=round(1-keep.mean(),4),kept_error=round(float(WE[keep].mean()),4),system_acc=round(float(np.where(keep,1-WE,Lk).mean()),4),avg_small_passes=round(passes.mean(),3))
    print('artifact',alpha,th[str(alpha)],tab[str(alpha)],flush=True)
res['artifact_thresholds_oof']=tab
joblib.dump({'models':models,'stage1_features':S1F,'stage2_features':S2F,'knn':{'tfidf':E.v,'svd':E.svd,'note':'embed = l2-normalise(svd.transform(tfidf.transform(texts)))','train_emb':Etr,'train_wrong':W,'k':K_NN},'version':'v3','mc_answer':'majority over original + 3 cyclic shifts when extra passes run; original otherwise; tie -> original'},'care_model_v3.joblib')
json.dump({'thresholds':th,'delta':DELTA,'min_keep':MIN_KEEP,'alphas':ALPHAS,
  'rule':'MC answer = majority over the 4 option orders whenever the extra passes run. compute s1 (stage1 features after 1 greedy pass). if skip_small_model: escalate without calling the small model. elif s1<=fast_keep: composite=-1+s1; elif s1>=fast_escalate: composite=2+s1; else run 3 extra passes, composite=s2. keep small answer iff composite<=threshold. loop/empty/unparsed => escalate.'},
  open('care_thresholds_v3.json','w'),indent=1)
json.dump(res,open('final_results_v3.json','w'),indent=1); print('secs',round(time.time()-t0))
