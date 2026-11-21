import sys,json; sys.path.insert(0,'.'); from base import *
ind,ood=load(); print(len(ind),len(ood), ind.fmtk.value_counts().to_dict(), 'has_perm mc:',ind[ind.fmtk=='mc'].has_perm.mean())
R={}
for alpha in ALPHAS:
    T=[]
    for s in range(100):
        tr,ca,te=splits(ind,s); lam={}; parts={}
        for f in FEATS:
            m=mdl().fit(tr[tr.fmtk==f][FEATS[f]],tr[tr.fmtk==f].wrong); c=ca[ca.fmtk==f]
            lam[f]=pick(m.predict_proba(c[FEATS[f]])[:,1],c.wrong.values,alpha,DELTA/2)
            t=te[te.fmtk==f]; parts[f]=(t,m.predict_proba(t[FEATS[f]])[:,1])
        T.append(evaluate(parts,lam))
    R[alpha]=summarize(T,alpha); print(alpha,R[alpha])
json.dump(R,open('r0_baseline.json','w'),indent=1)
