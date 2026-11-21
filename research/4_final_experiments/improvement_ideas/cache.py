import sys,pickle; sys.path.insert(0,'.'); from base import *
ind,ood=load(); C=[]
for s in range(100):
    tr,ca,te=splits(ind,s); d={}
    for f in FEATS:
        m=mdl().fit(tr[tr.fmtk==f][FEATS[f]],tr[tr.fmtk==f].wrong); c=ca[ca.fmtk==f]; t=te[te.fmtk==f]
        d[f]=(c.index.values,m.predict_proba(c[FEATS[f]])[:,1],t.index.values,m.predict_proba(t[FEATS[f]])[:,1])
    C.append(d)
pickle.dump(C,open('cache_scores.pkl','wb')); print('done')
