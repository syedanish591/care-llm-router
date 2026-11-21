exec(open('exp_cert_lodo.py').read().split("R={}")[0])
import json
ind=d[d.ood==0].reset_index(drop=True).copy()
res={a:[] for a in (0.10,0.15,0.20)}
for s in range(100):
    rng=np.random.RandomState(s); ug=rng.permutation(ind.gid.unique()); n=len(ug); A=set(ug[:int(.45*n)]); B=set(ug[int(.45*n):int(.80*n)])
    tr=ind[ind.gid.isin(A)].copy(); ca=ind[ind.gid.isin(B)].copy(); te=ind[~ind.gid.isin(A|B)].copy(); add_knn(tr,[ca,te])
    f='nonmc'; t1=tr[tr.fmtk==f]; c1=ca[ca.fmtk==f]; e1=te[te.fmtk==f]
    m1=mdl().fit(t1[STAGE1[f]],t1.wrong); m2=mdl().fit(t1[STAGE2[f]],t1.wrong)
    sc1=m1.predict_proba(c1[STAGE1[f]])[:,1]; st1=m1.predict_proba(e1[STAGE1[f]])[:,1]
    sc2=m2.predict_proba(c1[STAGE2[f]])[:,1]; st2=m2.predict_proba(e1[STAGE2[f]])[:,1]
    w=e1.wrong.values; lk=e1.lok.values
    for a in res:
        l1=pick(sc1,c1.wrong.values,a,DELTA/4); k1=st1<=l1
        l2=pick(sc2,c1.wrong.values,a,DELTA/2); k2=st2<=l2
        res[a].append((k1.mean(), w[k1].mean() if k1.any() else 0, np.where(k1,1-w,lk).mean(), k2.mean(), w[k2].mean() if k2.any() else 0, np.where(k2,1-w,lk).mean()))
out={}
for a,v in res.items():
    v=np.array(v); out[str(a)]={'fast(1 pass)':{'kept':round(v[:,0].mean(),4),'kept_err':round(v[:,1].mean(),4),'sys_acc':round(v[:,2].mean(),4),'viol':round(np.mean(v[:,1]>a),3)},
                                'full(4 passes)':{'kept':round(v[:,3].mean(),4),'kept_err':round(v[:,4].mean(),4),'sys_acc':round(v[:,5].mean(),4),'viol':round(np.mean(v[:,4]>a),3)}}
print(json.dumps(out,indent=1)); json.dump(out,open('r_fast_nonmc_d4.json','w'),indent=1)
