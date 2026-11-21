exec(open('exp_cert_lodo.py').read().split("R={}")[0])
import json
def ks(a,b):
    from scipy.stats import ks_2samp; return ks_2samp(a,b).statistic
def run(train_sources,test_source,f,reps=10,alphas=(0.10,0.15,0.20)):
    pool=d[(d.source.isin(train_sources))&(d.fmtk==f)].reset_index(drop=True); test=d[(d.source==test_source)&(d.fmtk==f)].reset_index(drop=True)
    acc={}
    for rep in range(reps):
        rng=np.random.RandomState(rep); ug=rng.permutation(pool.gid.unique()); cut=set(ug[:int(.56*len(ug))])
        tr=pool[pool.gid.isin(cut)].copy(); ca=pool[~pool.gid.isin(cut)].copy(); te=test.copy(); add_knn(tr,[ca,te])
        m=mdl().fit(tr[STAGE2[f]],tr.wrong); sc=m.predict_proba(ca[STAGE2[f]])[:,1]; st=m.predict_proba(te[STAGE2[f]])[:,1]
        for q in (0.01,0.05):
            thr=np.quantile(ca.knn_sim_top,q); nov=te.knn_sim_top.values<thr
            acc.setdefault(('novel_rate',q),[]).append(nov.mean())
            for a in alphas:
                lam=pick(sc,ca.wrong.values,a,DELTA/2); keep=(st<=lam)&~nov; w=te.wrong.values
                acc.setdefault(('guard',q,a),[]).append((keep.mean(), w[keep].mean() if keep.any() else 0.0))
        acc.setdefault('ks_knn_sim',[]).append(ks(ca.knn_sim_top,te.knn_sim_top)); acc.setdefault('ks_risk',[]).append(ks(sc,st))
        acc.setdefault('ks_risk_indist',[]).append(ks(sc[:len(sc)//2],sc[len(sc)//2:]))
    out={'novel_rate_p01':round(np.mean(acc[('novel_rate',0.01)]),3),'novel_rate_p05':round(np.mean(acc[('novel_rate',0.05)]),3),
         'KS_similarity_shift':round(np.mean(acc['ks_knn_sim']),3),'KS_risk_shift':round(np.mean(acc['ks_risk']),3),'KS_risk_no_shift_reference':round(np.mean(acc['ks_risk_indist']),3)}
    for q in (0.01,0.05):
        for a in alphas:
            k=np.array(acc[('guard',q,a)]); out['guard_p%02d_a%.2f'%(int(q*100),a)]={'kept':round(k[:,0].mean(),3),'kept_err':round(k[:,1].mean(),3),'viol':round(np.mean(k[:,1]>a),2)}
    return out
G={}
for name,(trs,tes,f) in {'MMLU->ARC':(['MMLU'],'ARC','mc'),'ARC->MMLU':(['ARC'],'MMLU','mc'),'Arith+Fact->GSM8K':(['Arithmetic','Factual'],'GSM8K','nonmc'),
                         'GSM8K+Fact->Arith':(['GSM8K','Factual'],'Arithmetic','nonmc')}.items():
    G[name]=run(trs,tes,f); print(name,json.dumps(G[name]),flush=True)
json.dump(G,open('r_lodo_guard.json','w'),indent=1)
