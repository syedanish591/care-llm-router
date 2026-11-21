exec(open('exp_cert_lodo.py').read().split("R={}")[0])
import json
def run(train_sources,test_source,f,ns=(100,200,300),reps=20,alphas=(0.10,0.15,0.20)):
    pool=d[(d.source.isin(train_sources))&(d.fmtk==f)].reset_index(drop=True); test=d[(d.source==test_source)&(d.fmtk==f)].reset_index(drop=True)
    acc={}
    for rep in range(reps):
        rng=np.random.RandomState(rep); tr=pool.copy(); te=test.copy(); add_knn(tr,[te])
        m=mdl().fit(tr[STAGE2[f]],tr.wrong); st=m.predict_proba(te[STAGE2[f]])[:,1]; w=te.wrong.values
        perm=rng.permutation(len(te))
        for n in ns:
            if n>=len(te)-100: continue
            ci,ti=perm[:n],perm[n:]
            for a in alphas:
                lam=pick(st[ci],w[ci],a,DELTA/2); keep=st[ti]<=lam
                acc.setdefault((n,a),[]).append((keep.mean(), w[ti][keep].mean() if keep.any() else 0.0))
    return {'n%d_a%.2f'%(n,a):{'kept':round(np.array(v)[:,0].mean(),3),'kept_err':round(np.array(v)[:,1].mean(),3),'viol':round(np.mean(np.array(v)[:,1]>a),2)} for (n,a),v in acc.items()}
G={}
for name,(trs,tes,f) in {'ARC->MMLU':(['ARC'],'MMLU','mc'),'Arith+Fact->GSM8K':(['Arithmetic','Factual'],'GSM8K','nonmc')}.items():
    G[name]=run(trs,tes,f); print(name,json.dumps(G[name]),flush=True)
json.dump(G,open('r_recal.json','w'),indent=1)
