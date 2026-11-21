import sys,json; sys.path.insert(0,'.'); from base import *
ind,ood=load(); out={}
for f,top_den,mcol,agcol,k in [('mc',4,'perm_match_orig','perm_agree',3),('nonmc',3,'sc_match_greedy','sc_agree',3)]:
    x=ind[ind.fmtk==f].copy()
    if f=='nonmc': x=x[x.sc_agree>0]   # rows with samples
    m=np.round(x[mcol]*k).astype(int); t=np.round(x[agcol]*top_den).astype(int)
    differs=(t>1+m) if f=='mc' else (t>1+m)
    tie=(t==1+m)&(m<k)&(t>=2) if f=='mc' else (t==1+m)&(t>=2)&(x[mcol]<1)
    n=len(x); X=int(((differs)&(x.wrong==1)).sum()); Y=int(((differs)&(x.wrong==0)).sum())
    out[f]=dict(rows=n,acc_original=round(1-x.wrong.mean(),4),majority_differs=int(differs.sum()),
        differs_and_original_wrong=X,differs_and_original_right=Y,ties=int(tie.sum()),
        best_case_acc=round((n-x.wrong.sum()+X-Y)/n,4),worst_case_acc=round((n-x.wrong.sum()-Y)/n,4))
    print(f,out[f])
json.dump(out,open('r1_majority.json','w'),indent=1)
