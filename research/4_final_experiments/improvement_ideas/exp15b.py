import sys,json,pickle,time; sys.path.insert(0,'.'); from base import *
from scipy.stats import binom
ind,ood=load(); C=pickle.load(open('cache_scores.pkl','rb'))
def hoeff(k,n,dl): return min(1,k/n+np.sqrt(np.log(1/dl)/(2*n)))
def hb_ucb(k,n,dl):
    rhat=k/n
    def h1(y,a):
        y=min(max(y,1e-12),1-1e-12); return y*np.log(y/a)+(1-y)*np.log((1-y)/(1-a))
    def p(a): return min(np.exp(-n*h1(min(rhat,a),a)), np.e*binom.cdf(np.ceil(n*rhat),n,a))
    lo,hi=rhat,1.0
    for _ in range(40):
        mid=(lo+hi)/2
        if p(mid)>dl: lo=mid
        else: hi=mid
    return hi
t=time.time(); cmp=[]
for n,k in [(100,6),(200,12),(400,24),(800,48)]:
    r=[cpu(k,n,0.05),hb_ucb(k,n,0.05),hoeff(k,n,0.05)]; cmp.append([n,k]+[round(x,4) for x in r]); print('n=%d k=%d  CP %.4f  HB %.4f  Hoeffding %.4f'%(n,k,*r),flush=True)
W=ind.wrong.values; L=ind.lok.values
def crc_pick(sc,w,alpha):
    o=np.argsort(sc); ss=sc[o]; cw=np.cumsum(w[o]); best=-np.inf
    for i in range(MIN_KEEP-1,len(ss)):
        if (cw[i]+1)/(i+2)<=alpha and not (i+1<len(ss) and ss[i+1]==ss[i]): best=ss[i]
    return best
def run(alpha,dl,grid,ucb=cpu,crc=False):
    T=[]
    for d in C:
        lam={}; parts={}
        for f,(ci,cs,ti,ts) in d.items():
            lam[f]=crc_pick(cs,W[ci],alpha) if crc else pick(cs,W[ci],alpha,dl,grid=grid,ucb=ucb)
            parts[f]=(ind.loc[ti],ts)
        T.append(evaluate(parts,lam))
    return summarize(T,alpha)
G20=np.arange(0.05,1.0001,0.05); G100=np.arange(0.01,1.0001,0.01)
R={'bound_table_n_k_CP_HB_Hoeffding_delta0.05':cmp}
for alpha in ALPHAS:
    R[str(alpha)]={
      'baseline (CP, delta/2 per format, 20-step grid)':run(alpha,DELTA/2,G20),
      'Hoeffding-Bentkus bound (LTT default)':run(alpha,DELTA/2,G20,ucb=hb_ucb),
      'finer grid (100 steps)':run(alpha,DELTA/2,G100),
      'per-format delta 0.10 (weaker claim: each format separately)':run(alpha,DELTA,G20),
      'finer grid + per-format delta':run(alpha,DELTA,G100),
      'CRC plug-in (expected-risk claim only)':run(alpha,None,None,crc=True)}
    for k,v in R[str(alpha)].items(): print(alpha,k,{x:v[x] for x in ['kept','kept_err','sys_acc','viol','viol_mc','viol_nonmc','kept_mc','kept_nonmc','false_esc_share']},flush=True)
json.dump(R,open('r15_bounds.json','w'),indent=1); print('secs',time.time()-t)
