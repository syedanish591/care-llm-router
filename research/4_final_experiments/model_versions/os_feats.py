import pandas as pd, numpy as np, re
LET='ABCD'
PAT=re.compile(r"^(.*?)\nA\) (.*)\nB\) (.*)\nC\) (.*)\nD\) (.*)\n(Answer with only the letter.*)$", re.S)
OS1=['os0_top','os0_margin','os0_entropy','os0_mass','os0_orig_prob']
OS2=OS1+['os_top','os_margin','os_entropy','os_mass_mean','os_top_std','os_orig_prob','os_argmax_is_orig','os_argmax_agree']
def build(osdf,d):
    """osdf: care_optscore.csv; d: rows with query, small_answer_g, ground_truth. Returns per-query features + argmax answer correctness."""
    import sys; sys.path.insert(0,'/tmp/claude-0/-home-claude/87f16574-bdcb-5cae-a924-08d5a0b9f818/scratchpad/opt')
    m=osdf.merge(d[['query','small_answer_g','ground_truth']].drop_duplicates('query'),on='query',how='left')
    P=np.stack([m[[f's{s}_p{L}' for L in LET]].values for s in range(4)],1)   # n x 4 orders x 4 options
    mass=P.sum(2); Pn=P/np.clip(mass[:,:,None],1e-9,None)
    avg=Pn.mean(1); srt=np.sort(avg,1)[:,::-1]
    ent=lambda p:-(np.clip(p,1e-12,1)*np.log(np.clip(p,1e-12,1))).sum(1)
    def orig_idx(a):
        s=str(a).strip().upper()
        mm=re.search(r'\b([ABCD])\b',s) or re.match(r'([ABCD])',s)
        return LET.index(mm.group(1)) if mm else -1
    oi=np.array([orig_idx(a) for a in m.small_answer_g]); am=avg.argmax(1)
    p0=Pn[:,0,:]; s0=np.sort(p0,1)[:,::-1]
    f=pd.DataFrame({'query':m['query']})
    f['os0_top']=s0[:,0]; f['os0_margin']=s0[:,0]-s0[:,1]; f['os0_entropy']=ent(p0); f['os0_mass']=mass[:,0]
    f['os0_orig_prob']=np.where(oi>=0,p0[np.arange(len(m)),np.clip(oi,0,3)],0)
    f['os_top']=srt[:,0]; f['os_margin']=srt[:,0]-srt[:,1]; f['os_entropy']=ent(avg); f['os_mass_mean']=mass.mean(1)
    f['os_top_std']=Pn[np.arange(len(m))[:,None],np.arange(4)[None,:],am[:,None]].std(1)
    f['os_orig_prob']=np.where(oi>=0,avg[np.arange(len(m)),np.clip(oi,0,3)],0)
    f['os_argmax_is_orig']=(am==oi).astype(int)
    f['os_argmax_agree']=(Pn.argmax(2)==am[:,None]).mean(1)
    gt=m.ground_truth.astype(str).str.strip().str.upper().str[0].values
    f['os_answer_ok']=(np.array([LET[i] for i in am])==gt).astype(int)
    f['parse_orig_ok']=(oi>=0).astype(int)
    return f
