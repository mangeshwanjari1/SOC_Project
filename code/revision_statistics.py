"""Expanded reviewer-requested statistics. Run: python revision_statistics.py DATA_DIR"""
import os, sys, json, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from scipy import sparse, optimize, special, stats
from scipy.sparse.csgraph import connected_components
from empirical_analysis import load, fitpl, samplepl, components, NAMES
OUT=Path(__file__).resolve().parent.parent/'results'
OUT.mkdir(exist_ok=True)
NPERM=4999; NBOOT=1999; NREWIRE=199
SEED=20261230
def two(A):
    a=sparse.csr_matrix(A.astype(np.int32)); b=(a@a).toarray()>0
    b &= ~A; np.fill_diagonal(b,False)
    return b
def event_pairs(u,t,w):
    r=[];c=[]
    for j in range(len(t)):
        l=np.searchsorted(t,t[j]-w-1e-10,'left')
        if l<j:r.extend(range(l,j));c.extend([j]*(j-l))
    r=np.array(r,dtype=np.int32);c=np.array(c,dtype=np.int32)
    return r,c,u[r],u[c],u[r]==u[c],len(u)
def component_sizes(A,p,pairs):
    r,c,ur,uc,same,n=pairs
    if p is not None: ur,uc=p[ur],p[uc]
    ok=same|A[ur,uc]
    g=sparse.csr_matrix((np.ones(ok.sum(),np.int8),(r[ok],c[ok])),shape=(n,n))
    _,labels=connected_components(g,directed=False)
    return np.bincount(labels)
def summ(obs,v):
    v=np.asarray(v); b=int(np.count_nonzero(v>=obs-1e-12)); p=(b+1)/(len(v)+1)
    # exact binomial interval for Monte Carlo exceedance probability, conditional on observed event history
    lo=stats.beta.ppf(.025,b,len(v)-b+1) if b else 0.
    hi=stats.beta.ppf(.975,b+1,len(v)-b) if b<len(v) else 1.
    return dict(observed=obs,null_mean=v.mean(),null_sd=v.std(ddof=1),null_q025=np.quantile(v,.025),null_q975=np.quantile(v,.975),excess=obs-v.mean(),ratio=obs/v.mean(),p=p,exceed=b,reps=len(v),mc_low=lo,mc_high=hi)
def compare_distributions(x,rng):
    b=fitpl(x); ks,xm,a,n,ll=b; body=x[x<xm]; tail=x[x>=xm]
    exceed=0; valid=0; alphas=[]
    for i in range(NBOOT):
        k=rng.binomial(len(x),n/len(x))
        sim=np.r_[rng.choice(body,len(x)-k,replace=True) if len(x)>k and len(body) else np.array([],int),samplepl(k,a,xm,rng)]
        fit=fitpl(sim)
        if fit is not None:valid+=1;exceed+=fit[0]>=ks;alphas.append(fit[2])
    z=tail-xm; prob=1/(1+z.mean()); llg=np.sum(np.log(prob)+z*np.log1p(-prob)) if prob<1 else 0.
    # Conditional rounded lognormal; stable difference of survival probabilities
    vals,counts=np.unique(tail,return_counts=True)
    def nll(par):
        mu,ls=par; sd=np.exp(ls)
        left=special.log_ndtr(-(np.log(vals-.5)-mu)/sd)
        right=special.log_ndtr(-(np.log(vals+.5)-mu)/sd)
        xx=np.minimum(right-left,-1e-15)
        logmass=left+np.log(-np.expm1(xx))
        lnorm=special.log_ndtr(-(np.log(xm-.5)-mu)/sd)
        return -np.dot(counts,logmass-lnorm)
    fits=[optimize.minimize(nll,guess,bounds=[(-8,15),(-4,3)],method='L-BFGS-B') for guess in [(0.,0.),(-1.,1.),(np.log(tail).mean(),np.log(max(np.log(tail).std(),.2)))]]
    op=min(fits,key=lambda r:r.fun)
    lln=-op.fun
    lls=np.array([ll,llg,lln]); k=np.array([1,1,2]); aic=2*k-2*lls;bic=np.log(n)*k-2*lls
    names=['PL','G','LN']
    return dict(xmin=xm,alpha=a,tail_n=n,ks=ks,gof_p=(1+exceed)/(1+valid),valid_boot=valid,requested_boot=NBOOT,pl_ll=ll,g_ll=llg,ln_ll=lln,ln_mu=op.x[0],ln_sigma=np.exp(op.x[1]),ln_converged=op.success,pl_aic=aic[0],g_aic=aic[1],ln_aic=aic[2],pl_bic=bic[0],g_bic=bic[1],ln_bic=bic[2],aic_best=names[np.argmin(aic)],bic_best=names[np.argmin(bic)],aic_pl_minus_g=aic[0]-aic[1],aic_pl_minus_ln=aic[0]-aic[2],bic_pl_minus_g=bic[0]-bic[1],bic_pl_minus_ln=bic[0]-bic[2])
def topology(A,B):
    deg=A.sum(1); d2=B.sum(1); i,j=np.where(np.triu(A,1)); mat=sparse.csr_matrix(A.astype(np.int32));tri=np.asarray(mat.multiply(mat@mat).sum(1)).ravel()
    cl=np.divide(tri,deg*(deg-1),out=np.zeros(len(A)),where=deg>1)
    assort=np.corrcoef(np.r_[deg[i],deg[j]],np.r_[deg[j],deg[i]])[0,1]
    return dict(nodes=len(A),edges=int(deg.sum()/2),density=deg.mean()/(len(A)-1),mean_degree=deg.mean(),degree_sd=deg.std(),mean_twohop=d2.mean(),twohop_expansion=d2.sum()/deg.sum(),clustering=cl.mean(),assortativity=assort)
def one(name):
    idx=NAMES.index(name);rng=np.random.default_rng(SEED+idx)
    d,A,U,W2,fit,boundary,m=load(name); q=d.loc[d.time<fit,'delta'].abs().quantile(.95)
    et=d[(d.time<fit)&(d.delta.abs()>q)].time.unique();w=float(np.median(np.diff(et)))
    pre=d[(d.time<boundary)&(d.delta.abs()>q)];u=pre.user.to_numpy(int);t=pre.time.to_numpy()
    pairs=event_pairs(u,t,w);obs=[component_sizes(a,None,pairs) for a in [U,U|W2]]
    for a,s in zip([U,U|W2],obs):
        assert np.array_equal(np.sort(s),np.sort(components(u,t,a,w)[0]))
    degree=U.sum(1);bins=np.digitize(degree,np.unique(np.quantile(degree,[.25,.5,.75])));groups=[np.flatnonzero(bins==b) for b in np.unique(bins)]
    nulls=[]
    for kind in ['unconstrained','degree']:
        samples=np.zeros((NPERM,2))
        for k in range(NPERM):
            if kind=='unconstrained':p=rng.permutation(len(U))
            else:
                p=np.arange(len(U))
                for g in groups:p[g]=rng.permutation(g)
            for j,a in enumerate([U,U|W2]):
                samples[k,j]=len(u)/len(component_sizes(a,p,pairs))
        for j in range(2):nulls.append(dict(dataset=name,hop=j+1,null=kind,**summ(obs[j].mean(),samples[:,j])))
    dist=dict(dataset=name,**compare_distributions(obs[0],rng))
    top=dict(dataset=name,**topology(U,W2))
    obsrow=dict(dataset=name,events=len(u),components=len(obs[0]),mean=obs[0].mean(),maximum=obs[0].max(),singletons=(obs[0]==1).mean(),twohop_mean=obs[1].mean())
    print('Completed refined tests',name,flush=True)
    return nulls,dist,top,obsrow
def holm(p):
    p=np.asarray(p);order=np.argsort(p);out=np.empty(len(p));out[order]=np.minimum(1,np.maximum.accumulate((len(p)-np.arange(len(p)))*p[order]));return out
def rewire_shared():
    rng=np.random.default_rng(SEED+55)
    dc,Ac,U,B,fc,bc,_=load('Club');ds,As,Us,Bs,fs,bs,_=load('Sports')
    assert np.array_equal(Ac,As)
    items=[]
    for name,d,f,b in [('Club',dc,fc,bc),('Sports',ds,fs,bs)]:
        q=d.loc[d.time<f,'delta'].abs().quantile(.95);w=np.median(np.diff(d[(d.time<f)&(d.delta.abs()>q)].time.unique()))
        ev=d[(d.time<b)&(d.delta.abs()>q)]; pairs=event_pairs(ev.user.to_numpy(int),ev.time.to_numpy(),w)
        items.append((name,pairs,component_sizes(U|B,None,pairs).mean()))
    A=U.copy(); edges=np.column_stack(np.where(np.triu(A,1)));E=len(edges);base_degree=A.sum(1); vals={name:[] for name,_,_ in items};tops=[]
    # Markov degree-preserving double-edge swaps; burn in and thin 5E successful swaps.
    for rep in range(NREWIRE):
        done=0
        while done<5*E:
            num=max(1000,(5*E-done)*2)
            ix=rng.integers(0,E,size=(num,2));flips=rng.integers(0,2,size=(num,2))
            for (a,b),(fa,fb) in zip(ix,flips):
                if a==b:continue
                x,y=edges[a];z,w=edges[b]
                if fa:x,y=y,x
                if fb:z,w=w,z
                if len({int(x),int(y),int(z),int(w)})!=4 or A[x,w] or A[z,y]:continue
                A[x,y]=A[y,x]=False;A[z,w]=A[w,z]=False
                A[x,w]=A[w,x]=True;A[z,y]=A[y,z]=True
                edges[a]=[x,w];edges[b]=[z,y]
                done+=1
                if done>=5*E:break
        assert np.array_equal(A.sum(1),base_degree) and np.array_equal(A,A.T) and not np.any(np.diag(A))
        B2=two(A)
        tops.append([B2.sum(1).mean(),B2.sum()/A.sum()])
        for name,pairs,obs in items:vals[name].append(component_sizes(A|B2,None,pairs).mean())
    rows=[]
    for name,pairs,obs in items:
        summary=summ(obs,vals[name]);summary.pop('mc_low');summary.pop('mc_high');summary['empirical_exceedance_plus1']=summary.pop('p')
        rows.append(dict(dataset=name,**summary,rewire_mean_twohop=np.mean(np.asarray(tops)[:,0]),rewire_expansion=np.mean(np.asarray(tops)[:,1]),swaps_per_sample=5*E))
    return rows
def main():
    with ProcessPoolExecutor(max_workers=5) as ex:results=list(ex.map(one,NAMES))
    df=pd.DataFrame([r for rr,_,_,_ in results for r in rr])
    # all 20 primary comparisons, both nulls and both connectivity definitions
    df['holm_20']=holm(df.p)
    df.to_csv(OUT/'permutation_4999.csv',index=False)
    pd.DataFrame([r[1] for r in results]).to_csv(OUT/'powerlaw_1999_ic.csv',index=False)
    pd.DataFrame([r[2] for r in results]).to_csv(OUT/'topology.csv',index=False)
    pd.DataFrame([r[3] for r in results]).to_csv(OUT/'component_summary.csv',index=False)
    print('Starting degree-preserving shared-network sensitivity',flush=True)
    pd.DataFrame(rewire_shared()).to_csv(OUT/'shared_graph_rewiring.csv',index=False)
    print('Finished statistical revision',flush=True)
if __name__=='__main__':main()
