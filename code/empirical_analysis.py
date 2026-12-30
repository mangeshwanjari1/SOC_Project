"""Five-dataset reproducible analysis. Python 3, numpy, scipy, pandas, matplotlib.
Usage: python empirical_analysis.py /path/to/csv_final
Only aggregate outputs are written; no personal identifiers.
"""
import sys, math, itertools, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse, optimize, special, stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
warnings.filterwarnings('ignore',category=RuntimeWarning)
P=Path(sys.argv[1]); O=Path(__file__).resolve().parent
NAMES=['Delhi','Club','Elections','Sports','Verdict']
RNG=np.random.default_rng(20261223)
def load(name):
    tr=np.loadtxt(P/f'{name}_train.csv',delimiter=','); te=np.loadtxt(P/f'{name}_test.csv',delimiter=',')
    A=np.loadtxt(P/f'{name}_edges.csv',delimiter=',').astype(bool)
    d=pd.DataFrame(np.vstack([tr,te]),columns=['user','time','score']);d.user=d.user.astype(int)
    boundary=te[:,1].min()
    d=d.groupby(['user','time'],as_index=False).score.mean().sort_values(['time','user']).reset_index(drop=True)
    ts=np.unique(d.time[d.time<boundary]);fit_cut=ts[int(.8*len(ts))]
    d['prev']=d.groupby('user').score.shift(); d['delta']=d.score-d.prev
    U=A|A.T;np.fill_diagonal(U,False)
    W2=(sparse.csr_matrix(U.astype(np.int32))@sparse.csr_matrix(U.astype(np.int32))).toarray()>0
    W2 &= ~U;np.fill_diagonal(W2,False)
    meta={'dataset':name,'raw_train':len(tr),'raw_test':len(te),'nodes':len(A),'directed_edges':int(A.sum()),'undirected_edges':int(U.sum()//2),'deduplicated':len(d),'train_rows':int(sum(d.time<boundary)),'test_rows':int(sum(d.time>=boundary)),'test_start':boundary,'fit_cut':fit_cut,'unique_times':d.time.nunique(),'fit_changes':int(sum((d.time<fit_cut)&d.delta.notna()))}
    return d,A,U,W2,fit_cut,boundary,meta
def normmat(A):
    x=sparse.csr_matrix(A.astype(float));return sparse.diags(1/np.maximum(np.asarray(x.sum(axis=1)).ravel(),1))@x
def components(u,t,A,w):
    m=len(t);par=np.arange(m);size=np.ones(m,int)
    def find(x):
        while par[x]!=x:par[x]=par[par[x]];x=par[x]
        return x
    left=0;forward=0;den=0
    for j in range(m):
        while t[j]-t[left]>w+1e-10:left+=1
        if j>left:
            ix=np.arange(left,j);ok=(u[ix]==u[j])|A[u[ix],u[j]]
            for i in ix[ok]:
                a,b=find(i),find(j)
                if a!=b:
                    if size[a]<size[b]:a,b=b,a
                    par[b]=a;size[a]+=size[b]
                if t[j]>t[i]+1e-10 and t[i]+w<=t[-1]+1e-10:forward+=1
    den=np.sum(t+w<=t[-1]+1e-10)
    group={}
    for j in range(m):group.setdefault(find(j),[]).append(j)
    ss=np.array([len(v) for v in group.values()]); dur=np.array([t[v[-1]]-t[v[0]] for v in group.values()]); uu=np.array([len(set(u[v])) for v in group.values()])
    return ss,dur,uu,forward/den if den else np.nan
def fitpl(x):
    x=np.asarray(x,dtype=int);best=None
    for xm in np.unique(x):
        tail=x[x>=xm]
        if len(tail)<25 or len(np.unique(tail))<2:continue
        n=len(tail); sl=np.log(tail).sum()
        fun=lambda a:a*sl+n*np.log(special.zeta(a,xm))
        opt=optimize.minimize_scalar(fun,bounds=(1.001,12),method='bounded',options={'xatol':1e-5})
        a=opt.x;v,c=np.unique(tail,return_counts=True);emp=np.cumsum(c)/n
        mod=1-special.zeta(a,v+1)/special.zeta(a,xm); modprev=1-special.zeta(a,v)/special.zeta(a,xm)
        ks=max(np.max(abs(emp-mod)),np.max(abs(emp-c/n-modprev)))
        if best is None or ks<best[0]:best=(ks,xm,a,n,-opt.fun)
    return best
def samplepl(n,a,xm,rng):
    # exact inverse discrete conditional Zipf CDF by integer bisection
    u=rng.random(n); norm=special.zeta(a,xm);lo=np.full(n,xm-1,dtype=np.int64);hi=np.full(n,max(xm,2),dtype=np.int64)
    while True:
        mask=1-special.zeta(a,hi+1)/norm<u
        if not mask.any():break
        if np.max(hi[mask])>10**12:break
        hi[mask]*=2
    while np.any(hi-lo>1):
        mid=(lo+hi)//2;mask=(1-special.zeta(a,mid+1)/norm)<u
        lo=np.where(mask,mid,lo);hi=np.where(mask,hi,mid)
    return hi
def fitstats(x,rng,B=99):
    x=np.asarray(x,int);b=fitpl(x)
    if b is None:return dict(xmin=np.nan,alpha=np.nan,tail_n=0,ks=np.nan,gof_p=np.nan,ll_pl_minus_geom=np.nan,ll_pl_minus_logn=np.nan)
    ks,xm,a,n,ll=b;body=x[x<xm];tail=x[x>=xm]; nb=0;exceed=0
    for _ in range(B):
        k=rng.binomial(len(x),n/len(x))
        sim=np.r_[rng.choice(body,len(x)-k,replace=True) if len(x)>k and len(body) else np.array([],int),samplepl(k,a,xm,rng)]
        b2=fitpl(sim)
        if b2 is not None:nb+=1;exceed+=b2[0]>=ks
    z=tail-xm; prob=1/(1+z.mean());llgeom=np.sum(np.log(prob)+z*np.log1p(-prob)) if prob<1 else 0
    def lognorm_nll(par):
        mu,ls=par; sd=np.exp(ls)
        cdf_hi=special.ndtr((np.log(tail+.5)-mu)/sd);cdf_lo=special.ndtr((np.log(tail-.5)-mu)/sd)
        norm=special.ndtr(-(np.log(xm-.5)-mu)/sd)
        return -np.sum(np.log(np.maximum(cdf_hi-cdf_lo,1e-300)))+len(tail)*np.log(max(norm,1e-300))
    # stable conventional range; alternative descriptive loglikelihood only
    op=optimize.minimize(lognorm_nll,[np.log(tail).mean(),np.log(max(np.log(tail).std(),.2))],bounds=[(-8,15),(-4,3)],method='L-BFGS-B')
    return dict(xmin=xm,alpha=a,tail_n=n,ks=ks,gof_p=(1+exceed)/(1+nb),ll_pl_minus_geom=ll-llgeom,ll_pl_minus_logn=ll+op.fun)
def batch_events(ev):
    return [(float(t),g.user.to_numpy(int)) for t,g in ev.groupby('time',sort=True)]
def history_features(batches,N,W1,W2,beta):
    h=np.zeros(N);old=None;result=[];ts=[];gaps=[]; htot=[];actual=[]
    for t,users in batches:
        if old is not None:
            v1=W1@h;v2=W2@h
            arr=np.stack([h/max(h.sum(),1e-15),v1/max(v1.sum(),1e-15),v2/max(v2.sum(),1e-15)])
            result.append(arr);ts.append(t);gaps.append(t-old);htot.append(h.sum());actual.append(users)
            h*=np.exp(-beta*(t-old))
        h[users]+=1.;old=t
    return np.array(result,dtype=np.float32),np.array(ts),np.array(gaps),np.array(htot),actual
def mark_eval(d,U,W2,fit,boundary,theta,window):
    ev=d[d.delta.abs()>theta];b=batch_events(ev);N=len(U);W1=normmat(U);W2=normmat(W2)
    if len(b)<5:return [],[],None
    counts=np.bincount(ev.user[ev.time<fit],minlength=N);p0=(counts+.5)/(counts.sum()+.5*N)
    times=np.array([t for t,_ in b[1:]]); val=(times>=fit)&(times<boundary);test=times>=boundary
    if not val.any() or not test.any():return [],[],None
    # strictly earlier origin: all observations in origin batch, target batch unseen
    beta_vals=[0.25/max(window,1e-6),1/max(window,1e-6),4/max(window,1e-6)]
    grids={'Popularity':[(0,0,0)],'Self':[(s,0,0) for s in [0,.25,1,4]],'Self + direct':[(s,a,0) for s in [0,.25,1,4] for a in [0,.25,1,4]],'Self + direct + two-hop':list(itertools.product([0,.25,1,4],repeat=3))}
    best={m:(float('inf'),None,None) for m in grids}
    time_best=(float('inf'),None,None,None)
    for beta in beta_vals:
        h,t,gaps,H,actual=history_features(b,N,W1,W2,beta)
        idx=np.repeat(np.arange(len(actual)),[len(u) for u in actual]); obs=np.concatenate(actual);v=val[idx]
        selected=h[idx, :, obs]
        for name,grid in grids.items():
            for w in grid:
                prob=(p0[obs[v]]+selected[v]@np.asarray(w))/(1+np.sum(w))
                # if history is zero, normalization components fail; in this process prior batch is nonempty, w1/w2 contain neighbors except isolated
                # use exact total mass for each feature (usually 1)
                den=1+h[idx[v]].sum(axis=2)@np.asarray(w)
                prob=(p0[obs[v]]+selected[v]@np.asarray(w))/den
                loss=-np.log(np.maximum(prob,1e-15)).mean()
                if loss<best[name][0]-1e-12:best[name]=(loss,beta,w)
        # aggregate hazard median forecast, based only on origin history.
        train=(t<fit); lam0=(train.sum()+.5)/max(t[train].max()-b[0][0],1e-6)
        for scale,amp in itertools.product([.25,.5,1,2],[0,.05,.25,1]):
            lam=lam0*scale; C=lam0*amp*H
            lo=np.zeros(len(H));hi=np.full(len(H),math.log(2)/lam)
            for _ in range(32):
                m=(lo+hi)/2; I=lam*m+C/beta*(-np.expm1(-beta*m));mask=I<math.log(2);lo=np.where(mask,m,lo);hi=np.where(mask,hi,m)
            pred=(lo+hi)/2;loss=np.mean(abs(pred[val]-gaps[val]))
            if loss<time_best[0]-1e-12:time_best=(loss,beta,scale,amp)
    # refit baseline on all pre-test events, keep hyperparameters selected on earlier period.
    cnt=np.bincount(ev.user[ev.time<boundary],minlength=N);p=(cnt+.5)/(cnt.sum()+.5*N)
    results=[];losses={}
    cache={}
    def get(beta):
        if beta not in cache:cache[beta]=history_features(b,N,W1,W2,beta)
        return cache[beta]
    for name,(vl,beta,w) in best.items():
        h,t,gaps,H,actual=get(beta);is_test=t>=boundary;rank=[];ll=[];batchloss=[]
        for k in np.flatnonzero(is_test):
            score=p+np.asarray(w)@h[k]; prob=score/score.sum(); order=np.argsort(-prob,kind='stable');ranks=np.empty(N,int);ranks[order]=np.arange(1,N+1)
            rr=ranks[actual[k]];loss=-np.log(np.maximum(prob[actual[k]],1e-15))
            rank.extend(rr);ll.extend(loss);batchloss.append(loss.mean())
        rank=np.asarray(rank);losses[name]=np.array(batchloss)
        results.append(dict(model=name,beta=beta,self_weight=w[0],direct_weight=w[1],twohop_weight=w[2],validation_logloss=vl,test_events=len(rank),test_batches=is_test.sum(),logloss=np.mean(ll),top1=np.mean(rank<=1),top5=np.mean(rank<=5),top10=np.mean(rank<=10),MRR=np.mean(1/rank)))
    vl,beta,scale,amp=time_best
    h,t,gaps,H,actual=get(beta);pre=t<boundary;test=t>=boundary
    lam0=(pre.sum()+.5)/max(t[pre].max()-b[0][0],1e-6);lam=lam0*scale;C=lam0*amp*H
    lo=np.zeros(len(H));hi=np.full(len(H),math.log(2)/lam)
    for _ in range(32):
        m=(lo+hi)/2;mask=lam*m+C/beta*(-np.expm1(-beta*m))<math.log(2);lo=np.where(mask,m,lo);hi=np.where(mask,hi,m)
    pred=(lo+hi)/2;median=np.median(gaps[pre])
    timing=[dict(model='Historical median',test_batches=test.sum(),MAE=np.mean(abs(gaps[test]-median)),RMSE=np.sqrt(np.mean((gaps[test]-median)**2)),beta=np.nan,scale=np.nan,amp=np.nan),dict(model='Adaptive hazard',test_batches=test.sum(),MAE=np.mean(abs(gaps[test]-pred[test])),RMSE=np.sqrt(np.mean((gaps[test]-pred[test])**2)),beta=beta,scale=scale,amp=amp)]
    # paired moving-block bootstrap for batch-mean log loss differences, no event reordering
    diff=losses['Self + direct + two-hop']-losses['Self + direct'];n=len(diff);L=min(10,max(1,n//4));rng=np.random.default_rng(123);vals=[]
    for _ in range(1000):
        ix=np.concatenate([(j+np.arange(L))%n for j in rng.integers(n,size=math.ceil(n/L))])[:n];vals.append(diff[ix].mean())
    return results,timing,dict(batch_mean_delta=diff.mean(),low=np.quantile(vals,.025),high=np.quantile(vals,.975),block_length=L)
def stance_eval(d,U,W2,fit,boundary):
    N=len(U);W1=normmat(U);W2=normmat(W2);last=np.zeros(N);seen=np.zeros(N);ls=[];yy=[];tt=[]
    for t,g in d.groupby('time',sort=True):
        u=g.user.to_numpy(int); y=g.score.to_numpy();globalmean=last.sum()/max(seen.sum(),1)
        s1=W1@last; c1=W1@seen;s2=W2@last;c2=W2@seen
        x=np.column_stack([last[u],seen[u],np.full(len(u),globalmean),s1[u]/np.maximum(c1[u],1e-12),c1[u],s2[u]/np.maximum(c2[u],1e-12),c2[u]])
        ls.append(x);yy.append(y);tt.append(np.full(len(u),t));last[u]=y;seen[u]=1
    X=np.vstack(ls);y=np.concatenate(yy);t=np.concatenate(tt);known=X[:,1]>0
    train=(t<fit)&known;val=(t>=fit)&(t<boundary)&known;test=(t>=boundary)&known;pre=(t<boundary)&known
    rows=[]
    def metrics(name,pred,penalty):
        err=y[test]-pred;dtrue=y[test]-X[test,0];dpred=pred-X[test,0];nonzero=dtrue!=0
        rows.append(dict(model=name,penalty=penalty,test_rows=test.sum(),RMSE=np.sqrt(np.mean(err**2)),MAE=np.mean(abs(err)),direction_accuracy=np.mean(np.sign(dpred[nonzero])==np.sign(dtrue[nonzero]))))
    metrics('Persistence',X[test,0],np.nan)
    for name,k in [('Own + global',3),('Own + direct',5),('Own + direct + two-hop',7)]:
        Z=X[:,:k]
        def solve(mask,lam):
            m=Z[mask].mean(0);s=Z[mask].std(0);s[s<1e-9]=1;b=np.column_stack([np.ones(len(Z)),(Z-m)/s]);diag=np.eye(b.shape[1]);diag[0,0]=0
            w=np.linalg.solve(b[mask].T@b[mask]+lam*diag,b[mask].T@y[mask]);return b@w
        vl=[]
        for lam in [.1,1,10,100]:
            pr=solve(train,lam);vl.append(np.mean((pr[val]-y[val])**2))
        lam=[.1,1,10,100][int(np.argmin(vl))];pred=np.clip(solve(pre,lam)[test],-1,1);metrics(name,pred,lam)
    return rows
def main():
    meta=[];sens=[];fits=[];nulls=[];marks=[];timings=[];cis=[];stances=[];curves={}
    for name in NAMES:
        d,A,U,W2,fit,boundary,m=load(name);meta.append(m);pre=d[d.time<boundary]; train=d[d.time<fit]; qvals=train.delta.abs().dropna()
        theta=float(qvals.quantile(.95));e=train[train.delta.abs()>theta];gaps=np.diff(np.unique(e.time));window=float(np.median(gaps[gaps>0]))
        m.update(theta=theta,window=window,train_event_count=int(sum(pre.delta.abs()>theta)),test_event_count=int(sum((d.time>=boundary)&(d.delta.abs()>theta))))
        for q in [.90,.95,.975]:
            th=float(qvals.quantile(q))
            for fac in [.5,1,2]:
                ev=pre[pre.delta.abs()>th];u=ev.user.to_numpy(int);t=ev.time.to_numpy(float)
                for hop,adj in [(1,U),(2,U|W2)]:
                    s,du,uu,forward=components(u,t,adj,fac*window)
                    sens.append(dict(dataset=name,q=q,window_factor=fac,hop=hop,theta=th,events=len(ev),avalanches=len(s),mean_size=s.mean(),maximum=s.max(),median_size=np.median(s),singleton_fraction=np.mean(s==1),mean_duration=du.mean(),positive_duration_fraction=np.mean(du>0),forward_links=forward))
                    if q==.95 and fac==1:
                        if hop==1:fits.append(dict(dataset=name,**fitstats(s,RNG)))
                        curves[(name,hop)]=s
                        if hop==1:
                            vals=[];mx=[]
                            for rep in range(199):
                                perm=RNG.permutation(len(U));z,_,_,_=components(perm[u],t,adj,window);vals.append(z.mean());mx.append(z.max())
                            nulls.append(dict(dataset=name,observed_mean=s.mean(),null_mean=np.mean(vals),null_low=np.quantile(vals,.025),null_high=np.quantile(vals,.975),p_high_mean=(1+sum(np.array(vals)>=s.mean()))/200,observed_max=s.max(),null_max_median=np.median(mx),p_high_max=(1+sum(np.array(mx)>=s.max()))/200))
        mr,ti,ci=mark_eval(d,U,W2,fit,boundary,theta,window)
        marks.extend(dict(dataset=name,**v) for v in mr);timings.extend(dict(dataset=name,**v) for v in ti)
        if ci:cis.append(dict(dataset=name,**ci))
        stances.extend(dict(dataset=name,**v) for v in stance_eval(d,U,W2,fit,boundary))
        print('Completed',name,flush=True)
        for fname,rows in [('dataset_summary',meta),('avalanche_sensitivity',sens),('powerlaw_diagnostics',fits),('graph_permutation_null',nulls),('mark_forecast',marks),('time_forecast',timings),('mark_block_bootstrap',cis),('stance_forecast',stances)]:
            pd.DataFrame(rows).to_csv(O/(fname+'.csv'),index=False)
    fig,ax=plt.subplots(2,3,figsize=(10,6),layout='constrained')
    for a,name in zip(ax.ravel(),NAMES):
        for hop,c,label in [(1,'#1f77b4','Direct'),(2,'#d95f02','Direct + exact two-hop')]:
            s=curves[(name,hop)];v,cnt=np.unique(s,return_counts=True);a.step(v,np.cumsum(cnt[::-1])[::-1]/len(s),where='post',label=label,c=c)
        a.set(xscale='log',yscale='log',title=name,xlabel='Size (events)',ylabel='Pr(S ≥ s)');a.grid(alpha=.2);a.legend(fontsize=7)
    ax.ravel()[-1].axis('off');fig.savefig(O/'empirical_avalanche_ccdf.png',dpi=220)
if __name__=='__main__': main()
