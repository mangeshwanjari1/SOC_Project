"""Fit graph-constrained exponential Hawkes baselines with grouped tied timestamps.
Usage: python revision_forecasts.py DATA_DIR
All output is aggregate, no user IDs. Standard Hawkes likelihood with tied
timestamps evaluated just before each batch; approximates coarsened event times.
"""
from pathlib import Path
import sys
import numpy as np,pandas as pd
from scipy import sparse,optimize,special,stats
from empirical_analysis import load, normmat, history_features, batch_events, mark_eval, stance_eval,NAMES
from concurrent.futures import ProcessPoolExecutor
O=Path(__file__).resolve().parent.parent/'results';O.mkdir(exist_ok=True)
SEED=20261231
def colnorm(A):
    A=sparse.csr_matrix(A.astype(float));return A@sparse.diags(1/np.maximum(np.asarray(A.sum(0)).ravel(),1))
def prepare(d,U,B,fit,boundary,theta,beta):
    ev=d[d.delta.abs()>theta]; batches=batch_events(ev)
    N=len(U);W1=colnorm(U);W2=colnorm(B)
    H=np.zeros(N); pre=[]; post=[];old=None
    for t,users in batches:
        if old is not None:H*=np.exp(-beta*(t-old))
        pre.append(np.stack([H.copy(),W1@H,W2@H]))
        H[users]+=1
        post.append(np.stack([H.copy(),W1@H,W2@H]));old=t
    times=np.array([t for t,_ in batches])
    obs=[u for _,u in batches]
    ix=np.repeat(np.arange(len(obs)),[len(u) for u in obs]); users=np.concatenate(obs)
    # features at events (strictly before entire batch), then origin features after batch
    pre=np.array(pre)
    return dict(ev=ev,batches=batches,times=times,obs=obs,ix=ix,users=users,at=pre[ix,:,users],post=np.array(post),degree=np.stack([np.ones(N),(U.sum(0)>0).astype(float),(B.sum(0)>0).astype(float)]),beta=beta,N=N,start=float(d.time.min()))
def estimate(F,end,k,ridge):
    t=F['times'];u=F['users'];ix=F['ix'];beta=F['beta'];N=F['N']; mask=t[ix]<end
    n=int(mask.sum());T=end-F['start'];assert T>0 and n>0
    p=(np.bincount(u[mask],minlength=N)+.5)/(n+.5*N);rate=n/T
    X=np.column_stack([rate*p[u[mask]],beta*F['at'][mask,:k]])
    gap=end-t[ix[mask]];integ=np.r_[rate*T, (F['degree'][:k,u[mask]]*(-np.expm1(-beta*gap))).sum(1)]
    def f(z):
        lam=X@z
        loss=(integ@z-np.log(lam).sum())/n + ridge*np.dot(z[1:],z[1:])
        grad=(integ-(X/lam[:,None]).sum(0))/n;grad[1:]+=2*ridge*z[1:]
        return loss,grad
    res=optimize.minimize(f,np.r_[.8,np.full(k,.15/k)],jac=True,method='SLSQP',bounds=[(1e-5,5)]+[(0,.98)]*k,constraints=[{'type':'ineq','fun':lambda z:.98-z[1:].sum(),'jac':lambda z:np.r_[0.,-np.ones(k)]}],options={'maxiter':150,'ftol':1e-10})
    if not res.success:raise RuntimeError(res.message)
    return dict(mu=res.x[0]*rate,p=p,eta=res.x[1:],objective=res.fun,success=res.success)
def predict(F,M,k):
    # Post-origin feature array excludes target time and target users.
    C=F['beta']*np.einsum('k,ikn->in',M['eta'],F['post'][:-1,:k,:]);ct=C.sum(1);mu=M['mu'];beta=F['beta']
    # exact next-event mark mixture, integrated over as-yet-unobserved waiting time
    bg=np.clip(special.hyp1f1(1.,1.+mu/beta,-ct/beta),0.,1.)
    mix=np.divide(C,ct[:,None],out=np.broadcast_to(M['p'],C.shape).copy(),where=ct[:,None]>0)
    p=bg[:,None]*M['p']+(1-bg[:,None])*mix
    assert np.allclose(p.sum(1),1.,atol=1e-7)
    lo=np.zeros(len(ct));hi=np.full(len(ct),np.log(2)/mu)
    for _ in range(40):
        mid=(lo+hi)/2;v=mu*mid+ct/beta*(-np.expm1(-beta*mid));b=v<np.log(2);lo=np.where(b,mid,lo);hi=np.where(b,hi,mid)
    return p,(lo+hi)/2
def metrics(F,p,timing,mask):
    t=F['times'][1:]; obs=F['obs'][1:]
    ll=[];batch=[];rr=[]
    for i in np.flatnonzero(mask):
        y=obs[i]; losses=-np.log(np.maximum(p[i,y],1e-15));ll.extend(losses);batch.append(losses.mean())
        order=np.argsort(-p[i],kind='stable');rank=np.empty(len(order),int);rank[order]=np.arange(1,len(order)+1);rr.extend(rank[y])
    rr=np.array(rr); gaps=np.diff(F['times'])[mask];delta=timing[mask]-gaps
    return dict(logloss=np.mean(ll),test_events=len(ll),test_batches=len(batch),top1=np.mean(rr<=1),top5=np.mean(rr<=5),top10=np.mean(rr<=10),MRR=np.mean(1/rr),time_mae=np.mean(abs(delta)),time_rmse=np.sqrt(np.mean(delta**2))),np.array(batch)
def compare(d,U,B,fit,boundary,theta,w):
    selections={}
    Fs={}
    for beta in [.25/w,1/w,4/w]:
        F=prepare(d,U,B,fit,boundary,theta,beta);Fs[beta]=F
        mask=(F['times'][1:]>=fit)&(F['times'][1:]<boundary)
        if not mask.any():raise ValueError('empty validation')
        for k in [2,3]:
            for ridge in [0.,.01,.1]:
                M=estimate(F,fit,k,ridge);p,ti=predict(F,M,k);v,_=metrics(F,p,ti,mask)
                if k not in selections or v['logloss']<selections[k][0]-1e-10:selections[k]=(v['logloss'],beta,ridge)
    rows=[];batchloss={}
    for k,(vl,beta,ridge) in selections.items():
        F=Fs[beta];M=estimate(F,boundary,k,ridge);p,ti=predict(F,M,k);v,b=metrics(F,p,ti,F['times'][1:]>=boundary)
        batchloss[k]=b;rows.append(dict(model=['','Self','Hawkes S+1','Hawkes S+1+2'][k],validation_logloss=vl,beta=beta,ridge=ridge,mu=M['mu'],eta_self=M['eta'][0],eta_direct=M['eta'][1],eta_twohop=M['eta'][2] if k==3 else 0.,fit_objective=M['objective'],**v))
    return rows,batchloss
def boot(diff, seed):
    n=len(diff);L=min(10,max(1,n//4)); rng=np.random.default_rng(seed)
    start=rng.integers(n,size=(5000,int(np.ceil(n/L)))); ix=((start[:,:,None]+np.arange(L))%n).reshape(5000,-1)[:,:n];vals=diff[ix].mean(1)
    return dict(mean_delta=diff.mean(),low=np.quantile(vals,.025),high=np.quantile(vals,.975),reps=5000,block_length=L)
def heuristic(d,U,B,fit,boundary,theta,w):
    marks, timing, oldci=mark_eval(d,U,B,fit,boundary,theta,w)
    ev=d[d.delta.abs()>theta];b=batch_events(ev);n=len(U);W1=normmat(U);W2=normmat(B)
    count=np.bincount(ev.user[ev.time<boundary],minlength=n);p=(count+.5)/(count.sum()+.5*n)
    losses={}; diag={}
    for m in marks[-2:]:
        h,t,gaps,H,actual=history_features(b,n,W1,W2,m['beta']);wgt=np.array([m['self_weight'],m['direct_weight'],m['twohop_weight']]);score=p+(h*wgt[None,:,None]).sum(1);pr=score/score.sum(1)[:,None]
        mask=t>=boundary
        losses[m['model']]=np.array([-np.log(pr[j,actual[j]]).mean() for j in np.flatnonzero(mask)])
        if m['model'].endswith('two-hop'):
            for label,mm in [('validation',(t>=fit)&(t<boundary)),('test',mask)]:
                targets=np.concatenate([h[j,2,actual[j]] for j in np.flatnonzero(mm)])
                diag[label+'_twohop_nonzero']=dict(n=len(targets),share=(targets>0).mean(),mean_mass=targets.mean())
    return marks,timing,losses,diag
def diagnostics(d,fit,boundary):
    # smoothed activity histogram for high-change events in validation vs test
    return
def one(name):
    d,A,U,B,fit,boundary,m=load(name);theta=d.loc[d.time<fit,'delta'].abs().quantile(.95);w=np.median(np.diff(d[(d.time<fit)&(d.delta.abs()>theta)].time.unique()))
    hawk,hb=compare(d,U,B,fit,boundary,theta,w)
    marks,tim,losses,diag=heuristic(d,U,B,fit,boundary,theta,w)
    ix=NAMES.index(name)
    ci=[dict(dataset=name,contrast='heuristic two-hop minus direct',**boot(losses['Self + direct + two-hop']-losses['Self + direct'],SEED+ix)),dict(dataset=name,contrast='Hawkes two-hop minus direct',**boot(hb[3]-hb[2],SEED+ix+10)),dict(dataset=name,contrast='Hawkes full minus heuristic full',**boot(hb[3]-losses['Self + direct + two-hop'],SEED+ix+20))]
    ev=d[d.delta.abs()>theta];vv=ev[(ev.time>=fit)&(ev.time<boundary)];tt=ev[ev.time>=boundary];v=np.bincount(vv.user,minlength=len(U));t=np.bincount(tt.user,minlength=len(U));v=v/v.sum();t=t/t.sum();mid=(v+t)/2
    js=(special.rel_entr(v,mid).sum()+special.rel_entr(t,mid).sum())/2
    dr=dict(dataset=name,validation_events=len(vv),test_events=len(tt),validation_active=int((v>0).sum()),test_active=int((t>0).sum()),test_events_unseen_validation=float((v[tt.user.to_numpy(int)]==0).mean()),js_divergence_nats=js)
    for key,a in diag.items():
        for variable,value in a.items():dr[key+'_'+variable]=value
    print('Completed fitted Hawkes',name,flush=True)
    return [dict(dataset=name,**r) for r in hawk],[dict(dataset=name,**r) for r in marks],[dict(dataset=name,**r) for r in tim],ci,dr
def roll_elections():
    d,A,U,B,fit,boundary,m=load('Elections');d=d[d.time<boundary];times=d.time.unique();n=len(times);rows=[]
    # pre-test only, disjoint evaluation windows, first 60% minimum history.
    for start,end in [(0.6,.7),(.7,.8),(.8,.9),(.9,1.)]:
        k=int(n*start);b=times[k];f=times[int(k*.8)]
        sub=d[d.time<times[int(n*end)]] if end<1 else d.copy()
        theta=sub.loc[sub.time<f,'delta'].abs().quantile(.95);w=np.median(np.diff(sub[(sub.time<f)&(sub.delta.abs()>theta)].time.unique()))
        if not np.isfinite(w) or not ((sub.time>=b)&(sub.delta.abs()>theta)).any():continue
        try:
            h,_=compare(sub,U,B,f,b,theta,w);mk,tm,ci=mark_eval(sub,U,B,f,b,theta,w)
        except (ValueError,RuntimeError) as err:
            print('Rolling fold skipped',start,repr(err),flush=True);continue
        for rr in h+mk:rows.append(dict(fold=f'{int(start*100)}-{int(end*100)}%',fit_cut=f,test_start=b,model=rr['model'],test_events=rr['test_events'],test_batches=rr['test_batches'],logloss=rr['logloss']))
    return rows
def main():
    with ProcessPoolExecutor(max_workers=5) as ex: results=list(ex.map(one,NAMES))
    for idx,file in enumerate(['hawkes_forecast.csv','heuristic_forecast.csv','timing_forecast.csv','forecast_bootstrap_5000.csv','activity_shift.csv']):
        rr=[r for v in results for r in (v[idx] if idx<4 else [v[idx]])]
        pd.DataFrame(rr).to_csv(O/file,index=False)
    print('Starting Elections rolling-origin sensitivity',flush=True)
    pd.DataFrame(roll_elections()).to_csv(O/'elections_rolling_origin.csv',index=False)
    print('Forecast revision completed',flush=True)
if __name__=='__main__':main()
