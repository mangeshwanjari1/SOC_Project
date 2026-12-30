"""Additional diagnostics, run with empirical_analysis.py in the same directory."""
from empirical_analysis import *
def extra():
  rows=[]; tests=[]; dr=[]
  rng=np.random.default_rng(20261224)
  for name in NAMES:
    d,A,U,W2,fit,boundary,m=load(name)
    e=d[d.time<fit];theta=e.delta.abs().quantile(.95)
    w=np.median(np.diff(np.unique(e[e.delta.abs()>theta].time)))
    pre=d[(d.time<boundary)&(d.delta.abs()>theta)];test=d[(d.time>=boundary)&(d.delta.abs()>theta)]
    degree=U.sum(1); cut=np.unique(np.quantile(degree,[.25,.5,.75]));bins=np.digitize(degree,cut);u=pre.user.to_numpy(int);t=pre.time.to_numpy()
    for hop,adj in [(1,U),(2,U|W2)]:
      s,du,_,_=components(u,t,adj,w);ns=[]
      for _ in range(199):
        p=np.arange(len(U))
        for b in np.unique(bins):
          ids=np.flatnonzero(bins==b);p[ids]=rng.permutation(ids)
        ss,_,_,_=components(p[u],t,adj,w);ns.append(ss.mean())
      rows.append(dict(dataset=name,hop=hop,observed_mean=s.mean(),null_mean=np.mean(ns),null_low=np.quantile(ns,.025),null_high=np.quantile(ns,.975),p_high=(1+np.sum(np.array(ns)>=s.mean()))/200))
      ss,dd,_,ff=components(test.user.to_numpy(int),test.time.to_numpy(),adj,w)
      tests.append(dict(dataset=name,hop=hop,test_events=len(test),avalanches=len(ss),mean_size=ss.mean(),maximum=ss.max(),singleton_fraction=np.mean(ss==1),forward_links=ff))
    # orientation sensitivity: preserve both directions separately, because the CSV has source/destination
    for direct,adj in [('Incoming',A.T),('Outgoing',A)]:
      B=(sparse.csr_matrix(adj.astype(np.int32))@sparse.csr_matrix(adj.astype(np.int32))).toarray()>0
      B &= ~adj;np.fill_diagonal(B,False)
      dr.extend(dict(dataset=name,orientation=direct,**r) for r in stance_eval(d,adj,B,fit,boundary))
    print('Additional checks',name,flush=True)
  pd.DataFrame(rows).to_csv(O/'degree_stratified_null.csv',index=False)
  pd.DataFrame(tests).to_csv(O/'test_avalanches.csv',index=False)
  pd.DataFrame(dr).to_csv(O/'direction_sensitivity.csv',index=False)
if __name__=='__main__':extra()
