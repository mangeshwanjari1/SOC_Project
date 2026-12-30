"""Check aggregate invariants and consistency for the revised manuscript."""
from pathlib import Path
import numpy as np
import pandas as pd
R=Path(__file__).resolve().parent/"results"
d=pd.read_csv(R/"legacy/dataset_summary.csv")
assert d.raw_train.sum()+d.raw_test.sum()==49141
assert d.deduplicated.sum()==48057
assert d.test_rows.sum()==5008 and d.train_rows.sum()==43049
assert d.train_event_count.sum()==2225 and d.test_event_count.sum()==273
p=pd.read_csv(R/"permutation_4999.csv")
assert len(p)==20 and (p.reps==4999).all()
assert np.allclose(p.p,(p.exceed+1)/(p.reps+1))
ix=np.argsort(p.p.to_numpy()); corrected=np.empty(len(p))
corrected[ix]=np.minimum(1,np.maximum.accumulate((len(p)-np.arange(len(p)))*p.p.to_numpy()[ix]))
assert np.allclose(corrected,p.holm_20)
assert set(p.loc[(p.hop==1)&(p["null"]=="degree")&(p.holm_20<=.05),"dataset"])=={"Delhi","Club","Sports","Verdict"}
assert set(p.loc[(p.hop==2)&(p["null"]=="degree")&(p.holm_20<=.05),"dataset"])=={"Club","Sports"}
t=pd.read_csv(R/"topology.csv").set_index("dataset")
assert np.allclose(t.loc["Club"],t.loc["Sports"])
h=pd.read_csv(R/"hawkes_forecast.csv")
m=pd.read_csv(R/"heuristic_forecast.csv")
for n in d.dataset:
    e=d.loc[d.dataset==n,"test_event_count"].iloc[0]
    assert (h.loc[h.dataset==n,"test_events"]==e).all()
    assert (m.loc[m.dataset==n,"test_events"]==e).all()
f=pd.read_csv(R/"forecast_bootstrap_5000.csv"); assert (f.reps==5000).all()
s=pd.read_csv(R/"legacy/stance_forecast.csv")
e=d.set_index("dataset").test_rows-s.groupby("dataset").test_rows.first()
assert e.sum()==22 and e.to_dict()=={"Delhi":0,"Club":2,"Elections":0,"Sports":7,"Verdict":13}
assert d.test_rows.sum()-e.sum()==4986
print("All aggregate consistency checks passed.")
