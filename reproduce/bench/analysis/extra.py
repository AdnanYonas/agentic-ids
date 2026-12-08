import pandas as pd, numpy as np, json
from pathlib import Path as _P; import os as _os
_ROOT=_P(__file__).resolve().parents[3]; R=str(_ROOT/"results_bench")+_os.sep
_OUT=_ROOT/"results_bench"/"analysis"; (_OUT/"figs").mkdir(parents=True,exist_ok=True); _os.chdir(_OUT)
ORDER=["escalate_all","alert_count","score_rank","iforest","lr3","lr10","rf","lgbm","lr10_aug","lgbm_aug"]
x=pd.read_csv(R+"incidents_cross.csv"); cov=pd.read_csv(R+"coverage.csv")
x["src"]=x.dataset.str.split("->").str[0]; x["dst"]=x.dataset.str.split("->").str[1]
c1=cov[cov.protocol=="P1"][["dataset","detector","seed","true_incidents","true_without_alert"]].rename(columns={"dataset":"dst"})
x=x.merge(c1,on=["dst","detector","seed"])
x["e2e_f1"]=2*x.tp/(2*x.tp+x.fp+x.fn+x.true_without_alert)
cx=x.groupby(["src","dst","detector","method"]).agg(e2e_f1=("e2e_f1","mean"),fp_h=("false_tickets_per_h","mean"),miss=("fn","mean")).reset_index()
cx.to_csv("cross_e2e.csv",index=False)
for det in ["lgbm","lr"]:
    print(det); print(cx[cx.detector==det].pivot_table(index="method",columns=["src","dst"],values="e2e_f1").reindex(ORDER).round(3).to_string())
# in-dataset P1 reference for the same target
s=pd.read_csv("e2e_summary.csv")
# label correction
lc=s[s.dataset.isin(["CICIDS2017","CICIDS2017orig"])].pivot_table(index=["detector","protocol","method"],columns="dataset",values="e2e_f1").round(3)
print(lc.to_string())
fl=pd.read_csv(R+"table_flow.csv"); print(fl[fl.dataset.isin(["CICIDS2017","CICIDS2017orig"])].round(4).to_string())
