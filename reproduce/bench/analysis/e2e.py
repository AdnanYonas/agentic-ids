import pandas as pd, numpy as np, glob
from pathlib import Path as _P; import os as _os
_ROOT=_P(__file__).resolve().parents[3]; R=str(_ROOT/"results_bench")+_os.sep
_OUT=_ROOT/"results_bench"/"analysis"; (_OUT/"figs").mkdir(parents=True,exist_ok=True); _os.chdir(_OUT)
MAIN=["CICIDS2017","CSECICIDS2018orig","CICDDoS2019"]
ORDER=["escalate_all","alert_count","score_rank","iforest","lr3","lr10","rf","lgbm","lr10_aug","lgbm_aug"]
inc=pd.concat([pd.read_csv(f) for f in glob.glob(R+"incidents_*.csv") if "cross" not in f],ignore_index=True)
inc["round"]=inc["round"].fillna(""); inc=inc[inc.W==60]
cov=pd.read_csv(R+"coverage.csv"); cov["round"]=cov["round"].fillna("")
k=["dataset","protocol","round","detector","seed"]
a=inc.groupby(k+["method"])[["tp","fp","fn","hours","tickets","alerts"]].sum().reset_index()
# rounds with no candidates: add zero rows for every method
allr=cov[k].drop_duplicates()
full=allr.merge(pd.DataFrame({"method":ORDER}),how="cross").merge(a,on=k+["method"],how="left").fillna({"tp":0,"fp":0,"fn":0,"tickets":0,"alerts":0})
full=full.merge(cov[k+["true_incidents","true_without_alert"]],on=k)
full["miss_total"]=full.fn+full.true_without_alert
full["e2e_f1"]=2*full.tp/(2*full.tp+full.fp+full.miss_total).replace(0,np.nan)
full["e2e_recall"]=full.tp/full.true_incidents
full.to_csv("e2e_rounds.csv",index=False)
# pooled per seed over rounds
g=full.groupby(["dataset","protocol","detector","method","seed"])[["tp","fp","fn","true_incidents","true_without_alert","miss_total","hours","tickets"]].sum().reset_index()
g["e2e_f1"]=2*g.tp/(2*g.tp+g.fp+g.miss_total); g["e2e_recall"]=g.tp/g.true_incidents
g["cand_f1"]=2*g.tp/(2*g.tp+g.fp+g.fn)
g.to_csv("e2e_seed.csv",index=False)
s=g.groupby(["dataset","protocol","detector","method"]).agg(e2e_f1=("e2e_f1","mean"),e2e_f1_sd=("e2e_f1","std"),e2e_recall=("e2e_recall","mean"),cand_f1=("cand_f1","mean"),fp=("fp","mean"),miss=("miss_total","mean"),noalert=("true_without_alert","mean"),true=("true_incidents","mean")).reset_index()
s.to_csv("e2e_summary.csv",index=False)
for det in ["lgbm","lr"]:
    p=s[(s.detector==det)&s.dataset.isin(MAIN)].pivot_table(index="method",columns=["dataset","protocol"],values="e2e_f1").reindex(ORDER)
    print(det); print(p.round(3).to_string())
c2=s[(s.method=="escalate_all")][["dataset","protocol","detector","true","noalert"]]
c2["coverage"]=1-c2.noalert/c2.true; print(c2.round(3).to_string())
