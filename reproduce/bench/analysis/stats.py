import pandas as pd, numpy as np
from scipy import stats
from pathlib import Path as _P; import os as _os
_ROOT=_P(__file__).resolve().parents[3]; R=str(_ROOT/"results_bench")+_os.sep
_OUT=_ROOT/"results_bench"/"analysis"; (_OUT/"figs").mkdir(parents=True,exist_ok=True); _os.chdir(_OUT)
ORDER=["escalate_all","alert_count","score_rank","iforest","lr3","lr10","rf","lgbm","lr10_aug","lgbm_aug"]
MAIN=["CICIDS2017","CSECICIDS2018orig","CICDDoS2019"]
Q05={10:3.164}
r=pd.read_csv("e2e_rounds.csv"); r["round"]=r["round"].fillna("-"); r=r[r.dataset.isin(MAIN)]
t=r.groupby(["dataset","protocol","round","detector","method"]).e2e_f1.mean().unstack("method")[ORDER]
t=t.fillna(0)
# drop tasks where every method is identical (no information)
t=t[t.std(axis=1)>1e-9]
n,k=t.shape
rk=t.rank(axis=1,ascending=False).mean().sort_values()
fr=stats.friedmanchisquare(*[t[c] for c in t]); cd=Q05[k]*np.sqrt(k*(k+1)/(6*n))
print("tasks",n,"friedman",round(fr.statistic,1),fr.pvalue,"CD",round(cd,2))
w={}
for m in ORDER:
    if m=="rf": continue
    d=t[m]-t["rf"]; w[m]=stats.wilcoxon(d).pvalue if (d!=0).any() else 1
o=sorted(w,key=w.get); holm={}; run=0
for i,m in enumerate(o): run=max(run,min(1,w[m]*(len(o)-i))); holm[m]=run
out=pd.DataFrame({"avg_rank":rk,"mean_e2e_f1":t.mean(),"median":t.median(),"holm_p_vs_rf":pd.Series(holm)}).loc[rk.index]
print(out.round(4).to_string()); out.to_csv("ranks_e2e.csv")
# per regime: in-distribution vs shift
for reg,pro in [("in-dist",["P1"]),("shift",["P2","P3"])]:
    tt=t[t.index.get_level_values("protocol").isin(pro)]
    print(reg,len(tt), tt.rank(axis=1,ascending=False).mean().sort_values().round(2).to_dict())
    print("  mean", tt.mean().round(3).to_dict())
# detector comparison: best method per task, lgbm vs lr detector
b=t.max(axis=1).unstack("detector"); print(b.groupby(level="protocol").mean().round(3))
t.to_csv("tasks_e2e.csv")
