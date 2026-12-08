import pandas as pd, numpy as np, json, matplotlib
from pathlib import Path as _P; import os as _os
_ROOT=_P(__file__).resolve().parents[3]; R=str(_ROOT/"results_bench")+_os.sep
_OUT=_ROOT/"results_bench"/"analysis"; (_OUT/"figs").mkdir(parents=True,exist_ok=True); _os.chdir(_OUT)
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size":9,"font.family":"serif","axes.spines.top":False,"axes.spines.right":False})
NM={"CICIDS2017":"CIC-IDS2017","CSECICIDS2018orig":"CSE-CIC-IDS2018","CICDDoS2019":"CIC-DDoS2019","CICIDS2017orig":"CIC-IDS2017 (orig.)"}
PN={"P1":"in-dataset","P2":"new day","P3":"unseen type"}
MAIN=["CICIDS2017","CSECICIDS2018orig","CICDDoS2019"]
fl=pd.read_csv(R+"table_flow.csv"); s=pd.read_csv("e2e_summary.csv")
tm=pd.read_csv(R+"table_main.csv")
# Fig 1: flow F1 vs false tickets/h when every alerted group is escalated
ea=tm[(tm.method=="escalate_all")&(tm.protocol!="X")][["dataset","protocol","detector","false_tickets_per_h"]]
m=fl.merge(ea,on=["dataset","protocol","detector"]); m=m[m.dataset.isin(MAIN)]
fig,ax=plt.subplots(figsize=(5.2,4.2)); mk={"P1":"o","P2":"s","P3":"^"}; col={"CICIDS2017":"#1f77b4","CSECICIDS2018orig":"#d62728","CICDDoS2019":"#2ca02c"}
for _,r in m.iterrows():
    ax.scatter(r.f1,max(r.false_tickets_per_h,0.01),marker=mk[r.protocol],s=45,facecolor=col[r.dataset] if r.detector=="lgbm" else "white",edgecolor=col[r.dataset],lw=1.3)
ax.set_yscale("log"); ax.set_xlabel("Flow-level F1 of the detector"); ax.set_ylabel("False tickets per hour\n(every alerted group escalated)")
from matplotlib.lines import Line2D
h=[Line2D([],[],ls="",marker="o",color=c,label=NM[d]) for d,c in col.items()]+[Line2D([],[],ls="",marker=mk[p],color="k",mfc="none",label=PN[p]) for p in mk]+[Line2D([],[],ls="",marker="o",color="grey",label="LightGBM detector"),Line2D([],[],ls="",marker="o",color="grey",mfc="white",label="Logistic-regression detector")]
ax.legend(handles=h,fontsize=7,frameon=False,loc="upper center",bbox_to_anchor=(0.5,-0.2),ncol=3); ax.set_ylim(0.05,5e4)
fig.tight_layout(); fig.savefig("figs/fig_accuracy_vs_load.pdf"); fig.savefig("figs/fig_accuracy_vs_load.png",dpi=300); plt.close()
# Fig 2: coverage
c=s[(s.method=="escalate_all")&s.dataset.isin(MAIN)].copy(); c["cov"]=1-c.noalert/c.true
fig,axs=plt.subplots(1,3,figsize=(6.8,2.4),sharey=True)
for ax,d in zip(axs,MAIN):
    sub=c[c.dataset==d]; x=np.arange(3)
    for j,det in enumerate(["lgbm","lr"]):
        v=[sub[(sub.protocol==p)&(sub.detector==det)]["cov"].iloc[0] for p in ["P1","P2","P3"]]
        ax.bar(x+(j-0.5)*0.38,v,0.38,color="#444" if det=="lgbm" else "#bbb",label="LightGBM detector" if det=="lgbm" else "LR detector")
    ax.set_xticks(x); ax.set_xticklabels([PN[p] for p in ["P1","P2","P3"]],fontsize=7.5); ax.set_title(NM[d],fontsize=9); ax.set_ylim(0,1.05)
axs[0].set_ylabel("Genuine incidents with\n$\\geq$1 alert (coverage)"); axs[0].legend(fontsize=7,frameon=False,loc="lower left")
fig.tight_layout(); fig.savefig("figs/fig_coverage.pdf"); fig.savefig("figs/fig_coverage.png",dpi=300); plt.close()
# Fig 3: average ranks (end-to-end F1) with Nemenyi CD
rk=pd.read_csv("ranks_e2e.csv",index_col=0)
LAB={"escalate_all":"Escalate all","alert_count":"Alert count","score_rank":"Score threshold","iforest":"Isolation Forest","lr3":"LR (3 features)","lr10":"LR (10 features)","rf":"Random forest","lgbm":"LightGBM","lr10_aug":"LR (10) + synthetic","lgbm_aug":"LightGBM + synthetic"}
fig,ax=plt.subplots(figsize=(5.2,2.8)); o=rk.sort_values("avg_rank"); y=np.arange(len(o))[::-1]
ax.errorbar(o.avg_rank,y,xerr=1.52/2,fmt="o",color="k",capsize=3,ms=4)
ax.set_yticks(y); ax.set_yticklabels([LAB[i] for i in o.index]); ax.set_xlabel("Average rank over 79 tasks (end-to-end F1; bars = Nemenyi CD/2)")
fig.tight_layout(); fig.savefig("figs/fig_ranks.pdf"); fig.savefig("figs/fig_ranks.png",dpi=300); plt.close()
print("figures done")
