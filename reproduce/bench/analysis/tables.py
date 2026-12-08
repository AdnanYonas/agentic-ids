import pandas as pd, numpy as np, json
from pathlib import Path as _P; import os as _os
_ROOT=_P(__file__).resolve().parents[3]; R=str(_ROOT/"results_bench")+_os.sep
_OUT=_ROOT/"results_bench"/"analysis"; (_OUT/"figs").mkdir(parents=True,exist_ok=True); _os.chdir(_OUT)
NM={"CICIDS2017":"CIC-IDS2017","CSECICIDS2018orig":"CSE-CIC-IDS2018","CICDDoS2019":"CIC-DDoS2019","CICIDS2017orig":"CIC-IDS2017 (orig.)"}
MAIN=["CICIDS2017","CSECICIDS2018orig","CICDDoS2019"]
ORDER=["escalate_all","alert_count","score_rank","iforest","lr3","lr10","rf","lgbm","lr10_aug","lgbm_aug"]
LAB={"escalate_all":"Escalate all","alert_count":"Alert count","score_rank":"Score threshold","iforest":"Isolation Forest","lr3":"LR-3","lr10":"LR-10","rf":"Random forest","lgbm":"LightGBM","lr10_aug":"LR-10 + synth.","lgbm_aug":"LightGBM + synth."}
PN={"P1":"P1","P2":"P2","P3":"P3"}
SH={"CICIDS2017":"IDS17","CSECICIDS2018orig":"IDS18","CICDDoS2019":"DDoS19"}
s=pd.read_csv("e2e_summary.csv"); cov=pd.read_csv(R+"coverage.csv"); fl=pd.read_csv(R+"table_flow.csv"); tm=pd.read_csv(R+"table_main.csv")
out=[]
# T1 datasets
pl=json.loads(open(_ROOT/"data"/"bench"/"prep_log.json").read())
rows=[]
for ds in MAIN+["CICIDS2017orig"]:
    ks=[k for k in pl if k.split("/")[0]==ds]
    fl_=sum(pl[k]["final"] for k in ks); dos=sum(pl[k]["dos_flows"] for k in ks); h=sum(pl[k]["hours"] for k in ks)
    types=sorted({l for k in ks for l in pl[k]["attack_counts_raw"]})
    ti=cov[(cov.dataset==ds)&(cov.protocol=="P1")&(cov.detector=="lgbm")&(cov.seed==0)].iloc[0]
    rows.append(f"| {NM[ds]} | {', '.join(k.split('/')[1] for k in ks)} | {h:.1f} | {fl_:,} | {dos:,} | {len(types)} | {int(ti.true_incidents)} | {ti.true_median_flows:.0f} |")
out.append("TABLE datasets\n| Dataset | Days | Hours | Flows | DoS/DDoS flows | Attack labels | Genuine incidents (W=60 s) | Median flows per incident |\n|---|---|---|---|---|---|---|---|\n"+"\n".join(rows))
# T3 flow level + coverage
c=s[s.method=="escalate_all"].copy(); c["cov"]=1-c.noalert/c.true
m=fl.merge(c[["dataset","protocol","detector","cov"]],on=["dataset","protocol","detector"])
ea=tm[(tm.method=="escalate_all")&(tm.protocol!="X")][["dataset","protocol","detector","false_tickets_per_h"]]
m=m.merge(ea,on=["dataset","protocol","detector"])
rows=[]
for ds in MAIN:
  for p in ["P1","P2","P3"]:
    r=[SH[ds],p]
    for det in ["lgbm","lr"]:
        x=m[(m.dataset==ds)&(m.protocol==p)&(m.detector==det)].iloc[0]
        r+= [f"{x.f1:.3f}",f"{x.recall:.3f}",f"{x.false_alerts:,.0f}",f"{x['cov']:.2f}",f"{x.false_tickets_per_h:,.1f}"]
    rows.append("| "+" | ".join(r)+" |")
out.append("TABLE flow\n| Data | Prot. | LGBM F1 | LGBM recall | LGBM false alerts | LGBM cover. | LGBM false tickets/h | LR F1 | LR recall | LR false alerts | LR cover. | LR false tickets/h |\n|---|---|---|---|---|---|---|---|---|---|---|---|\n"+"\n".join(rows))
# T4/T5 e2e F1
for det in ["lgbm","lr"]:
    rows=[]
    sub=s[(s.detector==det)]
    best={}
    for ds in MAIN:
        for p in ["P1","P2","P3"]:
            best[(ds,p)]=sub[(sub.dataset==ds)&(sub.protocol==p)].e2e_f1.max()
    for mth in ORDER:
        r=[LAB[mth]]
        for ds in MAIN:
            for p in ["P1","P2","P3"]:
                x=sub[(sub.dataset==ds)&(sub.protocol==p)&(sub.method==mth)].iloc[0]
                v=f"{x.e2e_f1:.3f}"; v=f"**{v}**" if abs(x.e2e_f1-best[(ds,p)])<5e-4 else v
                if p=="P1": v+=f" ± {x.e2e_f1_sd:.3f}"
                r.append(v)
        rows.append("| "+" | ".join(r)+" |")
    hdr="| Method | "+" | ".join(f"{SH[d]} {p}" for d in MAIN for p in ["P1","P2","P3"])+" |"
    out.append(f"TABLE e2e_{det}\n"+hdr+"\n|"+"---|"*10+"\n"+"\n".join(rows))
# false tickets per hour (candidate-level fp/h) for selected methods
tmm=tm[(tm.protocol!="X")&tm.dataset.isin(MAIN)]
rows=[]
for det in ["lgbm","lr"]:
  for mth in ["escalate_all","alert_count","lr10","rf","lgbm"]:
    r=[det.upper() if det=="lr" else "LGBM",LAB[mth]]
    for ds in MAIN:
        for p in ["P1","P2","P3"]:
            x=tmm[(tmm.dataset==ds)&(tmm.protocol==p)&(tmm.detector==det)&(tmm.method==mth)].iloc[0]
            r.append(f"{x.false_tickets_per_h:,.2f}")
    rows.append("| "+" | ".join(r)+" |")
out.append("TABLE fph\n| Detector | Method | "+" | ".join(f"{SH[d]} {p}" for d in MAIN for p in ["P1","P2","P3"])+" |\n|"+"---|"*11+"\n"+"\n".join(rows))
# ranks
rk=pd.read_csv("ranks_e2e.csv",index_col=0)
out.append("TABLE ranks\n| Method | Average rank | Mean E2E F1 | Median E2E F1 | Holm-adjusted p vs random forest |\n|---|---|---|---|---|\n"+"\n".join(f"| {LAB[i]} | {r.avg_rank:.2f} | {r.mean_e2e_f1:.3f} | {r['median']:.3f} | {'–' if np.isnan(r.holm_p_vs_rf) else f'{r.holm_p_vs_rf:.3g}'} |" for i,r in rk.iterrows()))
# cross
cx=pd.read_csv("cross_e2e.csv")
pairs=[(a,b) for a in MAIN for b in MAIN if a!=b]
rows=[]
for det in ["lgbm","lr"]:
  for mth in ["escalate_all","alert_count","lr3","lr10","rf","lgbm"]:
    r=["LGBM" if det=="lgbm" else "LR",LAB[mth]]
    for a,b in pairs:
        x=cx[(cx.src==a)&(cx.dst==b)&(cx.detector==det)&(cx.method==mth)].iloc[0]; r.append(f"{x.e2e_f1:.3f}")
    rows.append("| "+" | ".join(r)+" |")
out.append("TABLE cross\n| Detector | Method | "+" | ".join(f"{SH[a]}→{SH[b]}" for a,b in pairs)+" |\n|"+"---|"*8+"\n"+"\n".join(rows))
# label correction
rows=[]
for det in ["lgbm","lr"]:
  for p in ["P1","P2","P3"]:
    f1=fl[(fl.protocol==p)&(fl.detector==det)]
    a=f1[f1.dataset=="CICIDS2017"].iloc[0]; b=f1[f1.dataset=="CICIDS2017orig"].iloc[0]
    sa=s[(s.dataset=="CICIDS2017")&(s.protocol==p)&(s.detector==det)].set_index("method").e2e_f1
    sb=s[(s.dataset=="CICIDS2017orig")&(s.protocol==p)&(s.detector==det)].set_index("method").e2e_f1
    ba,bb=sa.idxmax(),sb.idxmax()
    ra=sa.rank(ascending=False); rb=sb.rank(ascending=False)
    from scipy.stats import spearmanr
    rho=spearmanr(sa[ORDER],sb[ORDER]).statistic
    rows.append(f"| {'LGBM' if det=='lgbm' else 'LR'} | {p} | {a.false_alerts:,.0f} / {b.false_alerts:,.0f} | {sa['escalate_all']:.3f} / {sb['escalate_all']:.3f} | {LAB[ba]} ({sa[ba]:.3f}) / {LAB[bb]} ({sb[bb]:.3f}) | {rho:.2f} |")
out.append("TABLE labels\n| Detector | Protocol | False alerts (corrected / original) | Escalate-all E2E F1 (corr. / orig.) | Best method (corr. / orig.) | Spearman ρ of method ranking |\n|---|---|---|---|---|---|\n"+"\n".join(rows))
# window sensitivity candidate-level F1 for lgbm detector
w=pd.read_csv(R+"table_window.csv"); w=w[w.dataset.isin(MAIN)]
rows=[]
for ds in MAIN:
  for mth in ["escalate_all","alert_count","lr10","rf"]:
    r=[SH[ds],LAB[mth]]
    for W in [10,30,60,120,300]:
        x=w[(w.dataset==ds)&(w.detector=="lgbm")&(w.method==mth)&(w.W==W)]
        r.append(f"{x.f1.iloc[0]:.3f}" if len(x) else "–")
    rows.append("| "+" | ".join(r)+" |")
out.append("TABLE window\n| Dataset | Method | W=10 s | 30 s | 60 s | 120 s | 300 s |\n|---|---|---|---|---|---|---|\n"+"\n".join(rows))
open("tables.md","w",encoding="utf-8").write("\n\n".join(out)); print("tables written to results_bench/analysis/tables.md")
