"""Benchmark step B4: summary tables and statistical tests from results_bench/.

Writes results_bench/summary.md (human-readable) and results_bench/summary.json.
Statistics: Friedman test over tasks (one task = dataset x protocol x round x detector, F1 averaged over seeds),
average ranks with the Nemenyi critical difference (alpha = 0.05), and Wilcoxon signed-rank tests of every
method against lr10 with Holm correction.
"""
import json, glob
import numpy as np, pandas as pd
from scipy import stats
from config import RES, BENCH, W_MAIN, MAIN

# Nemenyi q_alpha (alpha=0.05) for k = 2..12 methods (Demsar, 2006)
Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164, 11: 3.219, 12: 3.268}
ORDER = ["escalate_all", "alert_count", "score_rank", "iforest", "lr3", "lr10", "rf", "lgbm", "lr10_aug", "lgbm_aug"]


def load():
    fs = [f for f in glob.glob(str(RES / "incidents_*.csv"))]
    d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    if "round" not in d: d["round"] = ""
    d["round"] = d["round"].fillna("")
    return d


def fmt(m, s):
    return f"{m:.3f} ± {s:.3f}" if np.isfinite(s) else f"{m:.3f}"


def pooled(g):
    """Pool folds (P1) / rounds into one confusion matrix per seed, then average over seeds."""
    keys = ["tp", "fp", "fn", "tn", "hours", "tickets", "alerts"]
    s = g.groupby("seed")[keys].sum()
    prec = s.tp / (s.tp + s.fp).replace(0, np.nan); rec = s.tp / (s.tp + s.fn).replace(0, np.nan)
    f1 = (2 * prec * rec / (prec + rec)).fillna(0)
    return pd.Series(dict(f1=f1.mean(), f1_sd=f1.std(ddof=1) if len(f1) > 1 else np.nan,
                          precision=prec.fillna(0).mean(), recall=rec.fillna(0).mean(),
                          false_tickets_per_h=(s.fp / s.hours).mean(), tickets_per_h=(s.tickets / s.hours).mean(),
                          missed=(s.fn).mean(), pos=(s.tp + s.fn).mean(), alerts_per_h=(s.alerts / s.hours).mean(),
                          prec_at_5_per_h=g.prec_at_5_per_h.mean(), n_seeds=len(s)))


def main():
    d = load(); out = {}; md = ["# Incident-triage benchmark: summary\n"]
    main_w = d[d.W == W_MAIN]
    # ---- table: per dataset x protocol x detector x method (rounds pooled)
    T = (main_w.groupby(["dataset", "protocol", "detector", "method"]).apply(pooled, include_groups=False).reset_index())
    T.to_csv(RES / "table_main.csv", index=False)
    for det in sorted(T.detector.unique()):
        md.append(f"\n## Detector: {det} (W = {W_MAIN} s), F1 mean ± SD over seeds | false tickets per hour | missed incidents\n")
        sub = T[T.detector == det]
        cols = sorted(set(zip(sub.dataset, sub.protocol)))
        md.append("| method | " + " | ".join(f"{a} {b}" for a, b in cols) + " |")
        md.append("|---|" + "---|" * len(cols))
        for m in ORDER:
            cells = []
            for a, b in cols:
                r = sub[(sub.dataset == a) & (sub.protocol == b) & (sub.method == m)]
                cells.append("" if r.empty else f"{fmt(r.f1.iloc[0], r.f1_sd.iloc[0])} / {r.false_tickets_per_h.iloc[0]:.2f} / {r.missed.iloc[0]:.0f}")
            md.append(f"| {m} | " + " | ".join(cells) + " |")
    # ---- statistics over tasks
    task = (main_w[main_w.protocol != "X"].groupby(["dataset", "protocol", "round", "detector", "method", "seed"])
            [["tp", "fp", "fn"]].sum().reset_index())
    task["f1"] = (2 * task.tp / (2 * task.tp + task.fp + task.fn).replace(0, np.nan)).fillna(0)
    piv = task.groupby(["dataset", "protocol", "round", "detector", "method"]).f1.mean().unstack("method")
    piv = piv[[m for m in ORDER if m in piv]].dropna()
    if len(piv) >= 3:
        ranks = piv.rank(axis=1, ascending=False).mean().sort_values()
        fr = stats.friedmanchisquare(*[piv[c] for c in piv])
        k, n = piv.shape[1], piv.shape[0]
        cd = Q05.get(k, np.nan) * np.sqrt(k * (k + 1) / (6 * n))
        wil = {}
        for m in piv:
            if m == "lr10": continue
            diff = piv[m] - piv["lr10"]
            wil[m] = float(stats.wilcoxon(diff).pvalue) if (diff != 0).any() else 1.0
        order = sorted(wil, key=wil.get); holm = {}; run = 0
        for i, m in enumerate(order):
            run = max(run, min(1, wil[m] * (len(order) - i))); holm[m] = run
        out["stats"] = dict(n_tasks=n, k=k, friedman_chi2=fr.statistic, friedman_p=fr.pvalue, nemenyi_cd=cd,
                            avg_rank=ranks.to_dict(), wilcoxon_vs_lr10_holm=holm,
                            mean_f1=piv.mean().to_dict())
        md.append(f"\n## Ranks over {n} tasks (Friedman chi2 = {fr.statistic:.1f}, p = {fr.pvalue:.2g}; Nemenyi CD = {cd:.2f})\n")
        md.append("| method | avg rank | mean F1 | Wilcoxon vs lr10 (Holm p) |\n|---|---|---|---|")
        for m, r in ranks.items():
            md.append(f"| {m} | {r:.2f} | {piv[m].mean():.3f} | {holm.get(m, float('nan')):.3g} |")
        piv.to_csv(RES / "table_tasks_f1.csv")
    # ---- window sensitivity (P1)
    ws = d[d.protocol == "P1"].groupby(["dataset", "detector", "W", "method"]).apply(pooled, include_groups=False).reset_index()
    ws.to_csv(RES / "table_window.csv", index=False)
    # ---- flow level vs incident level
    rows = []
    for f in glob.glob(str(RES / "flow_*.json")):
        ds = f.split("flow_")[-1][:-5]
        for k, v in json.load(open(f)).items():
            proto = k.split("__")[1]; det = k.split("__")[2]
            rows.append(dict(dataset=ds, protocol=proto.split("-")[0], round=proto, detector=det, **{x: v[x] for x in ("f1", "precision", "recall", "false_alerts")}))
    if rows:
        fl = pd.DataFrame(rows).groupby(["dataset", "protocol", "detector"])[["f1", "precision", "recall", "false_alerts"]].mean().reset_index()
        fl.to_csv(RES / "table_flow.csv", index=False)
        md.append("\n## Flow level (mean over seeds and rounds)\n")
        md.append(fl.to_markdown(index=False, floatfmt=".4f") if hasattr(fl, "to_markdown") else fl.to_string(index=False))
    json.dump(out, open(RES / "summary.json", "w"), indent=1, default=float)
    open(RES / "summary.md", "w", encoding="utf-8").write("\n".join(md))
    print("\n".join(md[:80]))


if __name__ == "__main__":
    main()
