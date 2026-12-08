"""Benchmark step B3b: end-to-end incident coverage.

Triage can only escalate candidates, i.e. groups that hold at least one alert. A genuine attack incident whose
flows raised no alert at all never reaches the analyst, and the triage metrics (computed on candidates) do not
count it as missed. This script counts, for every score file and W = W_MAIN, the genuine incidents in the test
part (groups with >= 50% DoS/DDoS flows) and how many of them contain at least one alert.
Output: results_bench/coverage.csv
Usage: python reproduce/bench/coverage.py [dataset ...]
"""
import sys, glob, re, time
import numpy as np, pandas as pd
from config import RES, MAIN, W_MAIN, TAU
from scores import load, SC


def coverage(d, p, te, W):
    m = te & ~np.isnan(p)
    f = pd.DataFrame({"day": d.day.astype(str).to_numpy()[m], "win": d.ts.to_numpy()[m] // (W * 10**9),
                      "key": d.key.to_numpy()[m], "y": d.y.to_numpy()[m], "a": p[m] >= TAU})
    g = f.groupby(["day", "win", "key"], sort=False).agg(share=("y", "mean"), na=("a", "sum"), n=("y", "size"))
    true = g[g.share >= 0.5]; miss = true[true.na == 0]
    return dict(true_incidents=int(len(true)), true_with_alert=int((true.na > 0).sum()),
                true_without_alert=int(len(miss)), true_median_flows=float(true.n.median()) if len(true) else np.nan,
                noalert_median_flows=float(miss.n.median()) if len(miss) else np.nan,
                noalert_le2_flows=int((miss.n <= 2).sum()), noalert_flows=int(miss.n.sum()))


def run(ds):
    d, _ = load(ds)
    d = d.drop(columns=[c for c in d.columns if c.startswith("f_")])
    rows = []
    for f in sorted(glob.glob(str(SC / f"{ds}__*.parquet"))):
        name = f.replace("\\", "/").split("/")[-1][:-8]
        _, proto, det, seed = name.split("__")
        sc = pd.read_parquet(f)
        r = coverage(d, sc.p.to_numpy(), sc.te.to_numpy().astype(bool), W_MAIN)
        r.update(dataset=ds, protocol=proto.split("-")[0], round=proto.split("-", 1)[1] if "-" in proto else "",
                 detector=det, seed=int(seed[1:]), W=W_MAIN)
        rows.append(r)
        print(f"  {name}: {r['true_with_alert']}/{r['true_incidents']} genuine incidents raise at least one alert", flush=True)
    return rows


if __name__ == "__main__":
    t0 = time.time()
    want = sys.argv[1:] or MAIN + ["CICIDS2017orig"]
    out = RES / "coverage.csv"
    old = pd.read_csv(out) if out.exists() else pd.DataFrame()
    rows = []
    for ds in want:
        rows += run(ds)
    new = pd.DataFrame(rows)
    if len(old):
        old = old[~old.dataset.isin(want)]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(out, index=False)
    print(f"wrote {out} in {(time.time()-t0)/60:.1f} min")
