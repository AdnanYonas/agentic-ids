"""Benchmark step B3: incident candidates and incident-level triage methods under all protocols.

Incident candidate: all flows to one destination (IP, or port when the dataset has no IPs) within a W-second
window, if at least one of them is an alert (p >= TAU). Label: genuine incident when >= 50% of its flows are
DoS/DDoS. Its 'type' is the most frequent DoS/DDoS label among its flows.

Triage methods (each decides, per candidate, whether to open a ticket):
  escalate_all   every candidate                          alert_count  n_alerts >= kappa (kappa tuned on train)
  score_rank     mean alert probability >= theta (tuned)  iforest      Isolation Forest anomaly score, threshold tuned
  lr3            logistic regression on 3 alert features lr10         logistic regression on 10 aggregate features
  rf             random forest (10 features)              lgbm         LightGBM (10 features)
  lr10_aug, lgbm_aug   the same models trained on real plus composition-controlled synthetic candidates
Protocols: P1 (window-grouped CV), P2 (new day), P3 (unseen attack type), X (cross-dataset: train on all
candidates of dataset A, test on dataset B), N (original vs corrected labels, CSE-CIC-IDS2018 DDoS days).
Usage: python reproduce/bench/incidents.py <dataset|cross|noise> [W ...]
"""
import sys, json, time, re, glob
import numpy as np, pandas as pd
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from config import DATASETS, MAIN, BENCH, RES, TAU, CRIT, W_MAIN, W_SENS, SEEDS, SEEDS_SHIFT, K
from scores import load, SC, DETECTORS, safe

F10 = ["log_n_flows", "log_n_alerts", "alert_fraction", "prob_mean_alerts", "prob_mean_all", "critical_fraction",
       "log_duration_mean", "log_pkts_per_s_mean", "log_bytes_per_s_mean", "log_iat_mean_mean"]
F3 = ["log_n_alerts", "prob_mean_alerts", "critical_fraction"]
METHODS = ["escalate_all", "alert_count", "score_rank", "iforest", "lr3", "lr10", "rf", "lgbm", "lr10_aug", "lgbm_aug"]
CAND = BENCH / "candidates"; CAND.mkdir(exist_ok=True)


# ---------------------------------------------------------------- candidates
def candidates(d, p, W, extra=None):
    """d: flow table (ts, key, y, atk, dur, pps, bps, iat, day); p: flow scores. extra: per-flow columns to carry
    (majority value per candidate)."""
    a = p >= TAU
    win = d.ts.to_numpy() // (W * 10**9)
    f = pd.DataFrame({"day": d.day.astype(str).to_numpy(), "win": win, "key": d.key.to_numpy(),
                      "y": d.y.to_numpy(), "a": a, "p": p, "pa": np.where(a, p, 0.0),
                      "crit": a & (p >= CRIT),
                      "ldur": np.log1p(np.clip(d["dur"].to_numpy(), 0, None)), "lpps": np.log1p(np.clip(d["pps"].to_numpy(), 0, None)),
                      "lbps": np.log1p(np.clip(d["bps"].to_numpy(), 0, None)), "liat": np.log1p(np.clip(d["iat"].to_numpy(), 0, None))})
    gk = ["day", "win", "key"]
    gid = f.groupby(gk, sort=False, observed=True).ngroup().to_numpy()
    keep = np.bincount(gid, weights=a.astype(float))[gid] > 0
    f = f[keep]
    g = f.groupby(gk, sort=True)
    c = g.agg(n=("y", "size"), na=("a", "sum"), spa=("pa", "sum"), ncrit=("crit", "sum"), pm=("p", "mean"),
              ldur=("ldur", "mean"), lpps=("lpps", "mean"), lbps=("lbps", "mean"), liat=("liat", "mean"),
              share=("y", "mean")).reset_index()
    c["log_n_flows"] = np.log1p(c.n); c["log_n_alerts"] = np.log1p(c.na); c["alert_fraction"] = c.na / c.n
    c["prob_mean_alerts"] = c.spa / c.na; c["prob_mean_all"] = c.pm; c["critical_fraction"] = c.ncrit / c.na
    c["log_duration_mean"] = c.ldur; c["log_pkts_per_s_mean"] = c.lpps
    c["log_bytes_per_s_mean"] = c.lbps; c["log_iat_mean_mean"] = c.liat
    c["label"] = (c.share >= 0.5).astype(int)
    # dominant DoS/DDoS type per candidate
    atk = d.atk.astype(str).to_numpy()[keep]
    t = pd.DataFrame({"day": f.day.to_numpy(), "win": f.win.to_numpy(), "key": f.key.to_numpy(), "atk": atk})[f.y.to_numpy() == 1]
    if len(t):
        dom = t.groupby(gk + ["atk"]).size().reset_index(name="cnt").sort_values("cnt").drop_duplicates(gk, keep="last")
        c = c.merge(dom[gk + ["atk"]].rename(columns={"atk": "type"}), on=gk, how="left")
    else:
        c["type"] = np.nan
    c["type"] = c["type"].fillna("BENIGN").astype(str)
    if extra:
        for col, vals in extra.items():
            e = pd.DataFrame({"day": f.day.to_numpy(), "win": f.win.to_numpy(), "key": f.key.to_numpy(), col: np.asarray(vals)[keep]})
            m = e.groupby(gk)[col].agg(lambda s: s.value_counts().index[0]).reset_index()
            c = c.merge(m, on=gk, how="left")
    c["hour"] = (c.win * W) // 3600
    return c.drop(columns=["spa", "ncrit", "pm", "ldur", "lpps", "lbps", "liat"])


def hours_covered(d):
    """Monitored hours per day = span of flow timestamps."""
    s = d.groupby(d.day.astype(str), observed=True).ts.agg(lambda x: (x.max() - x.min()) / 3.6e12)
    return s.to_dict()


# ---------------------------------------------------------------- synthetic candidates
TYPES = {  # name: (flows range, DoS/DDoS-share range)
    "high_ddos": ((300, 1000), (0.90, 1.00)), "medium_ddos": ((50, 300), (0.60, 0.90)),
    "lowrate_ddos": ((5, 50), (0.55, 1.00)), "benign_burst": ((300, 1000), (0.00, 0.05)),
    "ambiguous_mixed": ((20, 300), (0.10, 0.45))}


def synth(pool, n_per_type, seed):
    """Composition-controlled resampling of real flows (with their out-of-sample scores)."""
    rng = np.random.default_rng(seed)
    dd = pool[pool.y == 1]; ben = pool[pool.y == 0]
    if len(dd) == 0 or len(ben) == 0:
        return pd.DataFrame()
    fp = ben[ben.p >= TAU]
    if len(fp) == 0:
        fp = ben.nlargest(50, "p")
    topkeys = ben.key.value_counts().index[:20].to_numpy()
    rows = []
    for t, ((nlo, nhi), (slo, shi)) in TYPES.items():
        for _ in range(n_per_type):
            n = int(rng.integers(nlo, nhi + 1)); nd = int(round(rng.uniform(slo, shi) * n))
            bk = ben[ben.key == rng.choice(topkeys)]
            parts = [dd.sample(nd, replace=True, random_state=int(rng.integers(1e9)))] if nd else []
            parts.append(bk.sample(n - nd, replace=True, random_state=int(rng.integers(1e9))))
            g = pd.concat(parts)
            if not (g.p >= TAU).any():
                k = int(rng.integers(1, 4))
                g = pd.concat([g.iloc[k:], fp.sample(k, replace=True, random_state=int(rng.integers(1e9)))])
            a = g.p >= TAU
            rows.append(dict(log_n_flows=np.log1p(len(g)), log_n_alerts=np.log1p(a.sum()), alert_fraction=a.mean(),
                             prob_mean_alerts=g.p[a].mean(), prob_mean_all=g.p.mean(),
                             critical_fraction=(g.p[a] >= CRIT).mean(),
                             log_duration_mean=np.log1p(np.clip(g.dur, 0, None)).mean(),
                             log_pkts_per_s_mean=np.log1p(np.clip(g.pps, 0, None)).mean(),
                             log_bytes_per_s_mean=np.log1p(np.clip(g.bps, 0, None)).mean(),
                             log_iat_mean_mean=np.log1p(np.clip(g["iat"], 0, None)).mean(),
                             n=len(g), na=int(a.sum()), label=int(g.y.mean() >= 0.5), synth_type=t))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- triage methods
def tune_threshold(s, y):
    """Threshold on score s that maximises F1 on training candidates."""
    best, bf = np.inf, -1
    for t in np.unique(np.quantile(s, np.linspace(0, 1, 201))):
        yp = s >= t; tp = (yp & (y == 1)).sum()
        f1 = 2 * tp / (yp.sum() + (y == 1).sum()) if yp.sum() + (y == 1).sum() else 0
        if f1 > bf: bf, best = f1, t
    return best


def triage(method, tr, te, pool=None, seed=0):
    """Returns (decision 0/1, score) for the test candidates."""
    ytr = tr.label.to_numpy()
    one_class = len(np.unique(ytr)) < 2
    if method == "escalate_all":
        return np.ones(len(te), int), np.ones(len(te))
    if method == "alert_count":
        th = tune_threshold(tr.na.to_numpy().astype(float), ytr)
        s = te.na.to_numpy().astype(float); return (s >= th).astype(int), s
    if method == "score_rank":
        th = tune_threshold(tr.prob_mean_alerts.to_numpy(), ytr)
        s = te.prob_mean_alerts.to_numpy(); return (s >= th).astype(int), s
    if method == "iforest":
        m = make_pipeline(StandardScaler(), IsolationForest(n_estimators=300, random_state=seed)).fit(tr[F10])
        s_tr, s = -m.decision_function(tr[F10]), -m.decision_function(te[F10])
        th = tune_threshold(s_tr, ytr); return (s >= th).astype(int), s
    if one_class:
        return np.full(len(te), int(ytr[0])), np.full(len(te), float(ytr[0]))
    trn = tr
    if method.endswith("_aug"):
        syn = synth(pool, 40, seed) if pool is not None else pd.DataFrame()
        trn = pd.concat([tr[F10 + ["label"]], syn[F10 + ["label"]]]) if len(syn) else tr
        method = method[:-4]
    feats = F3 if method == "lr3" else F10
    if method in ("lr3", "lr10"):
        m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced"))
    elif method == "rf":
        m = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced", random_state=seed, n_jobs=-1)
    else:
        m = lgb.LGBMClassifier(n_estimators=200, num_leaves=15, min_child_samples=5, learning_rate=0.05,
                               class_weight="balanced", random_state=seed, verbose=-1, n_jobs=1)
    m.fit(trn[feats], trn.label)
    s = m.predict_proba(te[feats])[:, 1]
    return (s >= 0.5).astype(int), s


# ---------------------------------------------------------------- metrics
def metrics(te, yp, s, hours):
    y = te.label.to_numpy(); yp = np.asarray(yp)
    tp = int(((yp == 1) & (y == 1)).sum()); fp = int(((yp == 1) & (y == 0)).sum())
    fn = int(((yp == 0) & (y == 1)).sum()); tn = int(((yp == 0) & (y == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0; rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    out = dict(n=len(y), pos=int(y.sum()), tp=tp, fp=fp, fn=fn, tn=tn, precision=prec, recall=rec, f1=f1,
               hours=hours, tickets=int(yp.sum()), tickets_per_h=yp.sum() / hours, false_tickets_per_h=fp / hours,
               alerts=int(te.na.sum()), alerts_per_h=te.na.sum() / hours,
               compression=te.na.sum() / max(1, yp.sum()), missed_rate=fn / max(1, y.sum()),
               cost_1to10_per_h=(fp + 10 * fn) / hours)
    # precision at a fixed analyst budget of b tickets per hour (candidates ranked by score inside each hour)
    for b in (1, 5, 20):
        r = te.assign(s=s, y=y).sort_values("s", ascending=False).groupby(["day", "hour"]).head(b)
        out[f"prec_at_{b}_per_h"] = float(r.y.mean()) if len(r) else np.nan
        out[f"rec_at_{b}_per_h"] = float(r.y.sum() / max(1, y.sum()))
    return out


# ---------------------------------------------------------------- protocols
def flow_pool(d, p, mask):
    return pd.DataFrame({"key": d.key.to_numpy()[mask], "y": d.y.to_numpy()[mask], "p": p[mask],
                         "dur": d["dur"].to_numpy()[mask], "pps": d["pps"].to_numpy()[mask],
                         "bps": d["bps"].to_numpy()[mask], "iat": d["iat"].to_numpy()[mask]})


def evaluate_split(tr, te, pool, hours, seed, tag, rows):
    if len(te) == 0 or len(tr) == 0:
        return
    for mth in METHODS:
        yp, s = triage(mth, tr, te, pool, seed)
        m = metrics(te, yp, s, hours); m.update(tag); m["method"] = mth
        rows.append(m)
        te.loc[:, f"pred_{mth}"] = yp


def run_dataset(ds, Ws):
    d, _ = load(ds)
    d = d.drop(columns=[c for c in d.columns if c.startswith("f_")])
    hrs = hours_covered(d); total_h = sum(hrs.values())
    rows = []
    for W in Ws:
        for det in DETECTORS:
            # ---- P1
            for s in SEEDS:
                f = SC / f"{ds}__P1__{det}__s{s}.parquet"
                if not f.exists(): continue
                sc = pd.read_parquet(f); p = sc.p.to_numpy()
                c = candidates(d, p, W, extra={"fold": sc.fold.to_numpy()})
                preds = []
                for k in range(K):
                    tr, te = c[c.fold != k], c[c.fold == k].copy()
                    pool = flow_pool(d, p, sc.fold.to_numpy() != k)
                    evaluate_split(tr, te, pool, total_h / K, s, dict(dataset=ds, protocol="P1", detector=det, seed=s, W=W, fold=k), rows)
                    preds.append(te)
                if W == W_MAIN:
                    pd.concat(preds).to_csv(CAND / f"{ds}__P1__{det}__s{s}__W{W}.csv", index=False)
            if W != W_MAIN:
                continue
            # ---- P2 and P3
            for proto in ("P2", "P3"):
                for s in SEEDS_SHIFT:
                    for f in sorted(glob.glob(str(SC / f"{ds}__{proto}-*__{det}__s{s}.parquet"))):
                        rnd = re.search(rf"__{proto}-(.+?)__", f).group(1)
                        sc = pd.read_parquet(f); p = sc.p.to_numpy(); te_m = sc.te.to_numpy()
                        ok = ~np.isnan(p)
                        dd = d[ok]; pp = p[ok]
                        c = candidates(dd, pp, W, extra={"te": te_m[ok].astype(int)})
                        tr, te = c[c.te == 0], c[c.te == 1].copy()
                        h = hrs.get(rnd, 0) if proto == "P2" else \
                            np.unique(dd.ts.to_numpy()[te_m[ok]] // (60 * 10**9)).size / 60
                        pool = flow_pool(dd, pp, te_m[ok] == 0)
                        evaluate_split(tr, te, pool, h, s, dict(dataset=ds, protocol=proto, round=rnd, detector=det, seed=s, W=W), rows)
                        te.to_csv(CAND / f"{ds}__{proto}-{rnd}__{det}__s{s}__W{W}.csv", index=False)
            print(f"  {ds} W={W} {det}: done", flush=True)
    return rows


def run_cross():
    """Train on all P1 candidates of dataset A, test on all P1 candidates of dataset B (same detector and seed)."""
    rows = []
    for det in DETECTORS:
        for s in SEEDS:
            cs, hs = {}, {}
            for ds in MAIN:
                f = CAND / f"{ds}__P1__{det}__s{s}__W{W_MAIN}.csv"
                if f.exists():
                    cs[ds] = pd.read_csv(f)
                    hs[ds] = sum(json.load(open(RES / "hours.json")).get(ds, {}).values()) if (RES / "hours.json").exists() else 1.0
            for A in cs:
                for B in cs:
                    if A == B: continue
                    evaluate_split(cs[A], cs[B].copy(), None, hs[B], s,
                                   dict(dataset=f"{A}->{B}", protocol="X", detector=det, seed=s, W=W_MAIN), rows)
    return rows


if __name__ == "__main__":
    what = sys.argv[1]
    Ws = [int(x) for x in sys.argv[2:]] or W_SENS
    t0 = time.time()
    if what == "cross":
        rows = run_cross(); out = RES / "incidents_cross.csv"
    else:
        dd, _ = load(what); hf = RES / "hours.json"
        H = json.load(open(hf)) if hf.exists() else {}
        H[what] = hours_covered(dd); json.dump(H, open(hf, "w"), indent=1); del dd
        rows = run_dataset(what, Ws); out = RES / f"incidents_{what}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"wrote {out} ({len(rows)} rows) in {(time.time()-t0)/60:.1f} min")
