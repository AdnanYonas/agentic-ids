"""Benchmark step B2: out-of-sample flow scores from two flow detectors, under three protocols.

Detectors: LightGBM (strong) and logistic regression (weak). A flow is an alert when p >= TAU.
Every flow is scored by a model that never saw it, nor any flow of its 60-s window.
  P1  window-grouped CV inside a dataset: 60-s windows stay whole and go to one of K folds
      (stratified by whether the window holds DoS/DDoS traffic). File: <ds>__P1__<det>__s<seed>.
  P2  new day: for each day D, a model trained on the other days scores day D ("test" rows), and a
      K_INNER-fold window-grouped CV inside the other days scores the training rows, so that the incident
      models of this round are trained on scores that never saw day D. File: <ds>__P2-<D>__<det>__s<seed>.
  P3  unseen attack type: for each DoS/DDoS label t, W_t = all 60-s windows that contain type t. A model trained
      outside W_t, without any type-t flow, scores the flows in W_t ("test" rows); a K_INNER-fold CV outside W_t
      scores the rest. File: <ds>__P3-<t>__<det>__s<seed>.
Each file holds p (float32) for every flow of the dataset, aligned with the concatenated day tables,
plus 'te' (test row of this round) and 'fold' (P1 fold of the flow's window).
Usage: python reproduce/bench/scores.py <dataset> [P1 P2 P3]
"""
import sys, json, time, re
import numpy as np, pandas as pd
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score, precision_score, recall_score
from config import DATASETS, BENCH, RES, TRAIN_CAP, K, K_INNER, GROUP_SECONDS, SEEDS, SEEDS_SHIFT, TAU

SC = BENCH / "scores"; SC.mkdir(exist_ok=True)
DETECTORS = ["lgbm", "lr"]


def safe(t):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(t))


def load(ds):
    parts = []
    src = DATASETS[ds].get("tables_from", ds)
    for day in DATASETS[ds]["days"]:
        f = BENCH / f"{src}__{day}.parquet"
        if f.exists():
            parts.append(pd.read_parquet(f).assign(day=day))
    if not parts:
        raise SystemExit(f"No prepared tables for {ds}. Run prepare.py first.")
    d = pd.concat(parts, ignore_index=True); del parts
    d["day"] = d["day"].astype("category"); d["atk"] = d["atk"].astype("category")
    fcols = [c for c in d.columns if c.startswith("f_")]
    d[fcols] = d[fcols].fillna(0).astype("float32")   # a feature missing on some day becomes 0
    d["grp"] = (d.ts // (GROUP_SECONDS * 10**9)).astype("int64")
    return d, fcols


def subsample(idx, y, seed):
    """All DoS/DDoS rows plus benign rows, at most TRAIN_CAP rows in total."""
    if len(idx) <= TRAIN_CAP:
        return idx
    rng = np.random.default_rng(seed)
    pos, neg = idx[y[idx] == 1], idx[y[idx] == 0]
    neg = rng.choice(neg, max(0, TRAIN_CAP - len(pos)), replace=False)
    return np.sort(np.concatenate([pos, neg]))


def fit_predict(det, X, y, tr, te, seed):
    tr = subsample(tr, y, seed)
    if len(te) == 0:
        return np.empty(0, "float32")
    if y[tr].sum() == 0 or y[tr].sum() == len(tr):
        return np.full(len(te), float(y[tr].mean()), "float32")
    out = np.empty(len(te), "float32")
    if det == "lgbm":
        pos = y[tr].mean()
        m = lgb.LGBMClassifier(n_estimators=200, num_leaves=63, learning_rate=0.1, subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.8, min_child_samples=50, scale_pos_weight=(1 - pos) / pos,
                               random_state=seed, n_jobs=-1, verbose=-1)
        m.fit(X[tr], y[tr])
        for i in range(0, len(te), 1_000_000):
            out[i:i + 1_000_000] = m.predict_proba(X[te[i:i + 1_000_000]])[:, 1]
        return out
    sc = StandardScaler().fit(X[tr])
    m = LogisticRegression(C=1.0, max_iter=300, class_weight="balanced", random_state=seed)
    m.fit(np.clip(sc.transform(X[tr]), -50, 50), y[tr])
    for i in range(0, len(te), 1_000_000):
        out[i:i + 1_000_000] = m.predict_proba(np.clip(sc.transform(X[te[i:i + 1_000_000]]), -50, 50))[:, 1]
    return out


def group_folds(grp, y, idx, k, seed):
    """Window-grouped stratified folds for the rows idx; returns a fold number per row of idx."""
    g = grp[idx]
    gy = pd.Series(y[idx]).groupby(g).max()
    ug, uy = gy.index.to_numpy(), gy.to_numpy()
    if len(ug) < k:
        return np.zeros(len(idx), int)
    f = np.empty(len(ug), int)
    for j, (_, te) in enumerate(StratifiedGroupKFold(k, shuffle=True, random_state=seed).split(ug, uy, ug)):
        f[te] = j
    return pd.Series(f, index=ug).reindex(g).to_numpy()


def inner_oof(det, X, y, grp, idx, seed, p):
    f = group_folds(grp, y, idx, K_INNER, seed + 100)
    for j in np.unique(f):
        te, tr = idx[f == j], idx[f != j]
        p[te] = fit_predict(det, X, y, tr, te, seed)


def flow_metrics(y, p):
    a = p >= TAU
    return dict(n=int(len(y)), f1=f1_score(y, a, zero_division=0), precision=precision_score(y, a, zero_division=0),
                recall=recall_score(y, a, zero_division=0), alerts=int(a.sum()), false_alerts=int((a & (y == 0)).sum()))


def save(name, p, te, fold, y, log, t0, extra=None):
    pd.DataFrame(dict(p=p, te=te, fold=fold.astype("int8"))).to_parquet(SC / f"{name}.parquet", index=False)
    m = flow_metrics(y[te], p[te]); m["sec"] = round(time.time() - t0)
    if extra: m.update(extra)
    log[name] = m
    print(f"  {name}: flow F1 {m['f1']:.4f}  P {m['precision']:.4f}  R {m['recall']:.4f}  "
          f"false alerts {m['false_alerts']:,}  ({m['sec']} s)", flush=True)


def run(ds, protos):
    d, fcols = load(ds)
    X = d[fcols].to_numpy(); d = d.drop(columns=fcols)   # keep one copy of the features in memory
    y = d.y.to_numpy().astype(int); grp = d.grp.to_numpy()
    days = d.day.astype(str).to_numpy(); atk = d.atk.astype(str).to_numpy()
    allidx = np.arange(len(d))
    print(f"{ds}: {len(d):,} flows, {y.sum():,} DoS/DDoS, {X.shape[1]} features, days {sorted(set(days))}", flush=True)
    lf = RES / f"flow_{ds}.json"
    log = json.load(open(lf)) if lf.exists() else {}
    for det in DETECTORS:
        for s in SEEDS:
            fold = group_folds(grp, y, allidx, K, s)
            for proto in protos:
                if proto != "P1" and s not in SEEDS_SHIFT:
                    continue
                if proto == "P1":
                    name = f"{ds}__P1__{det}__s{s}"
                    if (SC / f"{name}.parquet").exists(): continue
                    t0 = time.time(); p = np.full(len(d), np.nan, "float32")
                    for k in range(K):
                        te, tr = allidx[fold == k], allidx[fold != k]
                        p[te] = fit_predict(det, X, y, tr, te, s)
                    save(name, p, np.ones(len(d), bool), fold, y, log, t0)
                elif proto == "P2":
                    if len(set(days)) < 2:
                        print("  P2 needs at least two days; skipped"); continue
                    for D in sorted(set(days)):
                        name = f"{ds}__P2-{safe(D)}__{det}__s{s}"
                        if (SC / f"{name}.parquet").exists(): continue
                        t0 = time.time(); p = np.full(len(d), np.nan, "float32")
                        te_m = days == D; te, tr = allidx[te_m], allidx[~te_m]
                        if y[tr].sum() == 0: continue
                        p[te] = fit_predict(det, X, y, tr, te, s)
                        inner_oof(det, X, y, grp, tr, s, p)
                        save(name, p, te_m, fold, y, log, t0)
                elif proto == "P3":
                    for t in pd.Series(atk[y == 1]).value_counts().index:
                        name = f"{ds}__P3-{safe(t)}__{det}__s{s}"
                        if (SC / f"{name}.parquet").exists(): continue
                        t0 = time.time(); p = np.full(len(d), np.nan, "float32")
                        te_m = np.isin(grp, np.unique(grp[atk == t]))
                        te, tr = allidx[te_m], allidx[~te_m & (atk != t)]
                        if y[tr].sum() == 0: continue
                        p[te] = fit_predict(det, X, y, tr, te, s)
                        inner_oof(det, X, y, grp, tr, s, p)
                        ht = te_m & (atk == t)
                        save(name, p, te_m, fold, y, log, t0,
                             dict(held_type=t, unseen_type_recall=float((p[ht] >= TAU).mean())))
                json.dump(log, open(lf, "w"), indent=1)
    print("scores done", flush=True)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2:] or ["P1", "P2", "P3"])
