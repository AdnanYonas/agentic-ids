"""Benchmark step B1: convert every dataset day into one standard flow table.

For each (dataset, day) it writes data/bench/<dataset>__<day>.parquet with
  ts   flow start time (int64, ns)        key  destination IP (destination port if no IP column)
  y    1 = DoS/DDoS flow                  atk  attack label (BENIGN for benign; other attacks keep their name)
  dur, pps, bps, iat                      flow duration, packets/s, bytes/s, mean inter-arrival time
  f_*  all numeric CICFlowMeter features (float32), used by the flow detectors
Benign and non-DoS traffic is kept in full. DoS/DDoS flows are sampled per (day, attack label) to at most
ATTACK_CAP flows with a seeded Bernoulli draw; the rates are logged in data/bench/prep_log.json.
"Attempted" flows of the improved datasets (Attempted Category != -1) count as benign, as their authors advise.

Usage: python reproduce/bench/prepare.py [dataset ...]      (default: all datasets whose files exist)
"""
import sys, re, json, zipfile, gzip, time, glob, io
import numpy as np, pandas as pd
import pyarrow as pa, pyarrow.parquet as pq
from config import DATASETS, BENCH, ATTACK_CAP, PREP_SEED, CHUNK

ID_COLS = {"id", "flow id", "src ip", "source ip", "src port", "source port", "dst ip", "destination ip",
           "dst port", "destination port", "timestamp", "label", "attempted category", "unnamed: 0",
           "simillarhttp", "inbound"}
CANON = {"dur": ["flow duration"], "pps": ["flow packets/s", "flow pkts/s"],
         "bps": ["flow bytes/s", "flow byts/s"], "iat": ["flow iat mean"]}
TS_FORMATS = ["%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S", "%d/%m/%Y %H:%M:%S", "%d/%m/%Y %I:%M:%S %p",
              "%d/%m/%Y %H:%M", "%m/%d/%Y %H:%M:%S", "%Y/%m/%d %H:%M:%S"]


def norm(c):
    return c.strip().lower()


def open_sources(src):
    """Yield (name, binary file object) for one day source."""
    kind = src[0]
    if kind == "csv":
        yield str(src[1]), open(src[1], "rb")
    elif kind == "zip":
        zf = zipfile.ZipFile(src[1]); rx = re.compile(src[2])
        names = [n for n in zf.namelist() if rx.search(n.split("/")[-1]) and n.lower().endswith(".csv")]
        if not names:
            raise SystemExit(f"No member of {src[1]} matches {src[2]}. Members: {zf.namelist()}")
        for n in names:
            yield n, zf.open(n)
    elif kind == "glob":
        files = sorted(glob.glob(str(src[1] / src[2])))
        if not files:
            raise SystemExit(f"No files match {src[1] / src[2]}")
        for f in files:
            yield f, gzip.open(f, "rb")


def chunks(src, usecols=None):
    for name, fh in open_sources(src):
        with fh:
            rd = pd.read_csv(fh, chunksize=CHUNK, low_memory=False, skipinitialspace=True,
                             encoding_errors="replace", usecols=usecols)
            for ch in rd:
                ch.columns = [norm(c) for c in ch.columns]
                if "label" in ch:   # some original files repeat the header row inside the data
                    ch = ch[ch["label"].astype(str).str.lower() != "label"]
                yield name, ch


def is_dos(labels, rule):
    lab = labels.astype(str).str.strip()
    if rule == "non_benign":
        return (lab.str.upper() != "BENIGN").to_numpy()
    return lab.str.lower().str.contains("dos").to_numpy()


def attempted(ch):
    if "attempted category" in ch:
        return pd.to_numeric(ch["attempted category"], errors="coerce").fillna(-1).to_numpy() != -1
    return np.zeros(len(ch), bool)


def parse_ts(s, fmt_box, ampm_fix=False):
    s = s.astype(str).str.strip()
    if fmt_box.get("fmt") is None:
        best = min(TS_FORMATS, key=lambda f: pd.to_datetime(s.head(2000), format=f, errors="coerce").isna().mean())
        fmt_box["fmt"] = best
    t = pd.to_datetime(s, format=fmt_box["fmt"], errors="coerce")
    if t.isna().mean() > 0.01:   # mixed formats in one file
        t2 = pd.to_datetime(s[t.isna()], format="mixed", dayfirst="/" in fmt_box["fmt"], errors="coerce")
        t = t.copy(); t[t.isna()] = t2
    if ampm_fix:   # 12-hour clock without AM/PM (original CIC-IDS2017): 01:00-07:59 means 13:00-19:59
        t = t + pd.to_timedelta(np.where(t.dt.hour < 8, 12, 0), unit="h")
    return t.astype("datetime64[ns]").astype("int64").to_numpy()


def prepare_day(ds, day, src, rule, ampm_fix=False):
    t0 = time.time()
    # pass 1: label counts (for the sampling rates)
    counts = {}
    for _, ch in chunks(src):
        lab = ch["label"].astype(str).str.strip()
        att = attempted(ch); dos = is_dos(lab, rule) & ~att
        for l, c in lab[dos].value_counts().items():
            counts[l] = counts.get(l, 0) + int(c)
    rates = {l: min(1.0, ATTACK_CAP / c) for l, c in counts.items()}
    # pass 2: keep benign/other in full, sample DoS/DDoS flows
    rng = np.random.default_rng(PREP_SEED + sum(map(ord, ds + day)))
    out = BENCH / f"{ds}__{day}.parquet"; writer = None; feats = None; fmt = {}
    stats = dict(rows=0, kept=0, attempted_as_benign=0, labels_kept={})
    for name, ch in chunks(src):
        stats["rows"] += len(ch)
        lab = ch["label"].astype(str).str.strip()
        att = attempted(ch); dos = is_dos(lab, rule) & ~att
        r = lab.map(rates).fillna(1.0).to_numpy()
        keep = ~dos | (rng.random(len(ch)) < r)
        ch, lab, dos, att = ch[keep], lab[keep], dos[keep], att[keep]
        stats["attempted_as_benign"] += int(att.sum())
        if feats is None:
            feats = [c for c in ch.columns if c not in ID_COLS]
            canon = {k: next((c for c in v if c in ch.columns), None) for k, v in CANON.items()}
            if None in canon.values():
                raise SystemExit(f"{ds} {day}: missing canonical column {canon}")
            keycol = "dst ip" if "dst ip" in ch else ("destination ip" if "destination ip" in ch else
                                                     ("dst port" if "dst port" in ch else "destination port"))
        X = ch[feats].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
        X = X.fillna(0).clip(-3e38, 3e38).astype("float32")
        atk = np.where(att, "BENIGN", np.where(lab.str.upper() == "BENIGN", "BENIGN", lab.to_numpy()))
        df = pd.DataFrame({"ts": parse_ts(ch["timestamp"], fmt, ampm_fix), "key": ch[keycol].astype(str).str.strip().to_numpy(),
                           "y": dos.astype("int8"), "atk": atk.astype(str)})
        for k, c in canon.items():
            df[k] = X[c].to_numpy()
        for i, c in enumerate(feats):
            df[f"f_{i}"] = X[c].to_numpy()
        df = df[df.ts > 0]
        for l, c in pd.Series(df.atk).value_counts().items():
            stats["labels_kept"][l] = stats["labels_kept"].get(l, 0) + int(c)
        stats["kept"] += len(df)
        tbl = pa.Table.from_pandas(df, preserve_index=False)
        if writer is None:
            writer = pq.ParquetWriter(out, tbl.schema, compression="zstd")
        writer.write_table(tbl)
    writer.close()
    # sort by time and drop exact duplicate flows
    d = pd.read_parquet(out)
    n0 = len(d)
    h = pd.util.hash_pandas_object(d, index=False)
    d = d[~h.duplicated().to_numpy()]; del h
    d = d.sort_values("ts", kind="stable").reset_index(drop=True)
    d.to_parquet(out, compression="zstd", index=False)
    stats.update(dict(duplicates_dropped=n0 - len(d), final=len(d), dos_flows=int(d.y.sum()),
                      attack_counts_raw=counts, sampling_rates=rates, features=feats, key_column=keycol,
                      timestamp_format=fmt.get("fmt"), hours=round((d.ts.max() - d.ts.min()) / 3.6e12, 2),
                      sec=round(time.time() - t0)))
    print(f"  {ds} {day}: {stats['final']:,} flows ({stats['dos_flows']:,} DoS/DDoS), key={keycol}, "
          f"{stats['hours']} h, {stats['sec']} s", flush=True)
    return stats


if __name__ == "__main__":
    want = sys.argv[1:] or list(DATASETS)
    logf = BENCH / "prep_log.json"
    log = json.load(open(logf)) if logf.exists() else {}
    for ds in want:
        cfg = DATASETS[ds]
        if "tables_from" in cfg:
            continue
        for day, src in cfg["days"].items():
            if (BENCH / f"{ds}__{day}.parquet").exists() and f"{ds}/{day}" in log:
                print(f"  {ds} {day}: already prepared, skipped"); continue
            try:
                log[f"{ds}/{day}"] = prepare_day(ds, day, src, cfg["dos_rule"], cfg.get("ampm_fix", False))
            except (FileNotFoundError, SystemExit) as e:
                print(f"  {ds} {day}: SKIPPED ({e})"); continue
            json.dump(log, open(logf, "w"), indent=1)
    print("prepare done")
