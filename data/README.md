# Data

The datasets are not redistributed here. Download them from the Canadian Institute for Cybersecurity and place them as follows.

## CIC-IDS2017

Download the machine-learning CSV release (MachineLearningCSV.zip) from https://www.unb.ca/cic/datasets/ids-2017.html and copy one file:

```
data/raw/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv
```

## CIC-DDoS2019

Download `CSV-01-12.zip` and `CSV-03-11.zip` from https://www.unb.ca/cic/datasets/ddos-2019.html. Then build the sampled working files. The sampling keeps every benign flow and a seeded sample of attack flows (about 60,000 per attack file):

```
python reproduce/sample_cicddos2019.py <folder containing the two zips>
```

This writes 18 files to `data/raw/CICDDoS2019_sampled/` and a `sampling_log.json` with the per-file sampling rates. The log from the paper's run is included in this repository. Step 2 of `reproduce/run_all.py` then builds `data/ddos2019/all_sampled.pkl`, with 1,262,828 flows.

## Benchmark v2.0 (incident-level triage)

Place the files as follows (paths are set in `reproduce/bench/config.py`):

| Dataset | Source | Files |
|---|---|---|
| CIC-IDS2017, corrected (Liu et al., 2022) | https://intrusion-detection.distrinet-research.be/CNS2022/Dataset_Download.html | `data/raw/CICIDS2017_improved/CICIDS2017_improved.zip` |
| CIC-IDS2017, original | https://www.unb.ca/cic/datasets/ids-2017.html (`GeneratedLabelledFlows.zip`) | `data/raw/CICIDS2017_original/GeneratedLabelledFlows.zip` |
| CSE-CIC-IDS2018, original | AWS: `aws s3 cp --no-sign-request --region ca-central-1 "s3://cse-cic-ids2018/Processed Traffic Data for ML Algorithms/<file>" .` | `data/raw/CSECICIDS2018/` with `Thursday-15-02-2018_…`, `Friday-16-02-2018_…`, `Thuesday-20-02-2018_…` and `Wednesday-21-02-2018_TrafficForML_CICFlowMeter.csv` |
| CIC-DDoS2019 | https://www.unb.ca/cic/datasets/ddos-2019.html | `data/raw/CICDDoS2019/CSV-01-12.zip` and `CSV-03-11.zip` (step b2 samples them into `data/raw/CICDDoS2019_sampled/`) |

The zips are read directly; there is no need to unpack them.
