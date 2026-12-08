"""Benchmark configuration: datasets, days, labelling rules and run settings.

All paths are relative to the agentic-ids folder. Edit only this file if a dataset sits elsewhere.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
BENCH = ROOT / "data" / "bench"          # prepared flow tables (parquet)
RES = ROOT / "results_bench"             # all benchmark results
BENCH.mkdir(parents=True, exist_ok=True)
RES.mkdir(parents=True, exist_ok=True)

# Every day is one source file. A source is either ("zip", zip path, member regex) or ("csv", path).
# "dos_rule": "dos_in_label" -> a flow is DoS/DDoS if its label contains "dos" (CIC-IDS2017, CSE-CIC-IDS2018);
#             "non_benign"   -> every non-benign flow is DDoS (CIC-DDoS2019).
DATASETS = {
    "CICIDS2017": dict(
        dos_rule="dos_in_label",
        days={
            "wed": ("zip", RAW / "CICIDS2017_improved" / "CICIDS2017_improved.zip", r"^wednesday\.csv$"),
            "fri": ("zip", RAW / "CICIDS2017_improved" / "CICIDS2017_improved.zip", r"^friday\.csv$"),
        }),
    "CICIDS2017orig": dict(  # original release (GeneratedLabelledFlows / TrafficLabelling), for the label-correction
        dos_rule="dos_in_label",   # comparison with the corrected CICIDS2017 tables. Timestamps have minute resolution and
        ampm_fix=True,             # a 12-hour clock without AM/PM: hours before 08:00 are afternoon hours (+12 h).
        days={
            "wed": ("zip", RAW / "CICIDS2017_original" / "GeneratedLabelledFlows.zip", r"^Wednesday.*\.csv$"),
            "fri": ("zip", RAW / "CICIDS2017_original" / "GeneratedLabelledFlows.zip", r"^Friday.*\.csv$"),
        }),
    "CSECICIDS2018": dict(   # improved version (Liu et al., 2022); member names are set after listing the zip
        dos_rule="dos_in_label",
        days={
            "15-02": ("zip", RAW / "CSECICIDS2018_improved" / "CSECICIDS2018_improved.zip", r"(?i)15-02|thursday-15"),
            "16-02": ("zip", RAW / "CSECICIDS2018_improved" / "CSECICIDS2018_improved.zip", r"(?i)16-02|friday-16"),
            "20-02": ("zip", RAW / "CSECICIDS2018_improved" / "CSECICIDS2018_improved.zip", r"(?i)20-02|tuesday-20"),
            "21-02": ("zip", RAW / "CSECICIDS2018_improved" / "CSECICIDS2018_improved.zip", r"(?i)21-02|wednesday-21"),
        }),
    "CICDDoS2019": dict(     # sampled working files built by reproduce/sample_cicddos2019.py
        dos_rule="non_benign",
        days={
            "01-12": ("glob", RAW / "CICDDoS2019_sampled", "01-12_*.csv.gz"),
            "03-11": ("glob", RAW / "CICDDoS2019_sampled", "03-11_*.csv.gz"),
        }),
    "CSECICIDS2018orig": dict(  # original release (AWS); 15-02 and 16-02 are used only if downloaded
        dos_rule="dos_in_label",
        days={
            "15-02": ("csv", RAW / "CSECICIDS2018" / "Thursday-15-02-2018_TrafficForML_CICFlowMeter.csv"),
            "16-02": ("csv", RAW / "CSECICIDS2018" / "Friday-16-02-2018_TrafficForML_CICFlowMeter.csv"),
            "20-02": ("csv", RAW / "CSECICIDS2018" / "Thuesday-20-02-2018_TrafficForML_CICFlowMeter.csv"),
            "21-02": ("csv", RAW / "CSECICIDS2018" / "Wednesday-21-02-2018_TrafficForML_CICFlowMeter.csv"),
        }),
}
MAIN = ["CICIDS2017", "CSECICIDS2018orig", "CICDDoS2019"]   # corrected 2018 release (9.7 GB) not used

ATTACK_CAP = 60_000          # max DoS/DDoS flows kept per (day, attack label); benign and other traffic kept in full
PREP_SEED = 2026
CHUNK = 400_000

# flow detectors
TRAIN_CAP = 2_000_000        # max training rows per detector fit (all DoS/DDoS rows kept, benign subsampled)
K = 5                        # window-grouped folds
GROUP_SECONDS = 60           # CV groups: 60-s time windows, so no window is split between train and test
SEEDS = [0, 1, 2, 3, 4]
SEEDS_SHIFT = [0, 1, 2]      # seeds for the shift protocols (new day, unseen type)
K_INNER = 3                  # inner folds that give out-of-sample scores to the training part of a shift protocol
TAU = 0.5                    # alert threshold on the flow probability

# incidents
W_MAIN = 60
W_SENS = [10, 30, 60, 120, 300]
CRIT = 0.95
