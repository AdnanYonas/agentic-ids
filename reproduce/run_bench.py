"""Runs the incident-triage benchmark step by step on your own machine.
Usage (from the agentic-ids folder, with the env activated):
    python reproduce\\run_bench.py b1   prepare CIC-IDS2017 (corrected and original releases) and CSE-CIC-IDS2018 (4 DoS/DDoS days)
    python reproduce\\run_bench.py b2   sample CIC-DDoS2019 from its two zips and prepare it
    python reproduce\\run_bench.py b3   flow scores, CIC-IDS2017 (corrected)
    python reproduce\\run_bench.py b4   flow scores, CIC-DDoS2019
    python reproduce\\run_bench.py b5   flow scores, CSE-CIC-IDS2018
    python reproduce\\run_bench.py b6   flow scores, CIC-IDS2017 (original release, label-correction comparison)
    python reproduce\\run_bench.py b7   incident candidates, all triage methods, all protocols, cross-dataset, report
    python reproduce\\run_bench.py b8   coverage, end-to-end metrics, statistics, tables and figures of the paper
Every step can be stopped and started again: finished parts are skipped.
Each step writes a log to reproduce\\logs\\ and results to results_bench\\.
"""
import subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent; B = HERE / "bench"; LOGS = HERE / "logs"; LOGS.mkdir(exist_ok=True)
ROOT = HERE.parent
STEPS = {
    "b1": [(B, ["prepare.py", "CICIDS2017", "CICIDS2017orig", "CSECICIDS2018orig"])],
    "b2": [(HERE, ["sample_cicddos2019.py", str(ROOT / "data" / "raw" / "CICDDoS2019")]), (B, ["prepare.py", "CICDDoS2019"])],
    "b3": [(B, ["scores.py", "CICIDS2017"])],
    "b4": [(B, ["scores.py", "CICDDoS2019"])],
    "b5": [(B, ["scores.py", "CSECICIDS2018orig"])],
    "b6": [(B, ["scores.py", "CICIDS2017orig"])],
    "b7": [(B, ["incidents.py", "CICIDS2017"]), (B, ["incidents.py", "CICDDoS2019"]), (B, ["incidents.py", "CSECICIDS2018orig"]),
           (B, ["incidents.py", "CICIDS2017orig"]), (B, ["incidents.py", "cross"]), (B, ["report.py"])],
    "b8": [(B, ["coverage.py"]), (B / "analysis", ["run_analysis.py"])],
}
step = sys.argv[1] if len(sys.argv) > 1 else ""
if step not in STEPS:
    print(__doc__); sys.exit(1)
for cwd, cmd in STEPS[step]:
    name = "bench_" + "_".join(c.replace(".py", "") for c in cmd if not c.startswith(str(ROOT))); t0 = time.time()
    print(f"\n=== {step}: {' '.join(cmd)}  (log: reproduce\\logs\\{name}.log)", flush=True)
    with open(LOGS / f"{name}.log", "w", encoding="utf-8") as log:
        p = subprocess.Popen([sys.executable, "-u"] + cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, encoding="utf-8", errors="replace")
        for line in p.stdout:
            print(line, end=""); log.write(line)
        p.wait()
    print(f"=== finished in {(time.time()-t0)/60:.1f} min, exit code {p.returncode}", flush=True)
    if p.returncode != 0:
        print("STOPPED: this step failed. Send Claude the log file above."); sys.exit(p.returncode)
nxt = {"b1": "b2", "b2": "b3", "b3": "b4", "b4": "b5", "b5": "b6", "b6": "b7", "b7": "b8"}.get(step)
print(f"\nDone. Next: python reproduce\\run_bench.py {nxt}" if nxt else "\nBENCHMARK DONE. Tell Claude.")
