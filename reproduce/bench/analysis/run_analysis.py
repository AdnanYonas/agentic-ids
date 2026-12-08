"""Benchmark step B5: end-to-end metrics, statistics, tables and figures from results_bench/.
Writes everything to results_bench/analysis/. Usage: python reproduce/bench/analysis/run_analysis.py"""
import runpy, pathlib
here = pathlib.Path(__file__).resolve().parent
for s in ["e2e.py", "stats.py", "extra.py", "figs.py", "tables.py"]:
    print(f"== {s}", flush=True); runpy.run_path(str(here / s), run_name="__main__")
print("analysis done: results_bench/analysis/")
