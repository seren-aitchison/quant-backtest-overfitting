"""Reproduce the whole study from the committed data.

    python scripts/run_all.py

Runs the backtests, the overfitting statistics, and the figures in order.
(The provenance step scripts/00_fetch_fred.py is NOT run here; its outputs are
committed so everything below reproduces offline.)
"""
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for step in ("01_run_backtests.py", "02_overfitting_stats.py", "03_plot.py"):
    print(f"\n=== {step} ===", flush=True)
    sys.argv = [step]
    runpy.run_path(str(HERE / step), run_name="__main__")
