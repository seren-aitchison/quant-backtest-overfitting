"""Compute the selection-aware statistics: the Deflated Sharpe Ratio of the
full-sample best strategy, the Probability of Backtest Overfitting (PBO via
CSCV), and a matched pure-noise control that calibrates PBO.

    python scripts/02_overfitting_stats.py [--instrument nasdaq_composite]

Outputs (results/):
  overfitting_stats.json  the scalar results
  pbo_logits.csv          per-split CSCV logits for the zoo and the noise control
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common as C  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
N_BLOCKS = 16
NOISE_SEED = 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instrument", default="nasdaq_composite")
    args = ap.parse_args()

    prices = C.load_prices(ROOT / "data" / f"{args.instrument}.csv")
    ret = C.daily_returns(prices)
    zoo = C.build_zoo(prices)
    mat = C.returns_matrix(zoo, ret).dropna()
    M = mat.values
    T, N = M.shape
    full_sr = C.sharpe_columns(M)
    best = int(np.argmax(full_sr))

    # Deflated Sharpe Ratio of the full-sample best
    dsr = C.deflated_sharpe_ratio(M[:, best], n_trials=N,
                                  sharpe_std_ann=full_sr.std())

    # PBO via CSCV on the real zoo
    pbo = C.pbo_cscv(M, n_blocks=N_BLOCKS)

    # Matched pure-noise control: same shape, same per-column vol, zero signal.
    rng = np.random.RandomState(NOISE_SEED)
    col_sd = np.nanstd(M, axis=0, ddof=1)
    noise = rng.normal(0.0, 1.0, size=(T, N)) * col_sd
    pbo_noise = C.pbo_cscv(noise, n_blocks=N_BLOCKS)

    stats = dict(
        instrument=args.instrument, T=T, N=N, n_blocks=N_BLOCKS,
        best_full_name=mat.columns[best], best_full_sharpe=float(full_sr[best]),
        sharpe_std_across_trials=float(full_sr.std()),
        deflated_sr=float(dsr["deflated_sr"]),
        benchmark_sharpe=float(dsr["benchmark_sharpe_ann"]),
        best_skew=float(dsr["skew"]), best_kurtosis=float(dsr["kurtosis"]),
        pbo=float(pbo.pbo), pbo_median_logit=float(np.median(pbo.logits)),
        pbo_noise=float(pbo_noise.pbo),
        pbo_noise_median_logit=float(np.median(pbo_noise.logits)),
        n_splits=pbo.n_splits,
    )
    RES.mkdir(exist_ok=True)
    (RES / "overfitting_stats.json").write_text(json.dumps(stats, indent=2))

    nmax = max(len(pbo.logits), len(pbo_noise.logits))

    def pad(a):
        out = np.full(nmax, np.nan); out[:len(a)] = a; return out
    pd.DataFrame({"zoo_logit": pad(pbo.logits),
                  "noise_logit": pad(pbo_noise.logits)}).to_csv(
        RES / "pbo_logits.csv", index=False)

    print(f"Deflated SR of best ({stats['best_full_name']}): "
          f"{stats['deflated_sr']:.3f}  "
          f"(obs {stats['best_full_sharpe']:.3f} vs selection benchmark "
          f"{stats['benchmark_sharpe']:.3f})")
    print(f"PBO (zoo)   = {stats['pbo']:.3f}")
    print(f"PBO (noise) = {stats['pbo_noise']:.3f}   (control; should be ~0.5)")
    print(f"wrote overfitting_stats.json + pbo_logits.csv")


if __name__ == "__main__":
    main()
