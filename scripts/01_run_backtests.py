"""Run every strategy in the zoo on the committed price series under four
evaluation protocols, and write the per-strategy and protocol-level results.

    python scripts/01_run_backtests.py [--instrument nasdaq_composite]

Outputs (results/):
  strategy_sharpes.csv   name, full / in-sample / out-of-sample Sharpe
  protocol_summary.csv   protocol, sharpe, extra, note
  walkforward_equity.csv date, strategy_cumret, buyhold_cumret
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common as C  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"

WF_TRAIN, WF_TEST = 252 * 5, 252  # 5y trailing train, 1y out-of-sample, rolling


def walk_forward(M, idx, train=WF_TRAIN, test=WF_TEST):
    T, N = M.shape
    wf = np.full(T, np.nan)
    start = train
    while start < T:
        end = min(start + test, T)
        pick = int(np.argmax(C.sharpe_columns(M[start - train:start])))
        wf[start:end] = M[start:end, pick]
        start = end
    return pd.Series(wf, index=idx).dropna()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instrument", default="nasdaq_composite")
    args = ap.parse_args()
    RES.mkdir(exist_ok=True)

    prices = C.load_prices(ROOT / "data" / f"{args.instrument}.csv")
    ret = C.daily_returns(prices)
    zoo = C.build_zoo(prices)
    mat = C.returns_matrix(zoo, ret).dropna()
    M, names, idx = mat.values, list(mat.columns), mat.index
    T, N = M.shape
    print(f"instrument={args.instrument}  {idx[0].date()}..{idx[-1].date()}  "
          f"T={T} days  N={N} strategies  cost={C.DEFAULT_COST}")

    # per-strategy Sharpes: full sample, and a single chronological holdout
    half = T // 2
    full_sr = C.sharpe_columns(M)
    is_sr = C.sharpe_columns(M[:half])
    oos_sr = C.sharpe_columns(M[half:])
    per = pd.DataFrame({"name": names, "full_sharpe": full_sr,
                        "is_sharpe": is_sr, "oos_sharpe": oos_sr})
    per.sort_values("full_sharpe", ascending=False).to_csv(
        RES / "strategy_sharpes.csv", index=False)

    best_full = int(np.argmax(full_sr))
    best_is = int(np.argmax(is_sr))
    is_oos_corr = float(np.corrcoef(is_sr, oos_sr)[0, 1])

    # buy & hold benchmarks
    bh_full = C.sharpe(ret.reindex(idx))
    bh_second = C.sharpe(ret.reindex(idx[half:]))

    # walk-forward (honest protocol) and its matched buy & hold
    wf = walk_forward(M, idx)
    wf_sr = C.sharpe(wf)
    bh_wf = C.sharpe(ret.reindex(wf.index))

    summary = pd.DataFrame([
        ("naive_best_in_sample", is_sr[best_is], names[best_is],
         "best of N, optimised on the first half"),
        ("same_choice_out_of_sample", oos_sr[best_is], names[best_is],
         "that same strategy on the unseen second half"),
        ("buy_and_hold_full", bh_full, args.instrument,
         "hold the index over the whole window"),
        ("buy_and_hold_second_half", bh_second, args.instrument,
         "hold the index over the out-of-sample half"),
        ("walk_forward", wf_sr, "rolling 5y-train / 1y-test",
         "re-select the best strategy each year, hold it out-of-sample"),
        ("buy_and_hold_walk_forward_window", bh_wf, args.instrument,
         "hold the index over the walk-forward window"),
    ], columns=["protocol", "sharpe", "detail", "note"])
    summary.to_csv(RES / "protocol_summary.csv", index=False)

    # walk-forward equity vs buy & hold (for the figure)
    eq = pd.DataFrame({
        "date": wf.index,
        "strategy_cumret": (1 + wf).cumprod().values,
        "buyhold_cumret": (1 + ret.reindex(wf.index)).cumprod().values,
    })
    eq.to_csv(RES / "walkforward_equity.csv", index=False)

    # a tiny header file the stats step + tests read for the key scalars
    pd.DataFrame([dict(
        instrument=args.instrument, T=T, N=N, cost=C.DEFAULT_COST,
        best_full_name=names[best_full], best_full_sharpe=full_sr[best_full],
        best_is_name=names[best_is], best_is_sharpe=is_sr[best_is],
        best_is_oos_sharpe=oos_sr[best_is], is_oos_corr=is_oos_corr,
        buyhold_full=bh_full, walk_forward=wf_sr, buyhold_wf=bh_wf,
    )]).to_csv(RES / "headline.csv", index=False)

    print(f"best in-sample: {names[best_is]}  IS={is_sr[best_is]:.3f} "
          f"-> OOS={oos_sr[best_is]:.3f}")
    print(f"corr(IS,OOS) over {N} strategies = {is_oos_corr:.3f}")
    print(f"walk-forward Sharpe={wf_sr:.3f}  vs buy&hold={bh_wf:.3f}")
    print(f"wrote 4 result files to {RES.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
