# A backtest number is meaningless without its protocol

**The same strategy family, measured on 55 years of real Nasdaq data, scores a
Sharpe of 2.44, 0.02, or 0.87 — depending only on how you evaluate it.** This
repo builds a zoo of 86 textbook trading rules and runs them through four
evaluation protocols and two selection-aware statistics, to separate a real
edge from a story the backtest is telling you. It is the finance sibling of
this portfolio's recurring theme: *the measurement protocol, not the model,
decides how much of a result is real.*

> **Data provenance: Real.** Daily closing levels from FRED (Federal Reserve
> Economic Data): Nasdaq Composite 1971–2026 (14,081 trading days), plus S&P 500,
> Dow and VIX. The Nasdaq Composite is used as the hero series because FRED
> carries its full 55-year history. See **Caveats** — it is a price index
> (ex-dividend), not a tradable total-return series, so the *levels* are a
> methodology testbed, not an investment claim. The *lesson* about evaluation
> protocol is what transfers.

## The setup

- **86 strategies.** Moving-average crossovers, time-series momentum, z-score
  mean-reversion, Donchian breakouts and RSI rules — each over a grid of
  parameters, in long/flat and long/short variants. *The grid itself is the
  multiple-testing problem.*
- **No look-ahead.** Positions are decided at the close of day *t* and earn the
  *t → t+1* return (one-day lag), **net of a 2 bps cost on turnover**.
- **Four protocols + two statistics**, below.

## Headline result

| How you evaluate the same strategy family | Annualised Sharpe | Verdict |
|---|---:|---|
| Optimise once, read the **in-sample** number (first half) | **2.44** | looks incredible |
| That **same choice, out-of-sample** (second half) | **0.02** | the edge was a mirage |
| **Buy & hold** the index (benchmark) | 0.58 | the bar to beat |
| **Walk-forward** — re-select the best rule each year, hold it out-of-sample | **0.87** | a modest *real* edge survives |
| **Deflated Sharpe Ratio** of the full-sample best (1.03) | *prob 0.02* | not significant: below the **1.33** expected from luck across 86 trials |
| **Probability of Backtest Overfitting** (CSCV, 12,870 splits) | **0.01** | low — *and the noise control proves why* |

![Selection buys nothing](figures/is_vs_oos_scatter.png)
![One family, four protocols](figures/protocol_bars.png)

## What this shows

- **Optimise-once is a mirage.** The best rule on 1971–1998 posts a Sharpe of
  2.44 by sitting in cash through every drawdown *of that particular sample*;
  the identical rule scores 0.02 over the next 27 years. Across all 86
  strategies, in-sample Sharpe and out-of-sample Sharpe are **uncorrelated
  (r = 0.07)** — picking the best backtest buys you nothing.
- **Selection inflates the winner.** With 86 tries, the *expected* maximum
  Sharpe under the null (no edge) is **1.33**. The observed best is **1.03** —
  *below* that bar — so the **Deflated Sharpe Ratio is 0.02**: the headline
  backtest is statistically indistinguishable from the luckiest of 86 coin
  flips (and the returns are fat-tailed, kurtosis ≈ 35, which deflates it
  further).

![Best Sharpe vs the selection benchmark](figures/sharpe_distribution.png)

- **The crown jewel — PBO, and why it needs a control.** The Probability of
  Backtest Overfitting via CSCV (Combinatorially Symmetric Cross-Validation)
  is **0.01** on the real zoo — which *looks* like "not overfit." The claim is
  only trustworthy because the **matched pure-noise control** (same shape, same
  volatilities, zero signal) returns **PBO ≈ 0.56**, right at the 0.5 a
  no-edge world must give. So the low PBO is real: a **persistent, modest
  trend-following edge** exists in the Nasdaq that adaptive methods capture —
  exactly what the walk-forward number (0.87 > 0.58) shows.

![PBO: zoo vs noise control](figures/pbo_logits.png)
![Walk-forward vs buy & hold](figures/walkforward_equity.png)

- **The synthesis.** The four protocols only *look* contradictory. Read
  together they say something precise: **there is a small real edge, but a
  single in-sample optimisation cannot find it** — it locks onto a
  regime-specific rule and overstates it by 100×. You need walk-forward to
  harvest the edge, the Deflated Sharpe to discount selection, and PBO *with a
  noise control* to know the difference. The discipline is the alpha.

## Reproduce

```
pip install -r requirements.txt
python scripts/run_all.py     # backtests -> overfitting stats -> figures
pytest -q                     # 7 claim tests against results/
```

Everything runs offline from the committed `data/`. To refresh the raw series
from FRED, run `python scripts/00_fetch_fred.py` (provenance step). CI
reproduces the full study and runs the claim tests on every push.

## Caveats (read these)

- **Price index, not total return.** The Nasdaq Composite excludes dividends
  and is not directly tradable; a flat position is assumed to earn **zero**, not
  a cash rate. Both choices are standard for a methodology study and do not
  affect the protocol lesson, but they mean the *levels* are not an investable
  P&L.
- **Daily close only**, one instrument, textbook rules, a single flat 2 bps
  cost. This is a study of *evaluation*, not a trading system — the strategies
  are deliberately generic so that any surviving edge is attributable to
  protocol, not secret sauce.
- **One chronological holdout** (the 50/50 split) and one walk-forward schedule
  (5y train / 1y test). The qualitative ordering is robust to these; the exact
  Sharpes are not invariant to them.

## Files

- `common.py` — backtest engine, the strategy zoo, Sharpe, **Deflated Sharpe**, **PBO/CSCV**.
- `scripts/00_fetch_fred.py` — provenance: download the series from FRED.
- `scripts/01_run_backtests.py` — the four protocols → `results/`.
- `scripts/02_overfitting_stats.py` — Deflated Sharpe + PBO + noise control.
- `scripts/03_plot.py` — the five figures.
- `data/` — committed FRED series + `_manifest.csv`.
- `tests/test_claims.py` — range-based tests locking each headline claim.

## References

- Bailey & López de Prado (2014), *The Deflated Sharpe Ratio*, J. Portfolio Mgmt.
- Bailey, Borwein, López de Prado & Zhu (2015), *The Probability of Backtest
  Overfitting*, J. Computational Finance (CSCV).
- Moskowitz, Ooi & Pedersen (2012), *Time Series Momentum*, J. Financial Economics.

## Licence

MIT — see [LICENSE](LICENSE).
