"""Backtest engine and overfitting statistics.

All strategies are rule-based long/flat (optionally long/short) positions on a
single daily price series. Positions are decided from information available at
the close of day t and earned on the return from t to t+1 (one-day lag, so
there is no look-ahead), minus a linear transaction cost on turnover.

The three honest-evaluation tools:
  * annualised Sharpe ratio (net of costs),
  * the Deflated Sharpe Ratio (Bailey & Lopez de Prado 2014), which asks
    whether the *best of N tried* Sharpes beats what selection alone would
    produce, correcting for trials, track length, skew and kurtosis,
  * the Probability of Backtest Overfitting via CSCV (Bailey, Borwein,
    Lopez de Prado & Zhu 2015): across many symmetric train/test time splits,
    how often the in-sample best strategy lands below the median out-of-sample.
"""
from __future__ import annotations
import itertools
import math
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.stats import norm

TRADING_DAYS = 252
DEFAULT_COST = 0.0002  # per unit turnover (|Delta position|); ~2 bps per side


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
def load_prices(path) -> pd.Series:
    df = pd.read_csv(path, parse_dates=["date"]).dropna()
    return df.set_index("date")["close"].astype(float).sort_index()


def daily_returns(prices: pd.Series) -> pd.Series:
    return prices.pct_change().dropna()


# --------------------------------------------------------------------------- #
# strategy zoo  -- each returns a position series in {0,1} or {-1,1}
# --------------------------------------------------------------------------- #
def _lag(pos: pd.Series) -> pd.Series:
    """Decide at close t, trade the t->t+1 return: shift positions by one day."""
    return pos.shift(1).fillna(0.0)


def ma_cross(prices, fast, slow, allow_short):
    sf, ss = prices.rolling(fast).mean(), prices.rolling(slow).mean()
    raw = np.where(sf > ss, 1.0, -1.0 if allow_short else 0.0)
    return _lag(pd.Series(raw, index=prices.index))


def ts_momentum(prices, lookback, allow_short):
    mom = prices.pct_change(lookback)
    raw = np.where(mom > 0, 1.0, -1.0 if allow_short else 0.0)
    return _lag(pd.Series(raw, index=prices.index))


def zscore_meanrev(prices, window, k, allow_short):
    m = prices.rolling(window).mean()
    s = prices.rolling(window).std()
    z = (prices - m) / s
    # buy when oversold (z < -k); optionally short when overbought (z > k)
    raw = np.where(z < -k, 1.0, np.where((z > k) & allow_short, -1.0, 0.0))
    return _lag(pd.Series(raw, index=prices.index))


def donchian_breakout(prices, window, allow_short):
    hi = prices.rolling(window).max()
    lo = prices.rolling(window).min()
    raw = np.where(prices >= hi, 1.0, np.where((prices <= lo) & allow_short, -1.0, 0.0))
    return _lag(pd.Series(raw, index=prices.index))


def _rsi(prices, window):
    d = prices.diff()
    up = d.clip(lower=0).rolling(window).mean()
    dn = (-d.clip(upper=0)).rolling(window).mean()
    rs = up / dn.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def rsi_strategy(prices, window, low, allow_short):
    r = _rsi(prices, window)
    raw = np.where(r < low, 1.0, np.where((r > (100 - low)) & allow_short, -1.0, 0.0))
    return _lag(pd.Series(raw, index=prices.index))


def build_zoo(prices: pd.Series) -> dict[str, pd.Series]:
    """A grid of textbook technical strategies. The grid itself *is* the
    multiple-testing problem the study is about."""
    zoo: dict[str, pd.Series] = {}
    for allow_short in (False, True):
        tag = "LS" if allow_short else "L"
        for fast in (5, 10, 20, 50):
            for slow in (50, 100, 150, 200):
                if fast < slow:
                    zoo[f"MAcross_{fast}_{slow}_{tag}"] = ma_cross(prices, fast, slow, allow_short)
        for lb in (20, 40, 60, 120, 180, 252):
            zoo[f"TSmom_{lb}_{tag}"] = ts_momentum(prices, lb, allow_short)
        for w in (10, 20, 40):
            for k in (0.5, 1.0, 1.5, 2.0):
                zoo[f"MeanRev_{w}_{k}_{tag}"] = zscore_meanrev(prices, w, k, allow_short)
        for w in (20, 50, 100, 200):
            zoo[f"Donchian_{w}_{tag}"] = donchian_breakout(prices, w, allow_short)
        for w in (14, 30):
            for low in (20, 30, 40):
                zoo[f"RSI_{w}_{low}_{tag}"] = rsi_strategy(prices, w, low, allow_short)
    return zoo


# --------------------------------------------------------------------------- #
# backtest
# --------------------------------------------------------------------------- #
def strategy_returns(position: pd.Series, asset_ret: pd.Series,
                     cost: float = DEFAULT_COST) -> pd.Series:
    """Net daily return of holding `position` in an asset with returns
    `asset_ret`, charging `cost` per unit of turnover."""
    pos = position.reindex(asset_ret.index).fillna(0.0)
    turnover = pos.diff().abs().fillna(pos.abs())
    return pos * asset_ret - cost * turnover


def returns_matrix(zoo: dict[str, pd.Series], asset_ret: pd.Series,
                   cost: float = DEFAULT_COST) -> pd.DataFrame:
    return pd.DataFrame({name: strategy_returns(pos, asset_ret, cost)
                         for name, pos in zoo.items()}).dropna(how="all")


def sharpe(returns, periods: int = TRADING_DAYS) -> float:
    r = np.asarray(returns, float)
    r = r[~np.isnan(r)]
    sd = r.std(ddof=1)
    if sd == 0 or len(r) < 2:
        return 0.0
    return r.mean() / sd * math.sqrt(periods)


def sharpe_columns(mat: np.ndarray, periods: int = TRADING_DAYS) -> np.ndarray:
    """Annualised Sharpe of every column of a (T, N) return matrix."""
    mu = np.nanmean(mat, axis=0)
    sd = np.nanstd(mat, axis=0, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(sd > 0, mu / sd * math.sqrt(periods), 0.0)
    return out


# --------------------------------------------------------------------------- #
# Deflated Sharpe Ratio
# --------------------------------------------------------------------------- #
def expected_max_sharpe(n_trials: int, sharpe_std: float,
                        periods: int = TRADING_DAYS) -> float:
    """Expected maximum *annualised* Sharpe under the null that all strategies
    have true Sharpe 0, given `n_trials` and the cross-trial Sharpe dispersion
    (both annualised)."""
    if n_trials < 2 or sharpe_std <= 0:
        return 0.0
    gamma = 0.5772156649015329  # Euler-Mascheroni
    z1 = norm.ppf(1 - 1.0 / n_trials)
    z2 = norm.ppf(1 - 1.0 / (n_trials * math.e))
    return sharpe_std * ((1 - gamma) * z1 + gamma * z2)


def deflated_sharpe_ratio(best_returns, n_trials: int, sharpe_std_ann: float,
                          periods: int = TRADING_DAYS) -> dict:
    """Probability that the best strategy's true Sharpe exceeds the benchmark
    Sharpe that selection alone would produce (expected max under the null).
    Uses the observed skew/kurtosis of the best strategy's returns."""
    r = np.asarray(best_returns, float)
    r = r[~np.isnan(r)]
    T = len(r)
    sr_ann = sharpe(r, periods)
    sr = sr_ann / math.sqrt(periods)                 # per-period
    sr0_ann = expected_max_sharpe(n_trials, sharpe_std_ann, periods)
    sr0 = sr0_ann / math.sqrt(periods)
    # sk/ ku of returns
    mu, sd = r.mean(), r.std(ddof=1)
    skew = ((r - mu) ** 3).mean() / sd ** 3
    kurt = ((r - mu) ** 4).mean() / sd ** 4          # non-excess
    denom = math.sqrt(max(1e-12, 1 - skew * sr + (kurt - 1) / 4 * sr ** 2))
    dsr = norm.cdf((sr - sr0) * math.sqrt(T - 1) / denom)
    return dict(sharpe_ann=sr_ann, benchmark_sharpe_ann=sr0_ann,
                deflated_sr=dsr, n_trials=n_trials, T=T, skew=skew, kurtosis=kurt)


# --------------------------------------------------------------------------- #
# Probability of Backtest Overfitting (CSCV)
# --------------------------------------------------------------------------- #
@dataclass
class PBOResult:
    pbo: float
    logits: np.ndarray
    n_splits: int
    n_blocks: int


def pbo_cscv(mat: np.ndarray, n_blocks: int = 16,
             periods: int = TRADING_DAYS) -> PBOResult:
    """Combinatorially Symmetric Cross-Validation.

    Split the (T, N) matrix into `n_blocks` equal time blocks. For every way of
    choosing half the blocks as in-sample (the other half out-of-sample):
      pick the strategy with the best IS Sharpe, find its *rank* among all
      strategies' OOS Sharpes -> relative rank w in (0,1) -> logit ln(w/(1-w)).
    PBO = fraction of splits whose IS-best strategy is below the OOS median
    (logit <= 0). Precomputed per-block sums make each split O(N)."""
    T, N = mat.shape
    S = n_blocks
    cut = (T // S) * S
    blocks = mat[:cut].reshape(S, T // S, N)          # (S, Tb, N)
    # per-block sufficient statistics
    bsum = np.nansum(blocks, axis=1)                  # (S, N)
    bsq = np.nansum(blocks ** 2, axis=1)              # (S, N)
    bcnt = np.sum(~np.isnan(blocks), axis=1)          # (S, N)

    def group_sharpe(idx):
        s = bsum[idx].sum(0); q = bsq[idx].sum(0); c = bcnt[idx].sum(0)
        c = np.where(c < 2, np.nan, c)
        mu = s / c
        var = (q - c * mu ** 2) / (c - 1)
        sd = np.sqrt(np.clip(var, 0, None))
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(sd > 0, mu / sd * math.sqrt(periods), -np.inf)

    all_idx = range(S)
    logits = []
    for train in itertools.combinations(all_idx, S // 2):
        train = list(train)
        test = [b for b in all_idx if b not in train]
        is_sr = group_sharpe(train)
        oos_sr = group_sharpe(test)
        n_star = int(np.argmax(is_sr))
        # relative rank of the IS-best among OOS Sharpes
        rank = (np.sum(oos_sr < oos_sr[n_star]) + 1) / (N + 1)
        rank = min(max(rank, 1e-6), 1 - 1e-6)
        logits.append(math.log(rank / (1 - rank)))
    logits = np.array(logits)
    pbo = float(np.mean(logits <= 0))
    return PBOResult(pbo=pbo, logits=logits, n_splits=len(logits), n_blocks=S)
