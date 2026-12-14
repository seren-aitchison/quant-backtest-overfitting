"""Claim tests. Each locks one README sentence to the committed results.

The pipeline is deterministic (the only randomness is the noise control, under a
fixed seed), so these run against results/ regenerated in CI. Thresholds are
inequalities with headroom for BLAS-level float differences across platforms.
"""
import json
from pathlib import Path
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


@pytest.fixture(scope="module")
def head():
    return pd.read_csv(RES / "headline.csv").iloc[0]


@pytest.fixture(scope="module")
def stats():
    return json.loads((RES / "overfitting_stats.json").read_text())


# 1. the in-sample optimisation looks spectacular...
def test_in_sample_best_looks_great(head):
    assert head.best_is_sharpe > 1.5


# 2. ...and collapses out of sample
def test_same_choice_collapses_out_of_sample(head):
    assert head.best_is_oos_sharpe < 0.4
    assert head.best_is_oos_sharpe < head.best_is_sharpe - 1.0


# 3. in-sample Sharpe does not predict out-of-sample Sharpe
def test_is_oos_correlation_near_zero(head):
    assert abs(head.is_oos_corr) < 0.35


# 4. the full-sample best is below the selection benchmark -> Deflated SR tiny
def test_deflated_sharpe_not_significant(stats):
    assert stats["deflated_sr"] < 0.2
    assert stats["benchmark_sharpe"] > stats["best_full_sharpe"]


# 5. PBO on the real zoo is low, but ONLY because the noise control proves the
#    test is calibrated (noise sits at ~0.5): a persistent edge really exists.
def test_pbo_low_and_noise_control_calibrated(stats):
    assert stats["pbo"] < 0.2
    assert 0.40 <= stats["pbo_noise"] <= 0.65


# 6. the honest protocol (walk-forward) modestly beats buy & hold
def test_walk_forward_beats_buy_and_hold(head):
    assert head.walk_forward > head.buyhold_wf


# 7. sanity on scale
def test_scale_sane(head, stats):
    assert head["T"] > 10000 and head["N"] >= 50   # ".T" is the transpose attr
    assert stats["n_splits"] == 12870              # C(16, 8)
    assert -1.0 < head.buyhold_full < 2.0
