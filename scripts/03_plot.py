"""Render the figures from results/."""
from __future__ import annotations
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = ROOT / "figures"
C_STRAT, C_BH, C_NOISE, C_BEST = "#2166ac", "#888888", "#d6604d", "#b2182b"


def main():
    FIG.mkdir(exist_ok=True)
    per = pd.read_csv(RES / "strategy_sharpes.csv")
    summ = pd.read_csv(RES / "protocol_summary.csv")
    head = pd.read_csv(RES / "headline.csv").iloc[0]
    stats = json.loads((RES / "overfitting_stats.json").read_text())
    eq = pd.read_csv(RES / "walkforward_equity.csv", parse_dates=["date"])
    logits = pd.read_csv(RES / "pbo_logits.csv")

    # 1. IS vs OOS Sharpe scatter -- the "selection buys nothing" figure
    fig, ax = plt.subplots(figsize=(6.4, 6))
    ax.axhline(0, color="k", lw=0.6); ax.axvline(0, color="k", lw=0.6)
    ax.scatter(per.is_sharpe, per.oos_sharpe, s=28, color=C_STRAT, alpha=0.7,
               edgecolor="w", lw=0.4)
    bi = per.loc[per.is_sharpe.idxmax()]
    ax.scatter([bi.is_sharpe], [bi.oos_sharpe], s=160, color=C_BEST, zorder=5,
               label=f"in-sample best\n({bi['name']})")
    ax.annotate(f"IS {bi.is_sharpe:.2f} → OOS {bi.oos_sharpe:.2f}",
                (bi.is_sharpe, bi.oos_sharpe), xytext=(-10, -28),
                textcoords="offset points", fontsize=9, ha="right",
                arrowprops=dict(arrowstyle="->", color=C_BEST))
    ax.set_xlabel("In-sample Sharpe (first half)")
    ax.set_ylabel("Out-of-sample Sharpe (second half)")
    ax.set_title(f"Selection buys nothing\ncorr(IS, OOS) = {head.is_oos_corr:.2f} "
                 f"across {int(head.N)} strategies")
    ax.grid(alpha=0.3); ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout(); fig.savefig(FIG / "is_vs_oos_scatter.png", dpi=150); plt.close(fig)

    # 2. distribution of full-sample Sharpes
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.hist(per.full_sharpe, bins=24, color=C_STRAT, alpha=0.8, edgecolor="w")
    ax.axvline(head.buyhold_full, color="k", ls="--", lw=1.5,
               label=f"buy & hold ({head.buyhold_full:.2f})")
    ax.axvline(stats["benchmark_sharpe"], color=C_NOISE, ls=":", lw=2,
               label=f"selection benchmark ({stats['benchmark_sharpe']:.2f})")
    ax.axvline(per.full_sharpe.max(), color=C_BEST, lw=2,
               label=f"best strategy ({per.full_sharpe.max():.2f})")
    ax.set_xlabel("Full-sample annualised Sharpe")
    ax.set_ylabel("strategies")
    ax.set_title("The best backtest Sharpe is below what luck alone would give")
    ax.legend(frameon=False, fontsize=9); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(FIG / "sharpe_distribution.png", dpi=150); plt.close(fig)

    # 3. protocol bars -- same family, four protocols
    order = ["naive_best_in_sample", "same_choice_out_of_sample",
             "buy_and_hold_full", "walk_forward"]
    labels = ["Optimise once\n(in-sample)", "Same choice\n(out-of-sample)",
              "Buy & hold", "Walk-forward\n(honest)"]
    vals = [float(summ.loc[summ.protocol == p, "sharpe"].iloc[0]) for p in order]
    cols = [C_BEST, C_NOISE, C_BH, C_STRAT]
    fig, ax = plt.subplots(figsize=(7, 4.6))
    bars = ax.bar(labels, vals, color=cols, edgecolor="w")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.2f}",
                ha="center", fontsize=10, fontweight="bold")
    ax.set_ylabel("Annualised Sharpe")
    ax.set_title("One strategy family, four evaluation protocols")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout(); fig.savefig(FIG / "protocol_bars.png", dpi=150); plt.close(fig)

    # 4. walk-forward equity vs buy & hold (log scale)
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.plot(eq.date, eq.strategy_cumret, color=C_STRAT, lw=1.6,
            label=f"walk-forward (Sharpe {head.walk_forward:.2f})")
    ax.plot(eq.date, eq.buyhold_cumret, color=C_BH, lw=1.6,
            label=f"buy & hold (Sharpe {head.buyhold_wf:.2f})")
    ax.set_yscale("log"); ax.set_ylabel("growth of $1 (log)")
    ax.set_title("Walk-forward vs buy & hold (net of 2 bps turnover cost)")
    ax.legend(frameon=False, fontsize=9); ax.grid(alpha=0.3, which="both")
    fig.tight_layout(); fig.savefig(FIG / "walkforward_equity.png", dpi=150); plt.close(fig)

    # 5. PBO logit distributions: zoo vs noise control
    fig, ax = plt.subplots(figsize=(7, 4.6))
    zoo = logits.zoo_logit.dropna(); noise = logits.noise_logit.dropna()
    bins = np.linspace(min(zoo.min(), noise.min()), max(zoo.max(), noise.max()), 40)
    ax.hist(noise, bins=bins, color=C_NOISE, alpha=0.55,
            label=f"pure-noise control (PBO {stats['pbo_noise']:.2f})")
    ax.hist(zoo, bins=bins, color=C_STRAT, alpha=0.65,
            label=f"strategy zoo (PBO {stats['pbo']:.2f})")
    ax.axvline(0, color="k", lw=1.2)
    ax.set_xlabel("CSCV logit  (left of 0 = IS-best underperforms OOS)")
    ax.set_ylabel("splits")
    ax.set_title("Probability of Backtest Overfitting (CSCV)\n"
                 "noise control sits at 0.5; the zoo has a persistent edge")
    ax.legend(frameon=False, fontsize=9); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(FIG / "pbo_logits.png", dpi=150); plt.close(fig)

    print("wrote 5 figures to figures/")


if __name__ == "__main__":
    main()
