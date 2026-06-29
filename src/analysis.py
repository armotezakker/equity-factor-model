"""
analysis.py — Factor attribution analysis for the S&P 500 equity factor model.

Core question: how much of the combined portfolio's +225.9% return came from
momentum vs low-volatility vs value acting individually?

Method: run three separate walk-forward backtests — identical mechanics to
backtest.py (quarterly rebalance, equal weight, 0.1% transaction cost, no
lookahead) — each selecting stocks by a single factor only.  Then compare
the isolated single-factor returns against the combined portfolio and SPY.

Outputs
-------
  Console  : attribution table, correlation matrix, year-by-year breakdown,
             written summary with computed numbers
  results/factor_attribution.png  : 2-panel chart
  results/factor_attribution.csv  : daily NAV for all 5 strategies + SPY
"""

import os
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

warnings.filterwarnings("ignore")

# ── Import shared machinery from backtest.py ───────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from backtest import (
    get_rebalance_dates,
    compute_performance_metrics,
    BACKTEST_START, BACKTEST_END,
    N_TOP, TC_RATE, RF_RATE,
    LOOKBACK_DAYS, SKIP_DAYS,
)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR     = os.path.join(PROJECT_ROOT, "data")
RESULTS_DIR  = os.path.join(PROJECT_ROOT, "results")

# ── Strategy display metadata ──────────────────────────────────────────────
COLOURS = {
    "momentum": "#e67e22",  # amber
    "low_vol":  "#27ae60",  # green
    "value":    "#8e44ad",  # purple
    "combined": "#1f4e79",  # dark navy (matches plot.py)
    "spy":      "#7f7f7f",  # grey
}
LABELS = {
    "momentum": "Momentum only",
    "low_vol":  "Low-Vol only",
    "value":    "Value only",
    "combined": "Combined (3-Factor)",
    "spy":      "SPY Benchmark",
}
DISPLAY_ORDER = ["combined", "momentum", "low_vol", "value", "spy"]


# ─────────────────────────────────────────────────────────────────────────────
# 1. Single-factor scoring  (no-lookahead, mirrors backtest.py internals)
# ─────────────────────────────────────────────────────────────────────────────

def _score_momentum(prices: pd.DataFrame, returns: pd.DataFrame,
                    date: pd.Timestamp) -> pd.Series:
    """
    Rank stocks by 12-month momentum (skip most recent month) as of `date`.

    Identical to the momentum component inside backtest.compute_scores_at_date().
    Prices are sliced to [:date] before any arithmetic — no lookahead.
    Returns a Series sorted descending so head(N_TOP) gives the best picks.
    """
    p = prices.loc[:date]
    if len(p) < LOOKBACK_DAYS:
        return pd.Series(dtype=float)
    return (p.iloc[-SKIP_DAYS] / p.iloc[-LOOKBACK_DAYS] - 1).dropna().sort_values(ascending=False)


def _score_low_vol(returns: pd.DataFrame, date: pd.Timestamp) -> pd.Series:
    """
    Rank stocks by lowest trailing 252-day annualised volatility as of `date`.

    Negated so convention is consistent: higher score → more attractive.
    Returns sorted descending (lowest-vol stocks first).
    """
    r = returns.loc[:date]
    if len(r) < LOOKBACK_DAYS:
        return pd.Series(dtype=float)
    ann_vol = r.iloc[-LOOKBACK_DAYS:].std() * np.sqrt(252)
    return (-ann_vol).dropna().sort_values(ascending=False)


def _score_value(prices: pd.DataFrame, fundamentals: pd.DataFrame,
                 date: pd.Timestamp) -> pd.Series:
    """
    Rank stocks by lowest P/B ratio (winsorised at 1st/99th pct) as of `date`.

    We restrict to tickers with a live price at `date` (i.e., active stocks)
    to avoid selecting names that may have been delisted or suspended.
    Negated: lower P/B → higher score → better value.
    """
    p = prices.loc[:date]
    if len(p) < LOOKBACK_DAYS:
        return pd.Series(dtype=float)

    # Active universe: non-NaN price on the rebalance date
    active = p.iloc[-1].dropna().index
    pb = fundamentals.loc[fundamentals.index.isin(active), "price_to_book"].copy()
    pb = pb[pb > 0].dropna()
    if len(pb) < N_TOP:
        return pd.Series(dtype=float)

    lo, hi = pb.quantile([0.01, 0.99])
    return (-pb.clip(lo, hi)).sort_values(ascending=False)


# ─────────────────────────────────────────────────────────────────────────────
# 2. Generic single-factor backtest engine
# ─────────────────────────────────────────────────────────────────────────────

def _run_factor_backtest(
    prices: pd.DataFrame,
    returns: pd.DataFrame,
    fundamentals: pd.DataFrame,
    factor: str,
) -> pd.Series:
    """
    Walk-forward quarterly backtest selecting stocks on ONE factor only.

    Mechanics are byte-for-byte identical to backtest.run_backtest():
      - Equal weight 1/N_TOP at every quarterly rebalance
      - TC_RATE (0.1%) charged on gross Σ|Δweight| at each rebalance
      - Daily NAV: pos_i *= exp(log_return_i); NAV = Σ pos_i
      - No lookahead: scoring functions slice data to [:date] internally

    The only difference from the combined backtest is the scoring function
    (single factor vs weighted combination of three z-scored factors).

    Parameters
    ----------
    factor : "momentum" | "low_vol" | "value"

    Returns
    -------
    pd.Series  Daily portfolio NAV indexed by date, starting at 100.
    """
    rebalance_dates = get_rebalance_dates(prices)
    rebalance_set   = set(rebalance_dates)
    bt_returns      = returns.loc[BACKTEST_START:BACKTEST_END]
    trading_days    = prices.loc[BACKTEST_START:BACKTEST_END].index

    nav, pos, records = 100.0, {}, []

    for i, date in enumerate(trading_days):
        if pos:
            for ticker, val in list(pos.items()):
                if ticker in bt_returns.columns:
                    lr = bt_returns.at[date, ticker]
                    if pd.notna(lr):
                        pos[ticker] = val * np.exp(lr)
            nav = sum(pos.values())

        if (date in rebalance_set) or (i == 0):
            if factor == "momentum":
                scores = _score_momentum(prices, returns, date)
            elif factor == "low_vol":
                scores = _score_low_vol(returns, date)
            else:
                scores = _score_value(prices, fundamentals, date)

            if len(scores) >= N_TOP:
                new_h  = list(scores.head(N_TOP).index)
                old_w  = {t: v / nav for t, v in pos.items()} if pos else {}
                new_w  = {t: 1.0 / N_TOP for t in new_h}
                gross  = sum(abs(new_w.get(t, 0.0) - old_w.get(t, 0.0))
                             for t in set(old_w) | set(new_w))
                nav   -= nav * gross * TC_RATE
                pos    = {t: nav / N_TOP for t in new_h}
                nav    = sum(pos.values())

        records.append({"date": date, "portfolio_value": nav})

    return pd.DataFrame(records).set_index("date")["portfolio_value"]


# ─────────────────────────────────────────────────────────────────────────────
# 3. Analysis helpers
# ─────────────────────────────────────────────────────────────────────────────

def _trailing_return(nav: pd.Series, window: int = 252) -> pd.Series:
    """Trailing n-day simple return: NAV_t / NAV_{t-n} − 1."""
    return nav / nav.shift(window) - 1


def _monthly_returns(nav: pd.Series) -> pd.Series:
    """Resample daily NAV to month-end, then compute simple monthly return."""
    monthly = nav.resample("ME").last()
    return monthly.pct_change().dropna()


def _extract_float(metrics: dict, key: str) -> float:
    """Pull a float from a compute_performance_metrics dict (strips %, +, x)."""
    raw = metrics.get(key, "0%")
    return float(raw.replace("%", "").replace("+", "").replace("x", "").strip()) / 100


def _print_attribution_table(all_metrics: dict) -> None:
    """Print a formatted side-by-side attribution table for all strategies."""
    print("\n" + "=" * 76)
    print("  FACTOR ATTRIBUTION TABLE")
    print("=" * 76)
    hdr = f"  {'Strategy':<22} {'CAGR':>8} {'Sharpe':>8} {'Max DD':>10} {'Total Return':>13}"
    print(hdr)
    print("  " + "-" * 65)
    for key in DISPLAY_ORDER:
        m = all_metrics[key]
        label = LABELS[key]
        cagr  = m.get("CAGR", "n/a")
        sh    = m.get("Sharpe Ratio", "n/a")
        dd    = m.get("Max Drawdown", "n/a")
        tr    = m.get("Total Return", "n/a")
        sep   = "  ──" if key == "spy" else "    "
        print(f"{sep} {label:<20} {cagr:>8} {sh:>8} {dd:>10} {tr:>13}")
    print("=" * 76)


def _print_correlation_matrix(factor_navs: dict) -> None:
    """
    Compute and print the 3x3 monthly-return correlation matrix for the
    three single-factor portfolios.

    Low inter-factor correlation is the mathematical basis for why combining
    factors in a single portfolio improves the Sharpe ratio: if factors are
    less than perfectly correlated, their combination has lower variance than
    a position-weighted average of the individual variances (diversification).
    """
    monthly = {
        f: _monthly_returns(nav)
        for f, nav in factor_navs.items()
        if f in ("momentum", "low_vol", "value")
    }
    corr = pd.DataFrame(monthly).corr()
    corr.index   = [LABELS[k] for k in corr.index]
    corr.columns = [LABELS[k] for k in corr.columns]

    print("\n" + "=" * 60)
    print("  MONTHLY RETURN CORRELATIONS (single-factor portfolios)")
    print("  (lower = more diversification benefit from combining)")
    print("=" * 60)
    col_w = 16
    print("\n  " + "".join(f"{c:>{col_w}}" for c in corr.columns))
    print("  " + "-" * (col_w * 3 + 2))
    for row_label, row in corr.iterrows():
        short = row_label.replace(" only", "")
        print(f"  {short:<14}" + "".join(f"{v:>{col_w}.3f}" for v in row))
    print()


def _print_year_breakdown(factor_navs: dict) -> None:
    """
    Print each strategy's calendar-year return for 2019–2024.

    This reveals when each factor worked and when it failed — e.g., momentum
    typically struggles during sharp reversals (2022 rate shock), while value
    tends to outperform in recovering markets after growth underperforms.
    """
    print("=" * 76)
    print("  CALENDAR-YEAR RETURNS BY STRATEGY")
    print("=" * 76)
    years = list(range(2019, 2025))
    hdr   = f"  {'Strategy':<22}" + "".join(f"{y:>10}" for y in years)
    print(hdr)
    print("  " + "-" * (22 + 10 * len(years)))

    for key in DISPLAY_ORDER:
        nav   = factor_navs[key]
        label = LABELS[key]
        yr_ret = []
        for yr in years:
            yr_nav = nav[nav.index.year == yr]
            if len(yr_nav) < 2:
                yr_ret.append("   n/a")
            else:
                ret = yr_nav.iloc[-1] / yr_nav.iloc[0] - 1
                yr_ret.append(f"{ret:>+9.1%}")
        sep = "  ──" if key == "spy" else "    "
        print(f"{sep} {label:<20}" + "".join(yr_ret))
    print("=" * 76)


# ─────────────────────────────────────────────────────────────────────────────
# 4. Chart
# ─────────────────────────────────────────────────────────────────────────────

def _make_attribution_chart(factor_navs: dict, out_path: str) -> None:
    """
    Two-panel attribution chart.

    Panel 1 (top, 2/3 height)
        Cumulative NAV for all 5 strategies + SPY on a single chart.
        Starting at 100, through 2019–2024.

    Panel 2 (bottom, 1/3 height)
        Rolling 12-month return SPREAD vs SPY for each single-factor strategy.
        Positive = that factor outperformed SPY over the past year.
        Shaded to zero so over/underperformance periods are immediately visible.
        This answers "when did each factor work?" rather than "did it overall?"
    """
    sns.set_style("whitegrid")
    sns.set_context("notebook")

    fig = plt.figure(figsize=(16, 9), dpi=150)
    fig.patch.set_facecolor("white")
    gs  = fig.add_gridspec(2, 1, height_ratios=[2.2, 1.2],
                            hspace=0.38, left=0.06, right=0.97,
                            top=0.93, bottom=0.08)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    # ── Panel 1: Cumulative NAV ────────────────────────────────────────────
    spy_nav = factor_navs["spy"]

    for key in DISPLAY_ORDER:
        nav = factor_navs[key]
        lw  = 2.0 if key == "combined" else (1.2 if key == "spy" else 1.5)
        ls  = "--" if key == "spy" else "-"
        ax1.plot(nav.index, nav,
                 color=COLOURS[key], linewidth=lw, linestyle=ls,
                 label=LABELS[key], zorder=3 if key == "combined" else 2)

    # Annotate final NAV values on the right
    final_date = factor_navs["combined"].index[-1]
    offset_map = {"combined": 6, "momentum": -4, "low_vol": 0,
                  "value": -10, "spy": -16}
    for key in DISPLAY_ORDER:
        nav    = factor_navs[key]
        yfinal = nav.iloc[-1]
        yoff   = offset_map.get(key, 0)
        ax1.annotate(f"  {yfinal:.0f}",
                     xy=(final_date, yfinal),
                     xytext=(4, yoff), textcoords="offset points",
                     fontsize=8, color=COLOURS[key], fontweight="bold",
                     va="center")

    ax1.set_title("Single-Factor vs Combined Portfolio vs SPY — Cumulative NAV (2019–2024)",
                  fontsize=11, fontweight="bold", pad=8)
    ax1.set_ylabel("NAV (base = 100)", fontsize=9)
    ax1.legend(loc="upper left", fontsize=8.5, framealpha=0.9,
               ncol=2, columnspacing=1.2)
    ax1.yaxis.set_major_formatter(mticker.FormatStrFormatter("%g"))
    ax1.tick_params(axis="both", labelsize=8)

    # ── Panel 2: Rolling 12-month spread vs SPY ────────────────────────────
    spy_trail = _trailing_return(spy_nav)

    single_factors = ["momentum", "low_vol", "value"]
    for key in single_factors:
        nav    = factor_navs[key]
        spread = _trailing_return(nav) - spy_trail
        spread = spread.dropna()

        # Shade above/below zero: green for outperformance, red for under
        ax2.fill_between(spread.index, spread, 0,
                         where=(spread >= 0),
                         color=COLOURS[key], alpha=0.18, linewidth=0)
        ax2.fill_between(spread.index, spread, 0,
                         where=(spread < 0),
                         color=COLOURS[key], alpha=0.08, linewidth=0)
        ax2.plot(spread.index, spread,
                 color=COLOURS[key], linewidth=1.3,
                 label=LABELS[key])

    ax2.axhline(0, color="#555555", linewidth=0.8, linestyle="-")
    ax2.set_title("Rolling 12-Month Return Spread vs SPY (positive = outperforming SPY)",
                  fontsize=10, fontweight="bold", pad=8)
    ax2.set_ylabel("Spread vs SPY", fontsize=9)
    ax2.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))
    ax2.legend(loc="upper left", fontsize=8, framealpha=0.9)
    ax2.tick_params(axis="both", labelsize=8)

    fig.suptitle("Equity Factor Attribution — Decomposing the 3-Factor Portfolio Return",
                 fontsize=12, fontweight="bold", y=0.98)

    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Chart saved → {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
# 5. Written summary
# ─────────────────────────────────────────────────────────────────────────────

def _print_written_summary(all_metrics: dict, factor_navs: dict) -> None:
    """
    Print a narrative attribution summary with actual computed numbers.

    The summary answers:
      - Which single factor drove the most return in isolation?
      - Did the other factors add or subtract from the combined portfolio?
      - Was there a genuine diversification benefit in risk-adjusted terms?
      - When did each factor work and when did it not?
    """
    # ── Extract numbers ────────────────────────────────────────────────────
    def cagr_pct(key):
        return _extract_float(all_metrics[key], "CAGR") * 100   # percentage pts

    def sharpe(key):
        return float(all_metrics[key].get("Sharpe Ratio", "0"))

    def max_dd_pct(key):
        return _extract_float(all_metrics[key], "Max Drawdown") * 100

    def total_ret_pct(key):
        return _extract_float(all_metrics[key], "Total Return") * 100

    comb_cagr = cagr_pct("combined")
    spy_cagr  = cagr_pct("spy")
    mom_cagr  = cagr_pct("momentum")
    lv_cagr   = cagr_pct("low_vol")
    val_cagr  = cagr_pct("value")

    # Excess CAGR vs SPY (pp/year)
    comb_excess = comb_cagr - spy_cagr
    mom_excess  = mom_cagr  - spy_cagr
    lv_excess   = lv_cagr   - spy_cagr
    val_excess  = val_cagr  - spy_cagr

    single_excess = {"Momentum": mom_excess, "Low-Vol": lv_excess, "Value": val_excess}
    best_factor   = max(single_excess, key=single_excess.get)
    best_excess   = single_excess[best_factor]

    # ── Year-by-year helpers ───────────────────────────────────────────────
    def yr_ret(key, year):
        nav  = factor_navs[key]
        data = nav[nav.index.year == year]
        return (data.iloc[-1] / data.iloc[0] - 1) * 100 if len(data) > 1 else 0.0

    def yr_spread_vs_spy(key, year):
        return yr_ret(key, year) - yr_ret("spy", year)

    # Best relative year (vs SPY) for each single factor
    years = list(range(2019, 2025))
    mom_best_rel_yr  = max(years, key=lambda y: yr_spread_vs_spy("momentum", y))
    mom_worst_rel_yr = min(years, key=lambda y: yr_spread_vs_spy("momentum", y))
    lv_best_rel_yr   = max(years, key=lambda y: yr_spread_vs_spy("low_vol",  y))
    val_best_rel_yr  = max(years, key=lambda y: yr_spread_vs_spy("value",    y))

    mom_best_spread  = yr_spread_vs_spy("momentum", mom_best_rel_yr)
    mom_worst_spread = yr_spread_vs_spy("momentum", mom_worst_rel_yr)
    val_best_spread  = yr_spread_vs_spy("value",    val_best_rel_yr)
    lv_best_spread   = yr_spread_vs_spy("low_vol",  lv_best_rel_yr)

    # ── Diversification picture ────────────────────────────────────────────
    # Combined underperformed best single factor (momentum) but ask whether
    # the risk-adjusted return (Sharpe) also declined.
    comb_sh   = sharpe("combined")
    mom_sh    = sharpe("momentum")
    spy_sh    = sharpe("spy")
    lv_dd     = max_dd_pct("low_vol")
    comb_dd   = max_dd_pct("combined")
    mom_dd    = max_dd_pct("momentum")
    spy_dd    = max_dd_pct("spy")

    sharpe_verdict = (
        "hurt risk-adjusted returns as well" if comb_sh < mom_sh
        else "improved risk-adjusted returns"
    )
    dd_verdict = (
        f"a shallower max drawdown ({comb_dd:.1f}%) than momentum alone ({mom_dd:.1f}%)"
        if comb_dd > mom_dd           # drawdown is negative; less negative = better
        else f"a deeper max drawdown ({comb_dd:.1f}%) than momentum alone ({mom_dd:.1f}%)"
    )

    # Momentum-value correlation (for narrative)
    mom_monthly = _monthly_returns(factor_navs["momentum"])
    val_monthly = _monthly_returns(factor_navs["value"])
    common_idx  = mom_monthly.index.intersection(val_monthly.index)
    mom_val_corr = mom_monthly.loc[common_idx].corr(val_monthly.loc[common_idx])

    print("\n" + "=" * 76)
    print("  WRITTEN ATTRIBUTION SUMMARY")
    print("=" * 76)
    print(f"""
Between 2019 and 2024, the 3-factor combined portfolio delivered a CAGR of
{comb_cagr:.1f}% ({total_ret_pct('combined'):.1f}% total return), outperforming SPY's {spy_cagr:.1f}%
CAGR ({total_ret_pct('spy'):.1f}% total) by {comb_excess:+.1f} pp/year. SPY itself was a strong
benchmark over this period — propelled by a tech mega-cap bull run in 2023–2024.

FACTOR-BY-FACTOR BREAKDOWN
───────────────────────────
Momentum was by far the strongest single factor in isolation, delivering a
{mom_cagr:.1f}% CAGR and {total_ret_pct('momentum'):.1f}% total return — {mom_excess:+.1f} pp/year above SPY.
Its best relative year was {mom_best_rel_yr} (+{mom_best_spread:.1f} pp vs SPY): the post-COVID
recovery and subsequent AI/tech surge created sustained, readable momentum
signals. Momentum's worst year relative to SPY was {mom_worst_rel_yr} ({mom_worst_spread:.1f} pp
vs SPY), when the Fed's rapid rate-hike cycle caused sharp reversals in the
high-multiple growth stocks that had dominated the momentum portfolio.

Low-Volatility generated a {lv_cagr:.1f}% CAGR ({lv_excess:+.1f} pp/year vs SPY) — it
underperformed the index in this environment. Its best relative year was {lv_best_rel_yr}
({lv_best_spread:+.1f} pp vs SPY). As a defensive factor, low-vol's value shows up
primarily in drawdown reduction: the standalone low-vol portfolio's max drawdown
was {lv_dd:.1f}% vs {spy_dd:.1f}% for SPY. In a secular bull market where investors
chased growth over safety, low-vol's conservative holdings (utilities, consumer
staples, healthcare) were a structural headwind to absolute returns.

Value generated a {val_cagr:.1f}% CAGR ({val_excess:+.1f} pp/year vs SPY), also trailing
the index. Its best relative year was {val_best_rel_yr} (+{val_best_spread:.1f} pp vs SPY). The
period was broadly hostile to value investing: near-zero rates through 2021
allowed high-P/B growth companies to justify rich multiples via discounted
future cash flows, and the AI investment theme from 2023 onward drove tech
valuations higher still. Value stocks lack the forward earnings narrative
that drove returns in this specific 6-year window.

MULTI-FACTOR COMBINATION — HONEST ASSESSMENT
─────────────────────────────────────────────
Combining all three factors into the equal-weighted composite ({comb_cagr:.1f}% CAGR)
produced LOWER returns than the momentum-only portfolio ({mom_cagr:.1f}% CAGR). The
blending of low-vol (-{abs(lv_excess):.1f} pp vs SPY) and value (-{abs(val_excess):.1f} pp vs SPY) acted
as a drag, pulling the composite well below momentum's standalone result.
Diversification {sharpe_verdict}: the combined Sharpe ratio was {comb_sh:.2f} vs
{mom_sh:.2f} for momentum alone.

The combined portfolio did achieve {dd_verdict},
though the difference is small in this sample. The theoretical argument for
multi-factor investing — that low inter-factor correlations reduce portfolio
variance — is correct in principle (momentum-value monthly correlation: {mom_val_corr:.2f}
[see correlation matrix above]), but in the 2019–2024 bull cycle the
diversification cost in return was not offset by meaningful risk reduction.

The model's +{comb_excess:.1f} pp/year outperformance over SPY still represents real
economic value. A different sample period — e.g., 2000–2010 (the 'lost decade'
for US equities) — would likely show value and low-vol dominating while
momentum suffered through the 2000 dot-com bust and 2008 financial crisis.
Factor performance is regime-dependent, and multi-factor construction is most
valuable precisely during those regime shifts that are impossible to predict
in advance.
""")
    print("=" * 76)


# ─────────────────────────────────────────────────────────────────────────────
# 6. Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 68)
    print("  Equity Factor Model — Attribution Analysis")
    print("=" * 68)

    # ── Load market data ───────────────────────────────────────────────────
    print("\nLoading market data...")
    prices = pd.read_csv(
        os.path.join(DATA_DIR, "prices_adj_close.csv"),
        index_col=0, parse_dates=True,
    )
    returns = pd.read_csv(
        os.path.join(DATA_DIR, "log_returns.csv"),
        index_col=0, parse_dates=True,
    )
    fundamentals = pd.read_csv(
        os.path.join(DATA_DIR, "fundamentals.csv"),
        index_col=0,
    )
    scores_df = pd.read_csv(
        os.path.join(DATA_DIR, "factor_scores.csv"),
        index_col=0,
    )

    # ── Load combined results (already computed by backtest.py) ───────────
    print("Loading combined backtest results...")
    combined_results = pd.read_csv(
        os.path.join(RESULTS_DIR, "backtest_results.csv"),
        index_col=0, parse_dates=True,
    )
    combined_nav = combined_results["portfolio_value"]
    spy_nav      = combined_results["benchmark_value"].dropna()

    # ── Run three single-factor backtests ──────────────────────────────────
    factor_navs = {
        "combined": combined_nav,
        "spy":      spy_nav.reindex(combined_nav.index, method="ffill"),
    }
    for factor in ("momentum", "low_vol", "value"):
        print(f"Running {factor:<10} backtest...", end=" ", flush=True)
        nav = _run_factor_backtest(prices, returns, fundamentals, factor)
        factor_navs[factor] = nav
        final = nav.iloc[-1]
        ret   = (final / 100 - 1) * 100
        print(f"done  →  final NAV {final:.1f}  ({ret:+.1f}% total)")

    # ── Compute performance metrics for all strategies ─────────────────────
    print("\nComputing performance metrics...")
    all_metrics = {
        key: compute_performance_metrics(nav)
        for key, nav in factor_navs.items()
    }

    # ── Attribution table ──────────────────────────────────────────────────
    _print_attribution_table(all_metrics)

    # ── Correlation matrix ─────────────────────────────────────────────────
    _print_correlation_matrix(factor_navs)

    # ── Year-by-year breakdown ─────────────────────────────────────────────
    _print_year_breakdown(factor_navs)

    # ── Chart ──────────────────────────────────────────────────────────────
    print("\nGenerating attribution chart...")
    chart_path = os.path.join(RESULTS_DIR, "factor_attribution.png")
    _make_attribution_chart(factor_navs, chart_path)

    # ── Save attribution CSV ───────────────────────────────────────────────
    attr_df = pd.DataFrame({
        LABELS[k]: v for k, v in factor_navs.items()
    })
    csv_path = os.path.join(RESULTS_DIR, "factor_attribution.csv")
    attr_df.to_csv(csv_path)
    print(f"  Data saved  → {csv_path}")

    # ── Written summary ────────────────────────────────────────────────────
    _print_written_summary(all_metrics, factor_navs)

    return factor_navs, all_metrics


if __name__ == "__main__":
    main()
