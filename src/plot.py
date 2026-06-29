"""
plot.py — Publication-quality visualisation of the equity factor model backtest.

Produces a single 4-panel figure saved to results/factor_model_results.png:
  Panel 1 (top, full width) : Cumulative NAV — portfolio vs SPY
  Panel 2 (bottom left)     : Drawdown through time
  Panel 3 (bottom middle)   : Rolling 12-month Sharpe ratio
  Panel 4 (bottom right)    : Top-15 factor scores (coloured by momentum)
"""

import os

import matplotlib
matplotlib.use("Agg")          # non-interactive backend — no display needed
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR     = os.path.join(PROJECT_ROOT, "data")
RESULTS_DIR  = os.path.join(PROJECT_ROOT, "results")

# ── Colour constants ────────────────────────────────────────────────────────
C_PORT   = "#1f4e79"   # dark navy blue  — factor portfolio
C_BENCH  = "#7f7f7f"   # medium grey     — SPY benchmark
C_GREEN  = "#2ecc71"   # green           — outperformance fill
C_RED    = "#e74c3c"   # red             — underperformance / drawdown fill
C_REBAL  = "#bdbdbd"   # light grey      — rebalance date markers

# ── Typography ──────────────────────────────────────────────────────────────
TITLE_FS   = 11
LABEL_FS   = 9
TICK_FS    = 8
ANNOT_FS   = 8


def _load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load the backtest NAV series and factor scores from disk.

    Returns
    -------
    results : pd.DataFrame   Indexed by date; columns portfolio_value,
                             benchmark_value, num_holdings, turnover.
    scores  : pd.DataFrame   Indexed by ticker; columns momentum, low_vol,
                             value, combined_score.
    """
    results = pd.read_csv(
        os.path.join(RESULTS_DIR, "backtest_results.csv"),
        index_col=0, parse_dates=True,
    )
    scores = pd.read_csv(
        os.path.join(DATA_DIR, "factor_scores.csv"),
        index_col=0,
    )
    return results, scores


def _rebalance_dates(results: pd.DataFrame) -> pd.DatetimeIndex:
    """Extract dates where a rebalance occurred (turnover > 0)."""
    return results.index[results["turnover"] > 0]


def _drawdown_series(nav: pd.Series) -> pd.Series:
    """
    Compute the running drawdown from peak for a NAV series.

    Drawdown_t = (NAV_t - peak_t) / peak_t  ≤ 0 always.
    The running peak (high-water mark) is the maximum NAV observed
    up to and including day t.
    """
    peak = nav.cummax()
    return (nav - peak) / peak


def _rolling_sharpe(nav: pd.Series, window: int = 252, rf: float = 0.02) -> pd.Series:
    """
    Compute the rolling annualised Sharpe ratio over a trailing window.

    Uses daily simple returns.  The annualised excess return is
    compared against the daily-equivalent risk-free rate (rf / 252),
    then scaled to annual terms with √252.

        Sharpe_t = mean(r_excess, window) / std(r_excess, window) × √252

    Parameters
    ----------
    nav    : pd.Series  Daily NAV.
    window : int        Rolling window in trading days (default 252 = 1 year).
    rf     : float      Annual risk-free rate (default 2%).

    Returns
    -------
    pd.Series  Rolling Sharpe ratio; NaN for the first `window` observations.
    """
    daily_ret     = nav.pct_change()
    daily_rf      = rf / 252
    excess        = daily_ret - daily_rf
    rolling_mean  = excess.rolling(window).mean()
    rolling_std   = excess.rolling(window).std()
    return (rolling_mean / rolling_std) * np.sqrt(252)


def _momentum_colormap(mom_scores: pd.Series) -> list:
    """
    Map momentum scores to a green-to-red colour gradient.

    High momentum  → green   (the bar represents a rising stock)
    Low momentum   → red     (the bar represents a laggard)
    The mapping is linear across the min-max range of the displayed tickers.
    """
    norm = (mom_scores - mom_scores.min()) / (mom_scores.max() - mom_scores.min() + 1e-9)
    # Interpolate between red (#e74c3c) and green (#2ecc71) in RGB space
    r_red,  g_red,  b_red  = 0.91, 0.30, 0.24
    r_grn,  g_grn,  b_grn  = 0.18, 0.80, 0.44
    colours = [
        (r_red + v * (r_grn - r_red),
         g_red + v * (g_grn - g_red),
         b_red + v * (b_grn - b_red))
        for v in norm
    ]
    return colours


# ─────────────────────────────────────────────────────────────────────────────
# Panel builders
# ─────────────────────────────────────────────────────────────────────────────

def _panel_nav(ax: plt.Axes, results: pd.DataFrame) -> None:
    """
    Panel 1: Cumulative NAV — factor portfolio vs SPY.

    Shading convention:
      Green fill  where factor portfolio NAV > SPY NAV (outperformance)
      Red fill    where factor portfolio NAV < SPY NAV (underperformance)

    The fill_between trick is applied twice: once with where=above using
    alpha fill, once below — giving the green/red split cleanly without
    needing polygon math.
    """
    port  = results["portfolio_value"]
    bench = results["benchmark_value"].dropna()
    dates = results.index

    # ── Shaded fills — draw first so lines sit on top ─────────────────────
    common = port.index.intersection(bench.index)
    p_c = port.loc[common]
    b_c = bench.loc[common]

    ax.fill_between(common, p_c, b_c,
                    where=(p_c >= b_c),
                    interpolate=True,
                    color=C_GREEN, alpha=0.25, linewidth=0,
                    label="_nolegend_")
    ax.fill_between(common, p_c, b_c,
                    where=(p_c < b_c),
                    interpolate=True,
                    color=C_RED, alpha=0.25, linewidth=0,
                    label="_nolegend_")

    # ── Rebalance date markers ─────────────────────────────────────────────
    for rd in _rebalance_dates(results):
        ax.axvline(rd, color=C_REBAL, linewidth=0.6, zorder=1)

    # ── NAV lines ─────────────────────────────────────────────────────────
    ax.plot(dates, port,  color=C_PORT,  linewidth=1.8, label="Factor Portfolio", zorder=3)
    ax.plot(bench.index, bench, color=C_BENCH, linewidth=1.4,
            linestyle="--", label="SPY (S&P 500)", zorder=3)

    # ── Annotate final values ──────────────────────────────────────────────
    last_date = port.index[-1]
    ax.annotate(f"  {port.iloc[-1]:.0f}",
                xy=(last_date, port.iloc[-1]),
                fontsize=ANNOT_FS, fontweight="bold", color=C_PORT,
                va="center")
    if bench.notna().any():
        ax.annotate(f"  {bench.iloc[-1]:.0f}",
                    xy=(last_date, bench.iloc[-1]),
                    fontsize=ANNOT_FS, color=C_BENCH, va="center")

    # ── Key stats text box ─────────────────────────────────────────────────
    # Compute from the series so the box stays accurate if the data changes
    daily_ret  = port.pct_change().dropna()
    n_years    = len(port) / 252
    cagr       = (port.iloc[-1] / port.iloc[0]) ** (1 / n_years) - 1
    ann_vol    = daily_ret.std() * np.sqrt(252)
    sharpe     = (cagr - 0.02) / ann_vol
    peak       = port.cummax()
    max_dd     = ((port - peak) / peak).min()
    stats_txt  = (
        f"CAGR  {cagr:+.1%}   "
        f"Sharpe  {sharpe:.2f}   "
        f"Max DD  {max_dd:.1%}"
    )
    ax.text(0.02, 0.96, stats_txt,
            transform=ax.transAxes,
            fontsize=ANNOT_FS,
            verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
                      edgecolor="#cccccc", alpha=0.9))

    # ── Legend marker for rebalance lines ─────────────────────────────────
    rebal_patch = mpatches.Patch(color=C_REBAL, label="Quarterly rebalance")
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles + [rebal_patch],
              labels  + ["Quarterly rebalance"],
              loc="upper left", fontsize=LABEL_FS, framealpha=0.9)

    ax.set_title("Equity Factor Portfolio vs S&P 500 (2019–2024)",
                 fontsize=TITLE_FS, fontweight="bold", pad=8)
    ax.set_ylabel("NAV (base = 100)", fontsize=LABEL_FS)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%g"))
    ax.tick_params(axis="both", labelsize=TICK_FS)
    ax.set_xlim(dates[0], dates[-1])


def _panel_drawdown(ax: plt.Axes, results: pd.DataFrame) -> None:
    """
    Panel 2: Drawdown over time for portfolio and SPY.

    The red fill makes the severity of underwater periods immediately
    visible.  The max-drawdown annotation shows both the depth and
    the timing of the worst moment in the backtest.
    """
    port  = results["portfolio_value"]
    bench = results["benchmark_value"].dropna()

    dd_port  = _drawdown_series(port)
    dd_bench = _drawdown_series(bench)

    # Filled portfolio drawdown (red, semi-transparent)
    ax.fill_between(dd_port.index, dd_port, 0,
                    color=C_RED, alpha=0.30, linewidth=0, label="_nolegend_")
    ax.plot(dd_port.index,  dd_port,  color=C_PORT,  linewidth=1.4,
            label="Factor Portfolio")
    ax.plot(dd_bench.index, dd_bench, color=C_BENCH, linewidth=1.0,
            linestyle="--", label="SPY")

    # ── Annotate max drawdown ──────────────────────────────────────────────
    worst_idx = dd_port.idxmin()
    worst_val = dd_port.min()
    ax.scatter([worst_idx], [worst_val],
               color=C_RED, s=40, zorder=5, linewidths=0)
    ax.annotate(f"{worst_val:.1%}",
                xy=(worst_idx, worst_val),
                xytext=(15, -12),
                textcoords="offset points",
                fontsize=ANNOT_FS, color=C_RED,
                arrowprops=dict(arrowstyle="-", color=C_RED, lw=0.8))

    ax.axhline(0, color="#555555", linewidth=0.6, linestyle="-")
    ax.set_title("Drawdown from Peak", fontsize=TITLE_FS, fontweight="bold", pad=8)
    ax.set_ylabel("Drawdown (%)", fontsize=LABEL_FS)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))
    ax.legend(fontsize=LABEL_FS, loc="lower right", framealpha=0.9)
    ax.tick_params(axis="both", labelsize=TICK_FS)


def _panel_rolling_sharpe(ax: plt.Axes, results: pd.DataFrame) -> None:
    """
    Panel 3: Rolling 252-day Sharpe ratio for portfolio and SPY.

    The horizontal dashed line at Sharpe = 1.0 is a common practitioner
    threshold for "acceptable" risk-adjusted return.  The green shading
    above 1.0 makes periods of strong risk-adjusted performance stand out.

    Rolling Sharpe provides a richer picture than a single-number Sharpe:
    it shows whether the strategy's edge was consistent or concentrated in
    a few lucky quarters.
    """
    port  = results["portfolio_value"]
    bench = results["benchmark_value"].dropna()

    rs_port  = _rolling_sharpe(port)
    rs_bench = _rolling_sharpe(bench)

    # Shade the region above Sharpe = 1.0 in light green
    ax.axhspan(1.0, ax.get_ylim()[1] if ax.get_ylim()[1] > 1 else 4.0,
               color=C_GREEN, alpha=0.08, linewidth=0)
    ax.fill_between(rs_port.index, rs_port, 1.0,
                    where=(rs_port >= 1.0),
                    interpolate=True,
                    color=C_GREEN, alpha=0.18, linewidth=0)

    ax.plot(rs_port.index,  rs_port,  color=C_PORT,  linewidth=1.4,
            label="Factor Portfolio")
    ax.plot(rs_bench.index, rs_bench, color=C_BENCH, linewidth=1.0,
            linestyle="--", label="SPY")

    # Reference lines
    ax.axhline(1.0, color="#27ae60", linewidth=1.0, linestyle="--",
               label="Sharpe = 1.0")
    ax.axhline(0.0, color="#555555", linewidth=0.5)

    ax.set_title("Rolling 12-Month Sharpe Ratio", fontsize=TITLE_FS,
                 fontweight="bold", pad=8)
    ax.set_ylabel("Sharpe Ratio", fontsize=LABEL_FS)
    ax.legend(fontsize=LABEL_FS - 1, loc="upper left", framealpha=0.9)
    ax.tick_params(axis="both", labelsize=TICK_FS)

    # Set y-axis limits with a small buffer
    all_vals = pd.concat([rs_port, rs_bench]).dropna()
    if len(all_vals):
        lo = max(all_vals.quantile(0.01) - 0.3, -3.0)
        hi = min(all_vals.quantile(0.99) + 0.5,  5.0)
        ax.set_ylim(lo, hi)


def _panel_factor_bars(ax: plt.Axes, scores: pd.DataFrame) -> None:
    """
    Panel 4: Horizontal bar chart of top-15 stocks by combined factor score.

    Bar colour encodes momentum: green → strong trailing trend,
    red → weak or negative momentum.  This lets you visually separate
    the "momentum-driven" entries at the top from the "value + low-vol"
    entries that scored well without strong recent price appreciation.

    The combined score displayed is the weighted sum of z-scored factors
    (from factors.py / factor_scores.csv), not the raw individual factors.
    """
    # Pull top 15 by combined score; drop rows with missing combined_score
    top = (
        scores["combined_score"]
        .dropna()
        .nlargest(15)
        .iloc[::-1]   # reverse so highest rank plots at top
    )
    tickers = top.index.tolist()

    # Momentum values for colour encoding
    mom_raw = scores.loc[tickers, "momentum"].fillna(0)
    colours = _momentum_colormap(mom_raw)

    bars = ax.barh(
        tickers,
        top.values,
        color=colours,
        edgecolor="white",
        linewidth=0.5,
        height=0.65,
    )

    # ── Tick labels (ticker names) ─────────────────────────────────────────
    ax.set_yticks(range(len(tickers)))
    ax.set_yticklabels(tickers, fontsize=TICK_FS + 0.5, fontweight="bold")

    # ── Score value labels on the bars ────────────────────────────────────
    for bar, val in zip(bars, top.values):
        ax.text(val + 0.02, bar.get_y() + bar.get_height() / 2,
                f"{val:.2f}",
                va="center", ha="left", fontsize=TICK_FS - 0.5, color="#333333")

    ax.set_xlabel("Combined Factor Score (z-score weighted)", fontsize=LABEL_FS)
    ax.set_title("Top 15 Stocks — Current Factor Score\n"
                 "(bar colour: green = high momentum, red = low)",
                 fontsize=TITLE_FS, fontweight="bold", pad=8)
    ax.tick_params(axis="x", labelsize=TICK_FS)
    ax.set_xlim(0, top.max() * 1.22)   # room for value labels

    # Colour legend for momentum
    green_patch = mpatches.Patch(color="#2ecc71", label="High momentum")
    red_patch   = mpatches.Patch(color="#e74c3c", label="Low momentum")
    ax.legend(handles=[green_patch, red_patch],
              fontsize=TICK_FS, loc="lower right", framealpha=0.85)


# ─────────────────────────────────────────────────────────────────────────────
# Main figure assembly
# ─────────────────────────────────────────────────────────────────────────────

def make_figure(results: pd.DataFrame, scores: pd.DataFrame,
                out_path: str) -> None:
    """
    Assemble and save the 4-panel figure.

    Layout
    ------
    Row 0 (height 2.5): Panel 1 — NAV chart (full width)
    Row 1 (height 1.5): Panel 2 | Panel 3 | Panel 4

    The NAV panel gets the most vertical space because it is the primary
    result; the three supporting panels share the bottom row equally.

    Parameters
    ----------
    results  : backtest NAV DataFrame (from backtest_results.csv)
    scores   : factor score DataFrame  (from factor_scores.csv)
    out_path : full path to the output PNG file
    """
    sns.set_style("whitegrid")
    sns.set_context("notebook")

    fig = plt.figure(figsize=(16, 10), dpi=150)
    fig.patch.set_facecolor("white")

    # GridSpec: 2 rows, 3 columns.
    # Top panel spans all 3 columns (colspan=3).
    # Bottom row has 3 equal panels.
    gs = fig.add_gridspec(
        2, 3,
        height_ratios=[2.2, 1.5],
        hspace=0.38,
        wspace=0.32,
        left=0.06, right=0.97,
        top=0.93,  bottom=0.08,
    )

    ax1 = fig.add_subplot(gs[0, :])    # full-width top panel
    ax2 = fig.add_subplot(gs[1, 0])    # bottom left
    ax3 = fig.add_subplot(gs[1, 1])    # bottom middle
    ax4 = fig.add_subplot(gs[1, 2])    # bottom right

    _panel_nav(ax1, results)
    _panel_drawdown(ax2, results)
    _panel_rolling_sharpe(ax3, results)
    _panel_factor_bars(ax4, scores)

    # ── Figure-level title ────────────────────────────────────────────────
    fig.suptitle(
        "S&P 500 Equity Factor Model — Backtest Results (2019–2024)",
        fontsize=13, fontweight="bold", y=0.98,
    )

    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    results, scores = _load_data()
    out_path = os.path.join(RESULTS_DIR, "factor_model_results.png")
    make_figure(results, scores, out_path)
    print(f"Chart saved to {out_path}")


if __name__ == "__main__":
    main()
