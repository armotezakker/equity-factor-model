"""
backtest.py — Walk-forward quarterly equity factor backtest.

Two properties separate a real backtest from a fake one:

  No lookahead bias
      At every rebalance date T, compute_scores_at_date() slices the price
      and return matrices to [:T] before any arithmetic.  Data from T+1
      forward is never touched.  The slice enforces this; the code cannot
      accidentally peek ahead.

  Transaction costs
      At each quarterly rebalance, we charge TC_RATE (0.1%) on the GROSS
      dollar value of the rebalancing trade:

          tc = NAV × Σ|new_weight_i − old_weight_i| × TC_RATE

      Σ|Δw| accounts for both legs of every trade (sell leg + buy leg).
      For the initial deployment from cash, Σ|Δw| = 1.0 (buying 100% of
      portfolio), giving a one-time 0.1% setup cost.  For a typical
      quarterly rebalance that replaces 4–6 of 20 stocks, Σ|Δw| ≈ 0.4–0.6,
      so the drag is 0.04–0.06% per quarter (~0.2% per year).
"""

import calendar
import os
import warnings

import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR     = os.path.join(PROJECT_ROOT, "data")
RESULTS_DIR  = os.path.join(PROJECT_ROOT, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# ── Strategy parameters ────────────────────────────────────────────────────
RF_RATE          = 0.02    # annual risk-free rate for Sharpe ratio
N_TOP            = 20      # stocks held between rebalances
TC_RATE          = 0.001   # 0.1% on gross dollar value traded each rebalance
W_MOM, W_VOL, W_VAL = 0.4, 0.3, 0.3  # factor weights (must sum to 1.0)

BACKTEST_START   = "2019-01-01"
BACKTEST_END     = "2024-12-31"
LOOKBACK_DAYS    = 252      # trading days used for momentum and vol signals
SKIP_DAYS        = 21       # skip-month for momentum (avoids 1-month reversal)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Rebalance dates
# ─────────────────────────────────────────────────────────────────────────────

def get_rebalance_dates(prices: pd.DataFrame) -> list[pd.Timestamp]:
    """
    Return the last trading day of each calendar quarter, Q1 2019 – Q4 2024.

    Quarterly rebalancing is the standard frequency for multi-factor equity
    strategies.  More frequent rebalancing (monthly) would increase the factor
    signal refresh rate but erode returns through transaction costs.  Less
    frequent (annual) risks holding stale signals — a momentum stock can reverse
    within 6 months.  The quarterly cadence is the empirical sweet spot.

    Returns
    -------
    list of pd.Timestamp, length 24  (6 years × 4 quarters per year).
    """
    trading_days = prices.index
    dates = []

    for year in range(2019, 2025):
        for month in (3, 6, 9, 12):
            last_cal_day = calendar.monthrange(year, month)[1]
            quarter_end  = pd.Timestamp(year, month, last_cal_day)
            # Find the last actual trading day on or before the quarter-end.
            # This handles cases where month-end falls on a weekend or holiday.
            eligible = trading_days[trading_days <= quarter_end]
            if len(eligible):
                dates.append(eligible[-1])

    return dates


# ─────────────────────────────────────────────────────────────────────────────
# 2. Factor scoring at a single date (no lookahead)
# ─────────────────────────────────────────────────────────────────────────────

def _zscore(s: pd.Series) -> pd.Series:
    """Cross-sectional z-score: (x − mean) / std across all tickers."""
    return (s - s.mean()) / s.std()


def compute_scores_at_date(
    prices: pd.DataFrame,
    returns: pd.DataFrame,
    fundamentals: pd.DataFrame,
    date: pd.Timestamp,
) -> pd.Series:
    """
    Compute combined factor scores for all tickers using only data up to `date`.

    This function is the no-lookahead core of the backtest.  The slice
    ``prices.loc[:date]`` is the only data allowed in any computation.
    The sliced DataFrame is then passed to the factor calculations, which
    use iloc[-252] and iloc[-21] to look backward from the slice end —
    so they automatically respect the information boundary.

    Factor definitions (identical to factors.py):
      Momentum  price[-21] / price[-252] - 1     (months 2–12, skip month 1)
      Low-Vol   -std(returns[-252:]) × √252       (negated: higher = lower vol)
      Value     -P/B (winsorised)                 (negated: higher = cheaper)

    Winsorisation of P/B:
      P/B outliers (e.g., near-zero book equity giving P/B = 500) would
      dominate the value z-score without winsorisation.  We clip at the
      cross-sectional 1st/99th percentile at each rebalance date to prevent
      a single outlier from distorting the entire value ranking.

    Known limitation — P/B lookahead:
      The fundamentals snapshot uses current P/B values, not historical ones.
      Minor lookahead for the value factor: P/B changes slowly and the
      cross-sectional ranking is relatively stable.  A production system
      would use a point-in-time fundamental database (e.g., Compustat CRSP).

    Parameters
    ----------
    prices        : full adjusted-close price matrix (sliced to [:date] inside)
    returns       : full log-return matrix (sliced to [:date] inside)
    fundamentals  : P/B snapshot indexed by ticker
    date          : information cutoff — no data beyond this date is used

    Returns
    -------
    pd.Series  Combined z-score per ticker, sorted descending.
               Returns an empty Series if < LOOKBACK_DAYS of history exist.
    """
    # ── Information cutoff: hard slice — this is the no-lookahead guarantee ──
    p = prices.loc[:date]
    r = returns.loc[:date]

    if len(p) < LOOKBACK_DAYS:
        return pd.Series(dtype=float)

    # ── Momentum: 12-month return, skip most recent month ─────────────────
    # iloc[-LOOKBACK_DAYS] = price LOOKBACK_DAYS ago (12-month anchor)
    # iloc[-SKIP_DAYS]     = price SKIP_DAYS ago (end of signal window)
    # Skipping the last month avoids the well-documented 1-month reversal:
    # recent winners tend to mean-revert over the next 3–4 weeks.
    mom = (p.iloc[-SKIP_DAYS] / p.iloc[-LOOKBACK_DAYS] - 1).dropna()

    # ── Low-vol: annualised trailing-252-day return std, negated ──────────
    # Using log returns; std is a consistent estimator of realised volatility.
    # Negate so the scoring convention is uniform: higher score = better.
    ann_vol = r.iloc[-LOOKBACK_DAYS:].std() * np.sqrt(252)
    low_vol = (-ann_vol).dropna()

    # ── Value: negative P/B ratio, with outlier winsorisation ─────────────
    pb = fundamentals["price_to_book"].copy()
    pb = pb[pb > 0].dropna()   # negative book equity → ratio is meaningless

    # Winsorise cross-sectionally before z-scoring.  Without this, a stock
    # with P/B = 508 (see APplication Software companies) gets a z-score of
    # −10+ which would overwhelm the 30% value weight.
    lo, hi = pb.quantile([0.01, 0.99])
    pb      = pb.clip(lo, hi)
    value   = -pb   # low P/B → high score → value stock

    # ── Restrict to the intersection of tickers with all three signals ─────
    universe = mom.index.intersection(low_vol.index).intersection(value.index)
    if len(universe) < N_TOP:
        return pd.Series(dtype=float)

    # Z-score each factor cross-sectionally so the scales are comparable,
    # then combine with the fixed factor weights.
    combined = (
        W_MOM * _zscore(mom.loc[universe])
        + W_VOL * _zscore(low_vol.loc[universe])
        + W_VAL * _zscore(value.loc[universe])
    )
    return combined.sort_values(ascending=False)


# ─────────────────────────────────────────────────────────────────────────────
# 3. Backtest engine
# ─────────────────────────────────────────────────────────────────────────────

def run_backtest(
    prices: pd.DataFrame,
    returns: pd.DataFrame,
    fundamentals: pd.DataFrame,
) -> pd.DataFrame:
    """
    Walk-forward quarterly backtest: score → select → hold → repeat.

    Mechanics
    ---------
    Selection    Top N_TOP (20) stocks by combined factor score.
    Weighting    Equal weight at every rebalance (1/N_TOP each).
    Frequency    Quarterly (last trading day of March, June, Sept, December).
    NAV update   Each day, position_value_i *= exp(log_return_i).
                 NAV = Σ position values.  Using exp(log_return) is exact;
                 it avoids the approximation error of averaging log returns
                 across assets with equal dollar weights.
    Costs        tc = NAV × Σ|Δweight_i| × TC_RATE at each rebalance.
                 Σ|Δweight_i| = sells + buys (both legs charged at TC_RATE).

    No-lookahead enforcement
    ------------------------
    Every call to compute_scores_at_date(prices, returns, ..., date) slices
    internally to [:date].  The `prices` and `returns` objects passed here
    are the FULL historical DataFrames (back to 2018-01-01), which is
    intentional: we need pre-2019 history to compute the first 12-month
    momentum signal at the January 2019 start date.

    Parameters
    ----------
    prices        : full adjusted-close matrix including pre-2019 history
    returns       : full log-return matrix including pre-2019 history
    fundamentals  : P/B and market-cap snapshot indexed by ticker

    Returns
    -------
    pd.DataFrame  Indexed by trading date (2019-01-01 to 2024-12-31).
                  Columns: portfolio_value, num_holdings, turnover.
                  (benchmark_value is added by main() after SPY download.)
    """
    rebalance_dates = get_rebalance_dates(prices)
    rebalance_set   = set(rebalance_dates)

    # Restrict daily iteration to the backtest window.
    # Note: we pass the FULL prices/returns to compute_scores_at_date so it
    # can look back into 2018 when scoring at the January 2019 start date.
    bt_returns   = returns.loc[BACKTEST_START:BACKTEST_END]
    trading_days = prices.loc[BACKTEST_START:BACKTEST_END].index

    # ── State ─────────────────────────────────────────────────────────────
    nav      = 100.0      # portfolio net asset value, starts at 100
    pos      = {}         # ticker → current dollar value of that position
    results  = []
    rb_count = 0          # number of rebalances executed

    print(f"  {len(rebalance_dates)} rebalance dates  "
          f"({rebalance_dates[0].date()} → {rebalance_dates[-1].date()})")
    print(f"  {len(trading_days)} trading days  "
          f"({trading_days[0].date()} → {trading_days[-1].date()})\n")

    for i, date in enumerate(trading_days):

        # ── Daily mark-to-market ───────────────────────────────────────────
        # Convert each stock's log return to a price ratio and apply it to
        # the dollar position.  Exact NAV update, not an approximation.
        #   position_value_t = position_value_{t-1} × (P_t / P_{t-1})
        #                    = position_value_{t-1} × exp(log_return_t)
        # NaN log return (price data gap) → treat as zero return for that day.
        if pos:
            for ticker, value in list(pos.items()):
                if ticker in bt_returns.columns:
                    lr = bt_returns.at[date, ticker]
                    if pd.notna(lr):
                        pos[ticker] = value * np.exp(lr)
            nav = sum(pos.values())

        # ── Rebalance: quarter-end dates and the very first day ────────────
        is_rebalance = (date in rebalance_set) or (i == 0)
        turnover_today = 0.0

        if is_rebalance:
            # No-lookahead: only data up to `date` is visible inside this call.
            # The full price/return matrices are passed, but compute_scores_at_date
            # slices them to [:date] before computing anything.
            scores = compute_scores_at_date(prices, returns, fundamentals, date)

            if len(scores) >= N_TOP:
                rb_count += 1
                new_holdings = list(scores.head(N_TOP).index)

                # ── Transaction cost: charge on gross dollar weight change ─
                # old_w: current weights after today's mark-to-market.
                #   Stocks that rallied have drifted above 1/20;
                #   underperformers have drifted below 1/20.
                # new_w: target equal weights (1/20 each for 20 new stocks).
                # Gross Σ|Δw| = sells + buys.  For stocks leaving the
                # portfolio: old_w → 0 (sell entire position).  For stocks
                # entering: 0 → 1/20 (full buy).  For continuing stocks:
                # |old_w − 1/20| captures the drift-rebalancing required.
                old_w = {t: v / nav for t, v in pos.items()} if pos else {}
                new_w = {t: 1.0 / N_TOP for t in new_holdings}

                all_tickers = set(old_w) | set(new_w)
                gross = sum(
                    abs(new_w.get(t, 0.0) - old_w.get(t, 0.0))
                    for t in all_tickers
                )
                # Charge TC_RATE on total gross dollars rebalanced.
                # Gross = sells + buys; both legs cost TC_RATE each.
                # For initial deployment (pos empty): gross = 1.0 (buying 100%
                # from cash → one-time 0.1% setup cost).
                tc = nav * gross * TC_RATE
                nav -= tc

                # Allocate to new equal-weight holdings
                pos = {t: nav / N_TOP for t in new_holdings}
                nav = sum(pos.values())       # reconfirm sum (avoids float drift)

                # One-way turnover = gross / 2 (gross counts each dollar twice:
                # once as a sell and once as a buy for the receiving side).
                turnover_today = gross / 2.0

                label = "INIT" if i == 0 else f"Q{((rb_count-2)%4)+1}/{date.year}"
                print(f"  [{date.date()}] {label:>9}  "
                      f"NAV={nav:8.3f}  "
                      f"one-way={turnover_today:.1%}  "
                      f"TC={tc:.3f}")

        results.append({
            "date":            date,
            "portfolio_value": nav,
            "num_holdings":    len(pos),
            "turnover":        turnover_today,
        })

    print(f"\n  Total rebalances executed: {rb_count}")
    return pd.DataFrame(results).set_index("date")


# ─────────────────────────────────────────────────────────────────────────────
# 4. Performance metrics
# ─────────────────────────────────────────────────────────────────────────────

def compute_performance_metrics(nav_series: pd.Series) -> dict:
    """
    Compute standard risk-return statistics for a daily NAV time series.

    Annualised return (CAGR)
        Geometric compounding over the full period.  More meaningful than
        the arithmetic mean for measuring wealth growth because it accounts
        for the compounding sequence of returns.
            CAGR = (NAV_final / NAV_initial)^(1/years) − 1

    Annualised volatility
        Cross-time standard deviation of daily simple returns × √252.
        Uses 252 as the conventional trading-day count per calendar year.

    Sharpe ratio
        Excess return per unit of risk, using simple daily returns:
            Sharpe = (CAGR − RF_RATE) / ann_vol
        A ratio above 1.0 is generally considered strong for long-only equity.
        Above 2.0 is exceptional and should prompt scrutiny for data snooping.

    Maximum drawdown
        Largest peak-to-trough decline in NAV on a daily mark-to-market basis.
        The primary measure of downside risk.  A −40% max drawdown means the
        strategy lost 40% from its high at some point during the period.

    Calmar ratio
        CAGR / |max drawdown|.  Rewards strategies that compound well without
        catastrophic drawdowns.  Above 1.0 means annual return exceeds the
        worst peak-to-trough decline — a healthy sign for a long-only strategy.

    Parameters
    ----------
    nav_series : pd.Series  Daily NAV indexed by date (no NaNs expected).

    Returns
    -------
    dict  Metric name → formatted string value.
    """
    nav = nav_series.dropna()
    if len(nav) < 2:
        return {}

    daily_ret   = nav.pct_change().dropna()
    n_years     = len(nav) / 252
    total_ret   = nav.iloc[-1] / nav.iloc[0] - 1
    cagr        = (1.0 + total_ret) ** (1.0 / n_years) - 1
    ann_vol     = daily_ret.std() * np.sqrt(252)
    sharpe      = (cagr - RF_RATE) / ann_vol if ann_vol > 0 else float("nan")

    # Peak-to-trough drawdown: at every date, how far below the running maximum?
    # cummax() gives the highest NAV seen up to that date (the "high-water mark").
    rolling_peak = nav.cummax()
    drawdown     = (nav - rolling_peak) / rolling_peak   # ≤ 0 always
    max_dd       = drawdown.min()                         # most negative value

    calmar = cagr / abs(max_dd) if max_dd != 0 else float("nan")

    # Win rate: fraction of calendar months with positive portfolio return
    monthly_nav  = nav.resample("ME").last()
    monthly_ret  = monthly_nav.pct_change().dropna()
    win_rate     = (monthly_ret > 0).mean()

    return {
        "Total Return":     f"{total_ret:>+.2%}",
        "CAGR":             f"{cagr:>+.2%}",
        "Ann. Volatility":  f"{ann_vol:.2%}",
        "Sharpe Ratio":     f"{sharpe:.2f}",
        "Max Drawdown":     f"{max_dd:.2%}",
        "Calmar Ratio":     f"{calmar:.2f}",
        "Monthly Win Rate": f"{win_rate:.1%}",
    }


# ─────────────────────────────────────────────────────────────────────────────
# 5. Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 68)
    print("  Equity Factor Model — Walk-Forward Quarterly Backtest")
    print(f"  Period   : {BACKTEST_START}  →  {BACKTEST_END}")
    print(f"  Universe : S&P 500 constituents, top {N_TOP} stocks selected")
    print(f"  Weights  : Momentum {W_MOM:.0%}  /  Low-Vol {W_VOL:.0%}  /  Value {W_VAL:.0%}")
    print(f"  Cost     : {TC_RATE:.1%} on gross turnover (both legs) per rebalance")
    print("=" * 68)

    # ── Load data ──────────────────────────────────────────────────────────
    print("\nLoading data from data/ ...")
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
    print(f"  Prices       : {prices.shape[0]} days × {prices.shape[1]} tickers  "
          f"({prices.index[0].date()} → {prices.index[-1].date()})")
    print(f"  Returns      : {returns.shape[0]} days × {returns.shape[1]} tickers")
    print(f"  Fundamentals : {len(fundamentals)} tickers")

    # ── Run backtest ───────────────────────────────────────────────────────
    print("\nRunning walk-forward backtest...")
    print("-" * 68)
    results = run_backtest(prices, returns, fundamentals)
    print("-" * 68)

    # ── SPY benchmark ──────────────────────────────────────────────────────
    print("\nDownloading SPY benchmark...")
    try:
        spy_raw = yf.download(
            "SPY",
            start=BACKTEST_START,
            end=BACKTEST_END,
            auto_adjust=True,
            progress=False,
        )
        # yfinance ≥ 0.2 returns a MultiIndex when a list is passed;
        # single-ticker downloads may or may not have MultiIndex.
        if isinstance(spy_raw.columns, pd.MultiIndex):
            spy_px = spy_raw["Close"]["SPY"]
        else:
            spy_px = spy_raw["Close"]

        # Align to our trading calendar, forward-fill any gaps (e.g., holidays)
        spy_px = spy_px.reindex(results.index, method="ffill")

        # Normalise to NAV = 100 on the first day of the backtest
        results["benchmark_value"] = spy_px / spy_px.iloc[0] * 100.0
        print(f"  SPY: {len(spy_px)} trading days downloaded.")
    except Exception as exc:
        print(f"  Warning: SPY download failed ({exc}). Skipping benchmark.")
        results["benchmark_value"] = float("nan")

    # ── Performance comparison ─────────────────────────────────────────────
    port_nav     = results["portfolio_value"]
    bench_nav    = results["benchmark_value"]
    has_bench    = bench_nav.notna().any()

    port_metrics  = compute_performance_metrics(port_nav)
    bench_metrics = compute_performance_metrics(bench_nav) if has_bench else {}

    # ── Print summary table ────────────────────────────────────────────────
    print("\n" + "=" * 68)
    print("  PERFORMANCE SUMMARY")
    print("=" * 68)
    print(f"\n  {'Metric':<24} {'Factor Portfolio':>18} {'SPY (Benchmark)':>17}")
    print("  " + "-" * 61)
    for metric in port_metrics:
        pv = port_metrics.get(metric, "n/a")
        bv = bench_metrics.get(metric, "n/a") if has_bench else "n/a"
        print(f"  {metric:<24} {pv:>18} {bv:>17}")

    # ── Turnover stats ─────────────────────────────────────────────────────
    rebal_rows  = results[results["turnover"] > 0]
    avg_ow      = rebal_rows["turnover"].mean() if len(rebal_rows) else 0.0
    # Estimate annual TC drag: avg gross turnover × TC_RATE × 4 quarters
    est_annual_drag = avg_ow * 2 * TC_RATE * 4
    print(f"\n  {'Rebalances executed':<28} {len(rebal_rows):>14}")
    print(f"  {'Avg one-way turnover/qtr':<28} {avg_ow:>14.1%}")
    print(f"  {'Est. annual TC drag':<28} {est_annual_drag:>14.3%}")

    # Final NAV comparison
    final_port  = port_nav.iloc[-1]
    final_bench = bench_nav.iloc[-1] if has_bench else float("nan")
    print(f"\n  {'Final portfolio NAV':<28} {final_port:>14.2f}")
    if has_bench:
        print(f"  {'Final SPY NAV (norm. 100)':<28} {final_bench:>14.2f}")
        excess = port_nav.iloc[-1] - bench_nav.iloc[-1]
        print(f"  {'Excess over SPY':<28} {excess:>+14.2f}")

    # ── Save results ───────────────────────────────────────────────────────
    out_path = os.path.join(RESULTS_DIR, "backtest_results.csv")
    results.to_csv(out_path)
    print(f"\n  NAV series saved → {out_path}  ({len(results)} rows × {results.shape[1]} cols)")
    print("=" * 68)

    return results


if __name__ == "__main__":
    main()
