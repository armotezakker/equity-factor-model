"""
factors.py — Equity factor construction for the S&P 500 factor model.

Three factors are computed:
  Momentum  — stocks that have risen over the past year tend to keep rising
  Low-Vol   — low-volatility stocks earn risk-adjusted returns that beat theory
  Value     — cheap stocks (low P/B) tend to outperform expensive ones

Each factor is scored so that a higher number always means "more desirable",
then z-score normalised before combining into a weighted composite.
"""

import os
import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")


# ── 1. Momentum ────────────────────────────────────────────────────────────

def compute_momentum(prices: pd.DataFrame) -> pd.Series:
    """
    Compute the standard cross-sectional momentum factor (Jegadeesh & Titman 1993).

    Definition: the cumulative return from 12 months ago to 1 month ago.
    We deliberately skip the most recent month (the "skip-month") because
    very recent returns exhibit short-term reversal — winners over the past
    week tend to mean-revert.  Using months 2–12 isolates the intermediate-
    horizon momentum that persists for 3–12 months.

    Implementation:
      - Use daily prices; assume ~21 trading days per calendar month.
      - 12-month lookback  = 252 trading days
      - 1-month skip       = 21  trading days
      - Momentum return    = price[-21] / price[-252] - 1

    Parameters
    ----------
    prices : pd.DataFrame
        Adjusted close price matrix (dates as index, tickers as columns).

    Returns
    -------
    pd.Series
        Momentum score per ticker.  Higher = stronger recent trend.
        NaN for tickers with fewer than 252 days of history.
    """
    if len(prices) < 252:
        raise ValueError("Need at least 252 trading days to compute 12-month momentum.")

    # Price 252 days ago (start of the 12-month window)
    price_12m_ago = prices.iloc[-252]
    # Price 21 days ago (end of window — skip the most recent month)
    price_1m_ago  = prices.iloc[-21]

    momentum = price_1m_ago / price_12m_ago - 1

    # Drop tickers where either anchor price was NaN (insufficient history)
    momentum = momentum.dropna()
    print(f"  Momentum: {len(momentum)} tickers scored  "
          f"(mean={momentum.mean():.2%}, std={momentum.std():.2%})")
    return momentum


# ── 2. Low-Volatility ──────────────────────────────────────────────────────

def compute_volatility(returns: pd.DataFrame) -> pd.Series:
    """
    Compute the low-volatility factor (Ang et al. 2006, Baker et al. 2011).

    The low-volatility anomaly: stocks with lower historical return volatility
    earn higher risk-adjusted returns than high-volatility stocks, which
    contradicts the CAPM prediction that more risk should bring more reward.

    Definition: annualised standard deviation of daily log returns over the
    trailing 252 trading days (~1 year).

    We return the NEGATIVE of volatility so that the score convention is
    uniform: a higher score always means "more attractive" regardless of
    which factor you're looking at.  The calling code in compute_combined_score()
    can then combine signals with a plain weighted average.

    Parameters
    ----------
    returns : pd.DataFrame
        Daily log-return matrix (dates as index, tickers as columns).

    Returns
    -------
    pd.Series
        Low-volatility score per ticker.  Higher (less negative) = lower vol.
        NaN for tickers with fewer than 252 observations.
    """
    if len(returns) < 252:
        raise ValueError("Need at least 252 trading days to compute trailing vol.")

    # Use the most recent 252 trading days; multiply by sqrt(252) to annualise
    trailing = returns.iloc[-252:]
    ann_vol = trailing.std() * np.sqrt(252)

    # Negate: we want high score = low volatility = good
    low_vol_score = -ann_vol

    low_vol_score = low_vol_score.dropna()
    print(f"  Low-Vol : {len(low_vol_score)} tickers scored  "
          f"(median ann_vol={(-low_vol_score).median():.2%})")
    return low_vol_score


# ── 3. Value ───────────────────────────────────────────────────────────────

def compute_value(fundamentals: pd.DataFrame) -> pd.Series:
    """
    Compute the value factor using the price-to-book (P/B) ratio
    (Fama & French 1992 — the 'HML' high-minus-low book-to-market factor).

    Value investing rests on the empirical observation that stocks trading at
    low multiples of book value (cheap) tend to outperform stocks trading at
    high multiples (expensive) over 3–5 year horizons.

    We use P/B rather than B/P (book-to-market) because yfinance reports it
    directly.  The transformation is equivalent: low P/B → high B/P → value.

    Data-cleaning decisions:
      - Negative P/B arises when book equity is negative (e.g., companies that
        have bought back shares aggressively or accumulated large losses).
        Negative book equity makes the ratio meaningless as a valuation metric,
        so we drop those observations rather than let them contaminate the score.
      - Zero P/B is also dropped (data error / unavailable).

    We return the NEGATIVE of P/B so that higher score = cheaper = better value,
    consistent with the sign convention used throughout this module.

    Parameters
    ----------
    fundamentals : pd.DataFrame
        DataFrame with index = ticker, columns including 'price_to_book'.

    Returns
    -------
    pd.Series
        Value score per ticker.  Higher = cheaper relative to book value.
    """
    pb = fundamentals["price_to_book"].copy()

    # Drop missing, zero, and negative P/B — none are meaningful value signals
    original_count = pb.notna().sum()
    pb = pb[pb > 0].dropna()
    dropped = original_count - len(pb)
    if dropped > 0:
        print(f"  Value   : dropped {dropped} tickers with missing/negative/zero P/B")

    # Negate: low P/B → high score → attractive value stock
    value_score = -pb

    print(f"  Value   : {len(value_score)} tickers scored  "
          f"(median P/B={pb.median():.2f}x, range [{pb.min():.2f}, {pb.max():.2f}])")
    return value_score


# ── 4. Combined score ──────────────────────────────────────────────────────

def compute_combined_score(
    momentum: pd.Series,
    volatility: pd.Series,
    value: pd.Series,
    w_mom: float = 0.4,
    w_vol: float = 0.3,
    w_val: float = 0.3,
) -> pd.Series:
    """
    Combine the three factor scores into a single composite ranking.

    Before combining, each factor is z-score normalised across the cross-section:

        z = (x - mean(x)) / std(x)

    Without this step, the factor with the largest numerical variance dominates
    the composite regardless of weights.  Raw scales differ wildly: momentum
    lives in ~[-1, +3], volatility in [-0.8, -0.1], value in [-100, -0.1].

    After normalisation the composite is:

        score = w_mom * z_mom + w_vol * z_vol + w_val * z_val

    Default weights (0.4 / 0.3 / 0.3) reflect a modest tilt toward momentum,
    which historically has the strongest and most consistent signal, while
    diversifying across low-vol (defensive) and value (mean-reversion) signals.

    Parameters
    ----------
    momentum   : pd.Series  Momentum scores from compute_momentum().
    volatility : pd.Series  Low-vol scores from compute_volatility().
    value      : pd.Series  Value scores from compute_value().
    w_mom      : float      Weight on momentum factor (default 0.40).
    w_vol      : float      Weight on low-vol factor  (default 0.30).
    w_val      : float      Weight on value factor    (default 0.30).

    Returns
    -------
    pd.Series
        Composite score per ticker, sorted descending.
        Only tickers present in ALL three factor series are included.
    """
    if abs(w_mom + w_vol + w_val - 1.0) > 1e-9:
        raise ValueError(f"Weights must sum to 1.0, got {w_mom + w_vol + w_val:.4f}")

    def zscore(s: pd.Series) -> pd.Series:
        return (s - s.mean()) / s.std()

    # Align on the intersection of tickers covered by all three factors
    common = momentum.index.intersection(volatility.index).intersection(value.index)
    print(f"\n  Universe: {len(common)} tickers have all three factor scores")

    z_mom = zscore(momentum.loc[common])
    z_vol = zscore(volatility.loc[common])
    z_val = zscore(value.loc[common])

    combined = w_mom * z_mom + w_vol * z_vol + w_val * z_val
    combined = combined.sort_values(ascending=False)

    return combined


# ── 5. Main ────────────────────────────────────────────────────────────────

def main():
    print("=" * 65)
    print("  Equity Factor Model — Factor Construction")
    print("=" * 65)

    # ── Load data ──────────────────────────────────────────────────────────
    print("\nLoading data...")
    prices       = pd.read_csv(os.path.join(DATA_DIR, "prices_adj_close.csv"),
                               index_col=0, parse_dates=True)
    returns      = pd.read_csv(os.path.join(DATA_DIR, "log_returns.csv"),
                               index_col=0, parse_dates=True)
    fundamentals = pd.read_csv(os.path.join(DATA_DIR, "fundamentals.csv"),
                               index_col=0)

    print(f"  Prices  : {prices.shape[0]} days × {prices.shape[1]} tickers  "
          f"({prices.index[0].date()} → {prices.index[-1].date()})")
    print(f"  Returns : {returns.shape[0]} days × {returns.shape[1]} tickers")
    print(f"  Fundamentals: {len(fundamentals)} tickers")

    # ── Compute factors ────────────────────────────────────────────────────
    print("\nComputing factors...")
    mom = compute_momentum(prices)
    vol = compute_volatility(returns)
    val = compute_value(fundamentals)

    # ── Combine ────────────────────────────────────────────────────────────
    combined = compute_combined_score(mom, vol, val)

    # ── Assemble output table ──────────────────────────────────────────────
    scores = pd.DataFrame({
        "momentum":      mom,
        "low_vol":       vol,
        "value":         val,
        "combined_score": combined,
    })

    # Re-attach readable columns for the display table
    # Momentum as a percentage; annualised vol (positive); P/B ratio
    ann_vol   = returns.iloc[-252:].std() * np.sqrt(252)
    pb        = fundamentals["price_to_book"]

    display_cols = pd.DataFrame({
        "Momentum 12M":  mom.map("{:.1%}".format),
        "Ann Vol":       ann_vol.map("{:.1%}".format),
        "P/B Ratio":     pb.map(lambda x: f"{x:.2f}x" if pd.notna(x) else "n/a"),
        "Combined Score": combined.map("{:.4f}".format),
    })

    top20 = combined.head(20).index
    print("\n" + "=" * 65)
    print("  Top 20 Stocks by Combined Factor Score")
    print(f"  (weights: momentum=40%, low-vol=30%, value=30%)")
    print("=" * 65)
    print(f"\n{'Rank':<5} {'Ticker':<8} {'Momentum 12M':>13} "
          f"{'Ann Vol':>9} {'P/B':>8} {'Score':>8}")
    print("-" * 55)
    for rank, ticker in enumerate(top20, 1):
        m   = f"{mom.get(ticker, float('nan')):.1%}" if ticker in mom.index else "n/a"
        v   = f"{-vol.get(ticker, float('nan')):.1%}" if ticker in vol.index else "n/a"
        p   = f"{pb.get(ticker, float('nan')):.2f}x"  if ticker in pb.index and pd.notna(pb.get(ticker)) else "n/a"
        sc  = f"{combined[ticker]:.4f}"
        print(f"{rank:<5} {ticker:<8} {m:>13} {v:>9} {p:>8} {sc:>8}")

    # ── Save ───────────────────────────────────────────────────────────────
    out_path = os.path.join(DATA_DIR, "factor_scores.csv")
    scores.to_csv(out_path)
    print(f"\n  Full scores saved to {out_path}  ({len(scores)} tickers)")
    print("=" * 65)

    return scores, combined


if __name__ == "__main__":
    main()
