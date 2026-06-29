"""
data_loader.py — S&P 500 equity data pipeline.

Scrapes the S&P 500 constituent list from Wikipedia, downloads adjusted
close prices and fundamental data (market cap, price-to-book) from
Yahoo Finance, and persists everything to the data/ directory as CSVs.
"""

import io
import os
import time
import warnings
import requests
import pandas as pd
import yfinance as yf
from bs4 import BeautifulSoup

warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
os.makedirs(DATA_DIR, exist_ok=True)

START_DATE = "2018-01-01"
END_DATE   = "2024-12-31"


# ── 1. Ticker list ─────────────────────────────────────────────────────────

def scrape_sp500_tickers() -> list[str]:
    """
    Fetch the current S&P 500 constituent list from the Wikipedia page
    'List of S&P 500 companies'.

    Wikipedia is the most reliably formatted public source for the full
    constituent table; the first <table> on the page contains Symbol,
    Security, GICS sector, etc.  We clean the tickers so they work with
    yfinance (BRK.B → BRK-B, BF.B → BF-B).

    Returns
    -------
    list[str]
        Sorted list of cleaned ticker symbols.
    """
    print("[1/4] Scraping S&P 500 ticker list from Wikipedia...")
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    resp = requests.get(url, timeout=30,
                        headers={"User-Agent": "equity-factor-model/1.0"})
    resp.raise_for_status()

    soup = BeautifulSoup(resp.text, "html.parser")
    table = soup.find("table", {"id": "constituents"})
    df = pd.read_html(io.StringIO(str(table)))[0]

    tickers = (
        df["Symbol"]
        .str.strip()
        .str.replace(".", "-", regex=False)
        .sort_values()
        .tolist()
    )

    # Save the full constituent table for reference
    out_path = os.path.join(DATA_DIR, "sp500_constituents.csv")
    df.to_csv(out_path, index=False)
    print(f"    -> {len(tickers)} tickers found. Saved constituent table to {out_path}")
    return tickers


# ── 2. Adjusted close prices ───────────────────────────────────────────────

def download_prices(tickers: list[str]) -> pd.DataFrame:
    """
    Download daily adjusted close prices for all tickers over the full
    study window using yfinance's batch downloader.

    Adjusted close incorporates splits and dividends, making it the
    correct series for return calculations.  The batch call is far faster
    than per-ticker calls (one HTTP request per group of ~100 tickers).

    Parameters
    ----------
    tickers : list[str]
        Cleaned ticker symbols (dots replaced with dashes).

    Returns
    -------
    pd.DataFrame
        Date-indexed DataFrame; columns are ticker symbols.  Tickers with
        no data in the window are dropped.
    """
    print(f"\n[2/4] Downloading adjusted close prices ({START_DATE} → {END_DATE})...")
    print(f"    Fetching {len(tickers)} tickers in batches...")

    raw = yf.download(
        tickers,
        start=START_DATE,
        end=END_DATE,
        auto_adjust=True,
        progress=True,
        threads=True,
    )

    # yfinance returns a MultiIndex when multiple tickers are requested
    if isinstance(raw.columns, pd.MultiIndex):
        prices = raw["Close"]
    else:
        prices = raw[["Close"]]
        prices.columns = tickers[:1]

    prices = prices.dropna(axis=1, how="all")

    out_path = os.path.join(DATA_DIR, "prices_adj_close.csv")
    prices.to_csv(out_path)
    print(f"    -> Price matrix shape: {prices.shape}  (dates × tickers)")
    print(f"    -> Saved to {out_path}")
    return prices


# ── 3. Fundamental data ────────────────────────────────────────────────────

def download_fundamentals(tickers: list[str],
                          batch_size: int = 50,
                          sleep_sec: float = 0.3) -> pd.DataFrame:
    """
    Pull market cap and price-to-book ratio for each ticker from the
    Yahoo Finance info endpoint via yfinance's Ticker.fast_info and
    Ticker.info dictionaries.

    Market cap and P/B are point-in-time snapshots (today's values) rather
    than historical time series.  They are used here to cross-sectionally
    rank stocks for factor construction, so a recent snapshot is sufficient
    for research purposes.

    We iterate in small batches and insert a short sleep between them to
    avoid rate-limiting.

    Parameters
    ----------
    tickers : list[str]
        Cleaned ticker symbols.
    batch_size : int
        Number of tickers to process before printing a progress update.
    sleep_sec : float
        Seconds to wait between individual ticker requests.

    Returns
    -------
    pd.DataFrame
        One row per ticker with columns: ticker, market_cap, price_to_book.
    """
    print(f"\n[3/4] Downloading fundamental data (market cap, P/B) for {len(tickers)} tickers...")
    print("    This may take a few minutes due to per-ticker API calls...")

    records = []
    failed  = []

    for i, ticker in enumerate(tickers, 1):
        try:
            t = yf.Ticker(ticker)
            info = t.fast_info          # lightweight; much faster than .info

            market_cap = getattr(info, "market_cap", None)

            # price_to_book is not in fast_info — fall back to full .info
            pb = None
            try:
                full_info = t.info
                pb = full_info.get("priceToBook", None)
            except Exception:
                pass

            records.append({
                "ticker":        ticker,
                "market_cap":    market_cap,
                "price_to_book": pb,
            })
        except Exception as exc:
            failed.append(ticker)
            records.append({"ticker": ticker, "market_cap": None, "price_to_book": None})

        if i % batch_size == 0 or i == len(tickers):
            pct = 100 * i / len(tickers)
            print(f"    Progress: {i}/{len(tickers)} ({pct:.0f}%) — "
                  f"{len(failed)} failed so far")

        time.sleep(sleep_sec)

    df = pd.DataFrame(records).set_index("ticker")

    out_path = os.path.join(DATA_DIR, "fundamentals.csv")
    df.to_csv(out_path)
    coverage = df["market_cap"].notna().sum()
    print(f"    -> Market cap coverage: {coverage}/{len(tickers)} tickers")
    print(f"    -> Saved to {out_path}")
    if failed:
        print(f"    -> Tickers with no data: {failed[:10]}{'...' if len(failed) > 10 else ''}")
    return df


# ── 4. Returns ─────────────────────────────────────────────────────────────

def compute_and_save_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Compute daily log returns from the adjusted close price matrix and
    save them alongside the raw prices.

    Log returns are additive over time and more statistically tractable
    than simple returns for multi-period analysis.

    Parameters
    ----------
    prices : pd.DataFrame
        Adjusted close price matrix (dates × tickers).

    Returns
    -------
    pd.DataFrame
        Daily log-return matrix with the same shape as prices (first row
        is NaN after the diff).
    """
    import numpy as np
    print("\n[4/4] Computing daily log returns...")

    log_returns = np.log(prices / prices.shift(1)).dropna(how="all")

    out_path = os.path.join(DATA_DIR, "log_returns.csv")
    log_returns.to_csv(out_path)
    print(f"    -> Returns matrix shape: {log_returns.shape}")
    print(f"    -> Saved to {out_path}")
    return log_returns


# ── Main ───────────────────────────────────────────────────────────────────

def main():
    """
    Orchestrate the full data download pipeline and print a summary.
    """
    print("=" * 60)
    print("  Equity Factor Model — Data Loader")
    print(f"  Study window : {START_DATE}  →  {END_DATE}")
    print(f"  Output dir   : {DATA_DIR}")
    print("=" * 60)

    tickers      = scrape_sp500_tickers()
    prices       = download_prices(tickers)
    fundamentals = download_fundamentals(tickers)
    log_returns  = compute_and_save_returns(prices)

    print("\n" + "=" * 60)
    print("  Pipeline complete. Files written:")
    for fname in sorted(os.listdir(DATA_DIR)):
        fpath = os.path.join(DATA_DIR, fname)
        size_kb = os.path.getsize(fpath) / 1024
        print(f"    {fname:<35}  {size_kb:>8.1f} KB")
    print("=" * 60)

    return {
        "tickers":      tickers,
        "prices":       prices,
        "fundamentals": fundamentals,
        "log_returns":  log_returns,
    }


if __name__ == "__main__":
    main()
