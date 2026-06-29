# Equity Factor Model: S&P 500 Multi-Factor Strategy

## Overview

I wanted to know whether three classic equity factors (momentum, low volatility, and value) can beat the S&P 500 when you run them together as a systematic strategy. The backtest covers 2019 through 2024, rebalances quarterly, and picks the top 20 S&P 500 stocks by a weighted composite score each quarter.

The combined portfolio did beat SPY by about 4.6 percentage points per year. But the factor attribution was the part that caught my attention. Momentum run in isolation over this period was not just good. It was exceptional in a way that made the multi-factor combination look like the wrong call.

## Strategy

Each stock gets a composite score from three signals. The top 20 by score are held at equal weight between quarterly rebalances.

**Momentum** measures how much a stock rose over the trailing 12 months, skipping the most recent month. I skip the last month because very short-term winners tend to pull back slightly before momentum resumes. The definition follows Jegadeesh and Titman (1993).

**Low volatility** ranks stocks by trailing 1-year annualized standard deviation, lowest first. The counterintuitive finding in the literature (Baker et al. 2011) is that lower-risk stocks have historically earned better risk-adjusted returns than CAPM predicts. I negate the raw score so "higher is better" stays consistent across all three signals.

**Value** uses price-to-book. Low P/B means cheap relative to book value. I drop stocks with negative P/B (negative book equity makes the ratio meaningless) and winsorize at the 1st and 99th percentile before scoring, to keep one outlier from distorting the whole ranking.

Before mixing the three signals, each one is z-scored across the available universe that quarter. Without that normalization, the raw numerical ranges are so different that the weights would be fictitious.

| Factor | Weight | Signal |
|---|---|---|
| Momentum | 40% | 12-month return, skip most recent month |
| Low Volatility | 30% | Trailing 1-year annualized vol (inverted) |
| Value | 30% | Price-to-book ratio (inverted) |

## Results (2019-2024)

The backtest uses quarterly rebalancing, equal weighting, 0.1% transaction cost on gross turnover, and no lookahead bias. Price history goes back to 2018 to give a full 12-month lookback window for the first rebalance date.

| Strategy | CAGR | Total Return | Sharpe | Max Drawdown |
|---|---|---|---|---|
| Combined (3-Factor) | +21.8% | +225.9% | 0.78 | -40.8% |
| Momentum only | +39.7% | +641.0% | 1.19 | -39.0% |
| Low-Vol only | +8.1% | +59.1% | 0.35 | -35.8% |
| Value only | +10.5% | +81.9% | 0.37 | -43.8% |
| SPY (benchmark) | +17.2% | +158.4% | 0.77 | -33.7% |

The combined portfolio beat SPY. But when I ran attribution and isolated each factor, momentum alone produced +39.7% CAGR with a Sharpe of 1.19, better than the combined strategy on both measures. Low-vol and value each underperformed SPY, and blending them in pulled the composite well below where pure momentum would have finished.

The usual case for combining factors is that low correlations between signals reduce portfolio variance. That math holds. Over 2019-2024, though, the return drag from two underperforming factors was not compensated by meaningful risk reduction. The combined portfolio ended up with a deeper max drawdown (-40.8%) than SPY (-33.7%). Momentum carried the result; the other two factors were passengers.

A post-COVID recovery followed by an AI-driven tech surge created unusually persistent price trends for six years straight. That is an ideal environment for momentum and a punishing one for value and low-vol. A backtest from 2000 to 2010 would tell a very different story.

## Key Charts

`results/factor_model_results.png` is a 4-panel summary: cumulative NAV against SPY with shaded outperformance regions, portfolio drawdown over time, rolling 12-month Sharpe ratio, and a bar chart of the current top-15 stocks by composite score with bar color encoding momentum strength.

`results/factor_attribution.png` shows all five strategies (combined, each single factor, and SPY) on one cumulative NAV chart, plus a rolling 12-month return spread versus SPY for each single factor. The spread panel makes it easy to see exactly when each factor helped and when it hurt.

## How to Run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python src/data_loader.py    # downloads prices and fundamentals (~5-10 min)
python src/factors.py        # computes factor scores at end-of-sample
python src/backtest.py       # runs the walk-forward quarterly backtest
python src/plot.py           # generates the 4-panel results chart
python src/analysis.py       # single-factor attribution
```

Steps 2 through 5 read from `data/` and write to `data/` or `results/`. Only the data download step needs an internet connection.

## Project Structure

```
equity-factor-model/
+-- src/
|   +-- data_loader.py     # scrapes S&P 500 tickers, downloads prices and fundamentals
|   +-- factors.py         # computes momentum, low-vol, and value scores
|   +-- backtest.py        # walk-forward quarterly backtest engine
|   +-- plot.py            # 4-panel results chart
|   +-- analysis.py        # single-factor attribution and comparison
+-- data/
|   +-- prices_adj_close.csv
|   +-- log_returns.csv
|   +-- fundamentals.csv
|   +-- sp500_constituents.csv
|   +-- factor_scores.csv
+-- results/
|   +-- backtest_results.csv
|   +-- factor_attribution.csv
|   +-- factor_model_results.png
|   +-- factor_attribution.png
+-- requirements.txt
```

## Limitations

The biggest issue is survivorship bias. The constituent list is today's S&P 500, which means any stock removed between 2019 and 2024 (delisted, acquired, or cut for sustained underperformance) is missing. That inflates returns by an amount I cannot quantify without a point-in-time constituent history.

The -40.8% max drawdown is a real problem. Most institutional long-only mandates cap acceptable drawdown around -20% to -25%, and even SPY's -33.7% is painful to sit through. Running this strategy with real capital would need a risk overlay or position sizing rules that are not in this codebase.

Price-to-book has a structural problem in the current market. It was designed for businesses where book equity reflects replacement cost of physical capital. For tech, pharma, and software companies, most of the value is in intangibles that never appear on the balance sheet, so P/B ends up penalizing exactly the stocks that drove the market over this period. A more useful value factor would combine earnings yield, free cash flow yield, and EV/EBITDA alongside P/B.

The P/B data is also not point-in-time. Each rebalance uses today's snapshot, not what P/B was on that actual date. The cross-sectional ranking is stable enough that the practical impact is minor, but it is technically lookahead bias in the value signal.

## Tech Stack

Python 3, pandas, NumPy, yfinance, Matplotlib, seaborn, requests, BeautifulSoup4.
