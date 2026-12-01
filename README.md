# Stock Movement Prediction & Ranking
A multi-paradigm machine learning project on 10 large tech stocks, comparing regression, survival analysis, and learning-to-rank approaches to predicting and ranking stock behaviour.

---

## Project Structure
```
3sprint/
├── data/
│   └── (per-ticker CSVs, downloaded via yfinance)
├── libs/
│   ├── data_config.py     # data loading, feature engineering, survival & ranking label builders
│   ├── eval.py             # evaluation functions (regression + ranking)
│   └── graphs.py           # all plotting functions
├── project.ipynb
```

---

## Dataset
**Source**: Yahoo Finance, via `yfinance`, daily OHLCV data from 2010 to present
**Tickers (10)**: AAPL, AMZN, AVGO, GOOGL, META, MSFT, NFLX, NVDA, TSLA, TSM
**Raw columns**: Open, High, Low, Close, Volume (adjusted for splits & dividends)

Raw price/volume levels aren't used directly in modeling, they're absolute values that don't generalize across stocks with different price scales, and tree models can't extrapolate beyond values seen in training. Instead, all model inputs are engineered as proportions, rates, or relative measures.

| Feature | Description |
|---|---|
| `Return` | Daily % change in Close |
| `rolling_std_7` / `rolling_std_20` | Short/long-term rolling volatility |
| `volume_z_20` / `volume_ratio_20` | Volume relative to its 20-day norm |
| `rolling_mean_20` | Smoothed return trend |
| `risk_adjusted_return` | Rolling mini-Sharpe ratio |
| `day_of_week` / `month` | Calendar features |
| `mkt_return` / `excess_return` | Cross-sectional market return and stock's alpha vs. it |
| `xs_rank_return` / `xs_rank_vol_7` / `xs_rank_vol_20` | Percentile rank vs. peers, same day |
| `Target` | Next day's return (regression label) |

---

## Setup
This project uses [uv](https://github.com/astral-sh/uv) for dependency management.

```bash
# Clone the repo
git clone <repo-url>
cd 3sprint

# Install dependencies
uv sync

# Run the notebook
uv run jupyter notebook project.ipynb
```

---

## Project Structure (analysis)

### 1. EDA
- Train/val/test split done **before** EDA, chronologically (no shuffling), to mimic real-world deployment and prevent leakage
- Daily return distributions, rolling volatility, cumulative growth curves, risk/return plane, and yearly risk-adjusted return heatmap, per ticker
- Return correlation matrix across all 10 tickers
- Outlier detection via per-ticker z-score on `Return` (|z| > 3)

### 2. Hypothesis Testing
- **Monday effect**: Mann-Whitney U test comparing Monday vs. other-day returns → **not significant** (p = 0.18), no evidence of a weekend effect
- **TSLA vs. GOOGL volatility**: Mann-Whitney U on `|Return|` → **significant** (p < 0.001), confirms TSLA is meaningfully riskier

### 3. Regression Models (predict next-day return)
- Baseline: naive (predict 0 / persistence)
- Ridge, Lasso, ElasticNet — tuned via grid search (only best model left: Lasso)
- XGBoost — tuned with Optuna
- **Result**: all models perform close to the naive baseline; predictions largely collapse toward the mean, consistent with daily returns being close to 0.

### 4. Survival Analysis (time to a ±5% move)
- Reframes the problem as "how many trading days until a stock moves ±5%", instead of predicting the return directly
- Kaplan-Meier curves (pooled and per-ticker) to visualize time-to-event
- Log-rank test confirms tickers have genuinely different survival curves (p ≈ 0)
- Cox Proportional Hazards model, fit on standardized, decorrelated features
- **Result**: concordance ≈ 0.55–0.56 (train/test), modest but real, better than random, `risk_adjusted_return` and `volume_ratio_20` are significant predictors of timing

### 5. Ranking Model (relative ranking of stocks per day)
- LightGBM `LambdaRank`, predicting each stock's relative rank (10-grade quantile label) among peers on the same day
- Baseline: rank by `risk_adjusted_return` directly
- Evaluated via NDCG and Spearman correlation (per date, averaged); 
- **Result**: LambdaRank modestly beats the baseline on Spearman (0.021 vs. ~0), a very small impovement

---

## Metric Choice
- Regression: MAE/RMSE on both return and reconstructed price scale, always benchmarked against a naive baseline
- Survival: concordance index (ranking quality), preferred over relying on Cox's p-values given known overlap between consecutive spells
- Ranking: NDCD and Spearman correlation, with NGCG prioritized.
