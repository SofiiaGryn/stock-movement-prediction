import os
import pandas as pd
import glob
import yfinance as yf

NON_FEATURE_COLS = [
    "Open",
    "High",
    "Low",
    "Close",
    "Volume",
    "Ticker",
    "Target",
    "day_of_week",
    "month",
]


def download_tickers_to_csv(tickers, start="2010-01-01", interval="1d", out_dir="data"):
    """
    Downloads daily data for each ticker and saves it as its own CSV file
    inside `out_dir`, named like 'aapl.csv'.

    Parameters
    ----------
    tickers : list of str
        e.g. ["AAPL", "MSFT", "GOOGL"]
    start : str
        Start date in 'YYYY-MM-DD' format.
    interval : str
        Data granularity (default "1d" for daily).
    out_dir : str
        Directory to save the CSV files into. Created if it doesn't exist.
    """
    os.makedirs(out_dir, exist_ok=True)

    for ticker in tickers:
        print(f"Downloading {ticker}...")
        df = yf.download(ticker, start=start, interval=interval, auto_adjust=True)

        if df.empty:
            print(f"No data returned for {ticker}, skipping.")
            continue

        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        filename = f"{ticker.lower()}.csv"
        filepath = os.path.join(out_dir, filename)
        df.to_csv(filepath)
        print(f" Saved to {filepath}")

    print("Done.")


def load_data(data_dir="data"):
    dfs = []
    for filepath in glob.glob(os.path.join(data_dir, "*.csv")):
        ticker = os.path.splitext(os.path.basename(filepath))[0].upper()
        df = pd.read_csv(filepath, index_col="Date", parse_dates=True)

        df["Ticker"] = ticker

        dfs.append(df)

    # stack all tickers vertically (row-wise) instead of side-by-side
    combined = pd.concat(dfs, axis=0).sort_index()
    return combined


def add_features(df):
    """Step 2: engineer all features. Everything grouped by Ticker to avoid cross-stock leakage."""
    df = df.copy()

    df["Return"] = df.groupby("Ticker")["Close"].pct_change()

    # Rolling Volatility
    df["rolling_std_7"] = df.groupby("Ticker")["Return"].transform(
        lambda x: x.rolling(7).std()
    )
    df["rolling_std_20"] = df.groupby("Ticker")["Return"].transform(
        lambda x: x.rolling(20).std()
    )

    # Volume
    vol_ma20 = df.groupby("Ticker")["Volume"].transform(lambda s: s.rolling(20).mean())
    vol_sd20 = df.groupby("Ticker")["Volume"].transform(lambda s: s.rolling(20).std())
    df["volume_z_20"] = (df["Volume"] - vol_ma20) / vol_sd20
    df["volume_ratio_20"] = df["Volume"] / vol_ma20

    # returns
    df["rolling_mean_20"] = df.groupby("Ticker")["Return"].transform(
        lambda x: x.rolling(20).mean()
    )
    df["risk_adjusted_return"] = df["rolling_mean_20"] / df["rolling_std_20"]

    # calendar
    df["day_of_week"] = df.index.dayofweek
    df["month"] = df.index.month

    # cross-sectional for ranking models
    df["mkt_return"] = df.groupby("Date")["Return"].transform(
        "mean"
    )  # average market return per day
    df["excess_return"] = (
        df["Return"] - df["mkt_return"]
    )  # how much specific stock beats market return per day
    # cross-sectional rank of today's return, scaled to [0, 1]
    df["xs_rank_return"] = df.groupby("Date")["Return"].rank(
        pct=True
    )  # percentile rank of return among all tickers. 1 - best daily stock, 0 - worst
    df["xs_rank_vol_7"] = df.groupby("Date")["rolling_std_7"].rank(
        pct=True
    )  # same idea for rolling volatility (over 7 days)
    df["xs_rank_vol_20"] = df.groupby("Date")["rolling_std_20"].rank(
        pct=True
    )  # same idea for rolling volatility (over 20 days)

    # target
    df["Target"] = df.groupby("Ticker")["Return"].shift(-1)

    return df


def get_feature_cols(df):
    """Everything in the frame that is a legitimate model input."""
    return [c for c in df.columns if c not in NON_FEATURE_COLS]


def clean_data(df, feature_cols, target_col="Target", show_dropped=True):
    n0 = len(df)
    needed = list(feature_cols) + [target_col]
    cleaned = df.dropna(subset=needed).copy()
    n1 = len(cleaned)
    if show_dropped:
        print(f"Dropped rows  : {n0 - n1:} ")
    return cleaned


def run_pipeline(data_dir="data"):
    """The actual 'pipeline' — just calling each step in order."""
    df = load_data(data_dir)
    df = add_features(df)
    feature_cols = get_feature_cols(df)
    df = clean_data(df, feature_cols)
    return df, feature_cols


## ----------------- Survival Analysis -------------------------------


def compute_survival_labels(df, threshold=0.05, max_horizon=60):
    """
    For each row, find days-until a ±threshold cumulative move.
    event=1 if the move happened within max_horizon days, event=0 if censored.
    """
    results = []
    for ticker, g in df.groupby("Ticker"):
        g = g.sort_index()
        closes = g["Close"].values
        n = len(closes)
        for i in range(n):
            start_price = closes[i]
            duration = None
            for j in range(i + 1, min(i + max_horizon + 1, n)):
                move = (closes[j] - start_price) / start_price
                if abs(move) >= threshold:
                    duration = j - i
                    event = 1
                    break
            if duration is None:
                duration = min(max_horizon, n - i - 1)
                event = 0
            results.append(
                {
                    "Ticker": ticker,
                    "Date": g.index[i],
                    "duration": duration,
                    "event": event,
                }
            )
    return pd.DataFrame(results)


## ----------------- Ranking -------------------------------


def prepare_ranking_data(X_, y, feature_cols):
    X = X_.copy()
    X["Fwd_return"] = y.values
    X = X.reset_index()
    X = X.rename(columns={"index": "Date"})
    df = X.sort_values(["Date", "Ticker"]).reset_index(drop=True)

    def assign_grade(group, n_grades=10):
        return pd.qcut(group, q=n_grades, labels=False, duplicates="drop")

    df["Label_grade"] = df.groupby("Date")["Fwd_return"].transform(assign_grade)
    r_drop_cols = [
        "Fwd_return",
        "Label_grade",
        "Date",
        "Ticker",
        "Target",
        "volume_z_20",
    ]
    r_feature_cols = [c for c in feature_cols if c not in r_drop_cols]

    r_X = df[r_feature_cols]
    r_y = df["Label_grade"].astype(int)
    group = df.groupby("Date").size().values

    return df, r_X, r_y, group, r_feature_cols
