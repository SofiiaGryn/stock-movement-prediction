import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from lifelines import KaplanMeierFitter


def cumulative_growth(df):
    """Growth of 1 unit invested in each stock over the training period."""
    wide = df.reset_index().pivot(
        index="Date", columns="Ticker", values="Return"
    )  # one column per ticker, values are return
    curves = (
        1 + wide
    ).cumprod()  # adding 1 to each value, multiplying values day by day (basically cumulative return)
    plt.figure(figsize=(12, 5.5))
    for col in curves.columns:
        plt.plot(curves.index, curves[col], lw=1.2, label=col)
    plt.yscale("log")
    plt.title(
        "Cumulative return of 1 unit invested (log scale)",
        fontsize=14,
        fontweight="bold",
    )
    plt.ylabel("Value")
    plt.legend(ncol=5, fontsize=9)
    plt.tight_layout()
    plt.show()


def distribution(df, col, title):
    df[col].hist(bins=100, figsize=(8, 5))
    plt.title(title)
    plt.xlabel("col")
    plt.show()


def daily_return(df):
    plt.figure(figsize=(12, 6))
    order = df.groupby("Ticker")["Return"].mean().sort_values(ascending=False).index
    sns.boxplot(data=df, x="Ticker", y="Return", order=order, showfliers=False)
    plt.axhline(0, color="red", linestyle="--", linewidth=1)
    plt.title("Daily Return Distribution by Ticker", fontsize=14, fontweight="bold")
    plt.ylabel("Daily Return")
    plt.xlabel("")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()


def pair_volatility(df):
    # Paired roughly by sector/theme, so each comparison is meaningful, not arbitrary:
    pairs = [
        ("AAPL", "MSFT"),  
        ("AMZN", "GOOGL"),  
        ("META", "NFLX"), 
        ("TSLA", "NVDA"),  
        ("AVGO", "TSM"),
    ]

    fig, axes = plt.subplots(5, 1, figsize=(12, 8), sharex=True, sharey=True)

    for ax, (t1, t2) in zip(axes, pairs):
        for ticker, color in [(t1, "#e74c3c"), (t2, "#3498db")]:
            g = df[df["Ticker"] == ticker]
            ax.plot(
                g.index,
                g["rolling_std_20"],
                label=ticker,
                linewidth=1.1,
                color=color,
                alpha=0.9,
            )
        ax.legend(loc="upper left", fontsize=9, frameon=True)
        ax.set_ylabel("Rolling Std")

    axes[-1].set_xlabel("")
    fig.suptitle(
        "Rolling 20-Day Volatility by Ticker Pair",
        fontsize=15,
        fontweight="bold",
        y=1.0,
    )
    plt.tight_layout()
    plt.show()


# explain this better in main notebook
def risk_return_scatter(df):
    """The classic risk/return plane: annualised mean vs annualised volatility."""
    stats = df.groupby("Ticker")["Return"].agg(["mean", "std"])
    stats["ann_return"] = stats["mean"] * 252
    stats["ann_vol"] = stats["std"] * np.sqrt(252)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(stats["ann_vol"], stats["ann_return"], s=70, color="steelblue")
    for t, row in stats.iterrows():
        ax.annotate(
            t,
            (row["ann_vol"], row["ann_return"]),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=10,
        )
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_xlabel("Annualised volatility")
    ax.set_ylabel("Annualised mean return")
    ax.set_title(
        "Risk / Return Plane (training period)", fontsize=14, fontweight="bold"
    )
    plt.tight_layout()
    plt.show()
    return stats[["ann_return", "ann_vol"]].sort_values("ann_return", ascending=False)


def av_risk_return(df):
    # Group by Ticker + Year, average the risk-adjusted return
    df["Year"] = df.index.year
    yearly_rar = (
        df.groupby(["Ticker", "Year"])["risk_adjusted_return"].mean().reset_index()
    )

    pivot = yearly_rar.pivot(
        index="Ticker", columns="Year", values="risk_adjusted_return"
    )

    plt.figure(figsize=(16, 6))
    sns.heatmap(
        pivot,
        cmap="coolwarm",
        center=0,
        annot=True,
        fmt=".2f",
        linewidths=0.5,
        cbar_kws={"label": "Avg Risk-Adjusted Return"},
    )
    plt.title(
        "Average Risk-Adjusted Return by Ticker and Year",
        fontsize=14,
        fontweight="bold",
    )
    plt.xlabel("")
    plt.ylabel("")
    plt.tight_layout()
    plt.show()

    rar_avg = (
        df.groupby("Ticker")["risk_adjusted_return"].mean().sort_values(ascending=False)
    )
    print("Average Risk-Adjusted Return by Ticker (ranked):\n")
    print(rar_avg.round(4).to_string())


def outliers(df):
    tickers = df["Ticker"].unique()

    fig, axes = plt.subplots(5, 2, figsize=(16, 18), sharex=True, sharey=True)
    axes = axes.flatten()

    for ax, ticker in zip(axes, tickers):
        g = df[df["Ticker"] == ticker]
        is_outlier = g["Return_zscore"].abs() > 3

        ax.scatter(
            g.index[~is_outlier],
            g["Return"][~is_outlier],
            s=6,
            alpha=0.4,
            color="steelblue",
        )
        ax.scatter(g.index[is_outlier], g["Return"][is_outlier], s=20, color="red")
        ax.axhline(0, color="gray", linewidth=0.8)
        ax.set_title(ticker, fontsize=11, fontweight="bold")

    fig.suptitle(
        "Daily Returns with Outliers Flagged (|z| > 3, per-ticker)",
        fontsize=15,
        fontweight="bold",
        y=1.0,
    )
    fig.text(0.0, 0.5, "Daily Return", va="center", rotation="vertical", fontsize=11)
    plt.tight_layout()
    plt.show()


def data_normality(first_col, second_col, first_title, second_title):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    stats.probplot(first_col, dist="norm", plot=axes[0])
    axes[0].set_title(first_title)
    stats.probplot(second_col, dist="norm", plot=axes[1])
    axes[1].set_title(second_title)
    plt.show()


def prediction_diagnostics(y_true, y_pred, label="Model"):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    residuals = y_true - y_pred

    fig, axes = plt.subplots(1, 2, figsize=(17, 4.5))

    axes[0].scatter(y_true, y_pred, alpha=0.25, s=8)
    lims = [y_true.min(), y_true.max()]
    axes[0].plot(lims, lims, color="red", ls="--", lw=1)
    axes[0].set_xlabel("Actual return")
    axes[0].set_ylabel("Predicted return")
    axes[0].set_title("Actual vs predicted")

    axes[1].scatter(y_pred, residuals, alpha=0.25, s=8)
    axes[1].axhline(0, color="red", ls="--", lw=1)
    axes[1].set_xlabel("Predicted return")
    axes[1].set_ylabel("Residual")
    axes[1].set_title("Residuals vs predicted")

    fig.suptitle(label, fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.show()

## --------------------- Survival Analysis ----------------------------


def plot_km_survival(df, duration_col="duration", event_col="event", threshold=0.05):
    """
    Fits and plots a Kaplan-Meier survival curve for time-to-event data.
    """
    kmf = KaplanMeierFitter()
    kmf.fit(df[duration_col], df[event_col])
    kmf.plot_survival_function()
    plt.title(
        f"Kaplan-Meier: time to ±{int(threshold * 100)}% move (pooled across all tickers)"
    )
    plt.xlabel("Trading days")
    plt.ylabel("Survival probability")
    plt.tight_layout()
    plt.show()
    return kmf


def plot_km_survival_per_ticker(
    df, duration_col="duration", event_col="event", threshold=0.05
):

    plt.figure(figsize=(10, 6))

    for ticker in sorted(df["Ticker"].unique()):
        g = df[df["Ticker"] == ticker]
        kmf = KaplanMeierFitter()
        kmf.fit(g[duration_col], g[event_col], label=ticker)
        kmf.plot_survival_function(ax=plt.gca())

    plt.title(f"Kaplan-Meier: time to ±{int(threshold * 100)}% move, per ticker")
    plt.xlabel("Trading days")
    plt.ylabel("Survival probability")
    plt.legend(ncol=2, fontsize=9)
    plt.tight_layout()
    plt.show()

# ------------------------ Ranking -----------------
def ranking_distribution(
    df, grade_col="Label_grade", return_col="Fwd_return", label="train"
):
    """
    Plots the label grade distribution and forward return distribution
    side by side, for sanity-checking ranking model labels.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    df[grade_col].value_counts().sort_index().plot(
        kind="bar", color="steelblue", ax=axes[0]
    )
    axes[0].set_title(f"Label grade distribution ({label})")
    axes[0].set_xlabel("Grade (0=worst, 9=best)")
    axes[0].set_ylabel("Count")

    axes[1].hist(df[return_col], bins=50, color="steelblue")
    axes[1].set_title(f"Forward return distribution ({label})")
    axes[1].set_xlabel(return_col)

    plt.tight_layout()
    plt.show()
