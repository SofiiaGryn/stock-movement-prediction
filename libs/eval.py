import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    root_mean_squared_error,
    r2_score,
)

from scipy.stats import spearmanr
from sklearn.metrics import ndcg_score


def evaluate(
    y_true_return,
    y_pred_return,
    today_close,
    label="Model",
    baseline=True,
    baseline_results=None,
):
    """
    Evaluate return predictions on both the Return scale and reconstructed Price scale.

    Parameters
    ----------
    y_true_return : array-like
        Actual next-day returns.
    y_pred_return : array-like
        Predicted next-day returns.
    today_close : array-like
        Actual Close price on the day the prediction is made (used to reconstruct price).
    label : str
        Name for this model/run, used in printed output.
    baseline : bool
        If True, this call IS the baseline — just compute and return results, no comparison printed.
        If False, `baseline_results` must be provided, and a comparison will be printed at the end.
    baseline_results : dict or None
        The dict returned by a previous evaluate(..., baseline=True) call, used for comparison
        when baseline=False.

    Returns
    -------
    dict with keys "return_table", "price_table", "raw" (raw metric values for reuse as a baseline)
    """
    # reconstruct actual and predicted prices from returns
    actual_price = today_close * (1 + y_true_return)
    predicted_price = today_close * (1 + y_pred_return)

    # directional accuracy: did we get the sign of the move right?
    actual_direction = np.sign(y_true_return)
    predicted_direction = np.sign(y_pred_return)
    directional_accuracy = (actual_direction == predicted_direction).mean()

    # --- Return-scale metrics ---
    return_metrics = {
        "MAE": mean_absolute_error(y_true_return, y_pred_return),
        "RMSE": root_mean_squared_error(y_true_return, y_pred_return),
    }

    # --- Price-scale metrics ---
    price_metrics = {
        "MAE": mean_absolute_error(actual_price, predicted_price),
        "RMSE": root_mean_squared_error(actual_price, predicted_price),
        "Directional Accuracy": directional_accuracy,
    }

    return_table = pd.Series(return_metrics, name=label).to_frame()
    price_table = pd.Series(price_metrics, name=label).to_frame()

    print(f"=== {label} ===\n")
    print("Return scale:")
    print(return_table)
    print("\nPrice scale:")
    print(price_table)

    results = {
        "return_table": return_table,
        "price_table": price_table,
        "raw": {"return": return_metrics, "price": price_metrics},
    }

    # --- Baseline comparison ---
    if not baseline:
        if baseline_results is None:
            raise ValueError(
                "baseline=False requires baseline_results (output of a previous evaluate(..., baseline=True) call)."
            )

        base_price_mae = baseline_results["raw"]["price"]["MAE"]
        base_price_rmse = baseline_results["raw"]["price"]["RMSE"]

        mae_improvement = (base_price_mae - price_metrics["MAE"]) / base_price_mae * 100
        rmse_improvement = (
            (base_price_rmse - price_metrics["RMSE"]) / base_price_rmse * 100
        )

        print("\n--- Comparison to baseline ---")
        print(
            f"MAE  is {mae_improvement:+.4f}% {'better' if mae_improvement > 0 else 'worse'} than baseline (price scale)"
        )
        print(
            f"RMSE is {rmse_improvement:+.4f}% {'better' if rmse_improvement > 0 else 'worse'} than baseline (price scale)"
        )

    return results


def metrics(y_true_return, y_pred_return, today_close):
    y_true_return = np.asarray(y_true_return, dtype=float)
    y_pred_return = np.asarray(y_pred_return, dtype=float)
    today_close = np.asarray(today_close, dtype=float)

    actual_price = today_close * (1 + y_true_return)
    predicted_price = today_close * (1 + y_pred_return)

    # a prediction of exactly 0 has no direction -> count it as a miss
    directional_accuracy = float(
        (
            (np.sign(y_true_return) == np.sign(y_pred_return)) & (y_pred_return != 0)
        ).mean()
    )

    return_metrics = {
        "MAE": mean_absolute_error(y_true_return, y_pred_return),
        "RMSE": root_mean_squared_error(y_true_return, y_pred_return),
        "R2": r2_score(y_true_return, y_pred_return),
    }
    price_metrics = {
        "MAE": mean_absolute_error(actual_price, predicted_price),
        "RMSE": root_mean_squared_error(actual_price, predicted_price),
        "Directional Accuracy": directional_accuracy,
    }
    return return_metrics, price_metrics


def evaluate(
    y_true_return,
    y_pred_return,
    today_close,
    label="Model",
    baseline=True,
    baseline_results=None,
    show=True,
):
    """
    Evaluate return predictions on both the return and the reconstructed price
    scale.

    Parameters
    ----------
    y_true_return, y_pred_return : array-like
        Actual / predicted next-day returns.
    today_close : array-like
        Close price on the day the prediction was made.
    label : str
    baseline : bool
        True  -> this call *is* the reference run, nothing is compared.
        False -> ``baseline_results`` must be supplied and a comparison printed.
    baseline_results : dict or None
        Output of a previous ``evaluate(..., baseline=True)`` call.

    Returns
    -------
    dict with keys "return_table", "price_table", "raw".
    """
    return_metrics, price_metrics = metrics(y_true_return, y_pred_return, today_close)

    return_table = pd.Series(return_metrics, name=label).to_frame()
    price_table = pd.Series(price_metrics, name=label).to_frame()

    if show:
        print(f"=== {label} ===\n")
        print("Return scale:")
        print(return_table.round(6))
        print("\nPrice scale:")
        print(price_table.round(6))

    results = {
        "return_table": return_table,
        "price_table": price_table,
        "raw": {"return": return_metrics, "price": price_metrics},
    }

    if not baseline:
        if baseline_results is None:
            raise ValueError(
                "baseline=False requires baseline_results "
                "(the output of a previous evaluate(..., baseline=True) call)."
            )
        base = baseline_results["raw"]["return"]
        mae_impr = (base["MAE"] - return_metrics["MAE"]) / base["MAE"] * 100
        rmse_impr = (base["RMSE"] - return_metrics["RMSE"]) / base["RMSE"] * 100
        if show:
            print("\n--- Comparison to baseline (return scale) ---")
            print(
                f"MAE  is {mae_impr:+.4f}% {'better' if mae_impr > 0 else 'worse'} than baseline"
            )
            print(
                f"RMSE is {rmse_impr:+.4f}% {'better' if rmse_impr > 0 else 'worse'} than baseline"
            )
        results["raw"]["improvement"] = {"MAE_pct": mae_impr, "RMSE_pct": rmse_impr}

    return results


## ------------------ Ranking --------------------------
def evaluate_ranking(df, score_col, true_col="Label_grade", date_col="Date"):
    """Average NDCG and average Spearman correlation, computed per date, then averaged."""
    ndcgs, spearmans = [], []
    for date, g in df.groupby(date_col):
        if len(g) < 2:
            continue
        true_rel = g[true_col].values.reshape(1, -1)
        pred = g[score_col].values.reshape(1, -1)
        ndcgs.append(ndcg_score(true_rel, pred))

        rho, _ = spearmanr(g[score_col], g["Fwd_return"])
        if not np.isnan(rho):
            spearmans.append(rho)
    return np.mean(ndcgs), np.mean(spearmans)
