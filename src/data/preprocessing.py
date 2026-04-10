from __future__ import annotations

from typing import Tuple, Dict, Any, List
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


class PreprocessingError(Exception):
    pass


# =========================
# IQR UTILITIES
# =========================
def compute_iqr_bounds(series: pd.Series, multiplier: float = 1.5):
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1

    lower = q1 - multiplier * iqr
    upper = q3 + multiplier * iqr

    return q1, q3, iqr, lower, upper


def get_outlier_mask(series: pd.Series, lower: float, upper: float):
    return (series < lower) | (series > upper)


# =========================
# SINGLE ITERATION
# =========================
def run_single_iqr_iteration(
    df: pd.DataFrame,
    target_col: str,
    multiplier: float,
    iteration: int,
    n_initial: int,
    n_original: int,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:

    series = df[target_col]

    q1, q3, iqr, lower, upper = compute_iqr_bounds(series, multiplier)
    mask = get_outlier_mask(series, lower, upper)

    n_outliers = mask.sum()
    n_before = len(df)

    df_filtered = df.loc[~mask].copy()
    n_after = len(df_filtered)

    log = {
        "iteration": iteration,
        "n_before": n_before,
        "n_outliers": int(n_outliers),
        "n_removed": int(n_before - n_after),
        "n_after": n_after,
        "q1": float(q1),
        "q3": float(q3),
        "iqr": float(iqr),
        "lower_bound": float(lower),
        "upper_bound": float(upper),
        "removed_fraction_iter": (n_before - n_after) / n_before if n_before > 0 else 0,
        "removed_fraction_cumulative": (n_original - n_after) / n_original,
    }

    return df_filtered, log


# =========================
# ITERATIVE FILTER
# =========================
def iterative_iqr_filter(
    df: pd.DataFrame,
    target_col: str = "rf",
    multiplier: float = 1.5,
    min_remaining_fraction: float = 0.5,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:

    df_current = df.copy()
    n_original = len(df)

    logs: List[Dict[str, Any]] = []
    iteration = 1

    while True:
        df_next, log = run_single_iqr_iteration(
            df_current,
            target_col,
            multiplier,
            iteration,
            len(df_current),
            n_original,
        )

        logs.append(log)

        # critério 1: sem outliers
        if log["n_outliers"] == 0:
            stop_reason = "no_outliers_remaining"
            break

        # critério 2: atingiu limite mínimo
        if len(df_next) <= n_original * min_remaining_fraction:
            stop_reason = "min_fraction_reached"
            df_current = df_next
            break

        df_current = df_next
        iteration += 1

    log_df = pd.DataFrame(logs)

    summary = {
        "target_col": target_col,
        "iqr_multiplier": multiplier,
        "n_initial": n_original,
        "n_final": len(df_current),
        "n_removed_total": n_original - len(df_current),
        "remaining_fraction": len(df_current) / n_original,
        "n_iterations": iteration,
        "stop_reason": stop_reason,
    }

    return df_current, log_df, summary


# =========================
# PLOTTING
# =========================
def plot_preprocessing_comparison(
    df_before: pd.DataFrame,
    df_after: pd.DataFrame,
    exchanger_id: str,
    output_dir: str = "outputs/plots/preprocessing",
):

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    # BEFORE
    axes[0, 0].plot(df_before["datetime"], df_before["rf"])
    axes[0, 0].set_title("Time Series (Before)")

    axes[0, 1].hist(df_before["rf"], bins=50)
    axes[0, 1].set_title("Histogram (Before)")

    axes[0, 2].boxplot(df_before["rf"], vert=True)
    axes[0, 2].set_title("Boxplot (Before)")

    # AFTER
    axes[1, 0].plot(df_after["datetime"], df_after["rf"])
    axes[1, 0].set_title("Time Series (After)")

    axes[1, 1].hist(df_after["rf"], bins=50)
    axes[1, 1].set_title("Histogram (After)")

    axes[1, 2].boxplot(df_after["rf"], vert=True)
    axes[1, 2].set_title("Boxplot (After)")

    plt.tight_layout()

    output_path = Path(output_dir) / f"preprocessing_rf_{exchanger_id}.png"
    plt.savefig(output_path, dpi=300)
    plt.close()

    return output_path


# =========================
# SAVE LOGS
# =========================
def save_iqr_log(log_df: pd.DataFrame, exchanger_id: str):
    Path("outputs/metrics").mkdir(parents=True, exist_ok=True)
    log_df.to_csv(f"outputs/metrics/iqr_log_{exchanger_id}.csv", index=False)


# =========================
# MAIN PREPROCESSING
# =========================
def run_preprocessing(df: pd.DataFrame, metadata: Dict[str, Any]):

    exchanger_id = metadata.get("exchanger_id", "unknown")

    df_before = df.copy()

    df_after, log_df, summary = iterative_iqr_filter(df)

    # salvar log
    save_iqr_log(log_df, exchanger_id)

    # plot
    plot_path = plot_preprocessing_comparison(
        df_before,
        df_after,
        exchanger_id,
    )

    return df_after, log_df, summary, plot_path


# =========================
# TEST
# =========================
if __name__ == "__main__":
    from src.data.resolver import resolve_input
    from src.data.loader import load_dataset
    from src.data.validator import validate_dataset

    metadata = resolve_input(exchanger_id="P-51AB")
    df = load_dataset(metadata)
    df_valid, _ = validate_dataset(df)

    df_proc, log_df, summary, plot_path = run_preprocessing(df_valid, metadata)

    print("\nPREPROCESSING OK\n")
    print(summary)
    print(f"\nPlot salvo em: {plot_path}")