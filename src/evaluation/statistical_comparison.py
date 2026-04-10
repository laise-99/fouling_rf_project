from __future__ import annotations

from pathlib import Path
from typing import Dict, Any

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from scipy.stats import ttest_rel, wilcoxon


class ComparisonError(Exception):
    pass


def compute_metrics(df: pd.DataFrame) -> Dict[str, float]:
    return {
        "mae": float(df["abs_error"].mean()),
        "rmse": float(np.sqrt(df["squared_error"].mean())),
        "r2": float(
            1 - (df["squared_error"].sum() / ((df["rf"] - df["rf"].mean()) ** 2).sum())
        ),
    }


def compare_metrics(ols_df: pd.DataFrame, sym_df: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for dataset in ["train", "val", "test"]:
        ols_part = ols_df[ols_df["dataset"] == dataset]
        sym_part = sym_df[sym_df["dataset"] == dataset]

        rows.append({
            "dataset": dataset,
            "model": "ols",
            **compute_metrics(ols_part),
        })

        rows.append({
            "dataset": dataset,
            "model": "symbolic",
            **compute_metrics(sym_part),
        })

    return pd.DataFrame(rows)


def statistical_tests(ols_df: pd.DataFrame, sym_df: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for dataset in ["train", "val", "test"]:
        ols_part = ols_df[ols_df["dataset"] == dataset]
        sym_part = sym_df[sym_df["dataset"] == dataset]

        if len(ols_part) != len(sym_part):
            raise ComparisonError(f"Tamanhos diferentes no dataset {dataset}")

        errors_ols = ols_part["residual"].values
        errors_sym = sym_part["residual"].values

        t_stat, t_p = ttest_rel(errors_ols, errors_sym)
        w_stat, w_p = wilcoxon(errors_ols, errors_sym)

        rows.append({
            "dataset": dataset,
            "t_stat": t_stat,
            "t_pvalue": t_p,
            "wilcoxon_stat": w_stat,
            "wilcoxon_pvalue": w_p,
        })

    return pd.DataFrame(rows)


def plot_residuals_comparison(
    ols_df: pd.DataFrame,
    sym_df: pd.DataFrame,
    exchanger_id: str,
    output_dir: str = "outputs/plots/comparison",
) -> Dict[str, str]:

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    paths = {}

    # Boxplot
    fig, ax = plt.subplots(figsize=(10, 6))
    data = [
        ols_df["residual"],
        sym_df["residual"],
    ]
    ax.boxplot(data, labels=["OLS", "Symbolic"])
    ax.set_title("Residuals Comparison (Boxplot)")
    plt.tight_layout()

    path_box = Path(output_dir) / f"comparison_boxplot_{exchanger_id}.png"
    plt.savefig(path_box, dpi=300)
    plt.close()
    paths["boxplot"] = str(path_box)

    # Histograma
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(ols_df["residual"], bins=50, alpha=0.5, label="OLS")
    ax.hist(sym_df["residual"], bins=50, alpha=0.5, label="Symbolic")
    ax.legend()
    ax.set_title("Residuals Distribution Comparison")
    plt.tight_layout()

    path_hist = Path(output_dir) / f"comparison_hist_{exchanger_id}.png"
    plt.savefig(path_hist, dpi=300)
    plt.close()
    paths["histogram"] = str(path_hist)

    return paths


def run_statistical_comparison(
    ols_predictions_df: pd.DataFrame,
    symbolic_predictions_df: pd.DataFrame,
    exchanger_id: str,
    base_output_dir: str = "outputs",
) -> Dict[str, Any]:

    metrics_df = compare_metrics(ols_predictions_df, symbolic_predictions_df)
    stats_df = statistical_tests(ols_predictions_df, symbolic_predictions_df)

    plot_paths = plot_residuals_comparison(
        ols_predictions_df,
        symbolic_predictions_df,
        exchanger_id,
        output_dir=f"{base_output_dir}/plots/comparison",
    )

    # salvar
    Path(f"{base_output_dir}/metrics").mkdir(parents=True, exist_ok=True)

    metrics_path = f"{base_output_dir}/metrics/model_comparison_metrics_{exchanger_id}.csv"
    stats_path = f"{base_output_dir}/metrics/model_comparison_stats_{exchanger_id}.csv"

    metrics_df.to_csv(metrics_path, index=False)
    stats_df.to_csv(stats_path, index=False)

    return {
        "metrics_df": metrics_df,
        "stats_df": stats_df,
        "metrics_path": metrics_path,
        "stats_path": stats_path,
        "plot_paths": plot_paths,
    }


if __name__ == "__main__":
    from src.models.ols_model import run_ols_pipeline
    from src.models.symbolic_model import run_symbolic_pipeline
    from src.data.resolver import resolve_input
    from src.data.loader import load_dataset
    from src.data.validator import validate_dataset
    from src.data.preprocessing import run_preprocessing
    from src.split.temporal_split import temporal_split

    metadata = resolve_input(exchanger_id="P-51AB")
    df = load_dataset(metadata)
    df_valid, _ = validate_dataset(df)
    df_proc, _, _, _ = run_preprocessing(df_valid, metadata)
    df_train, df_val, df_test, _ = temporal_split(df_proc)

    ols = run_ols_pipeline(df_train, df_val, df_test, metadata["exchanger_id"])
    sym = run_symbolic_pipeline(df_train, df_val, df_test, metadata["exchanger_id"])

    result = run_statistical_comparison(
        ols["predictions_df"],
        sym["predictions_df"],
        metadata["exchanger_id"],
    )

    print("\nCOMPARISON OK\n")
    print(result["metrics_df"])
    print(result["stats_df"])