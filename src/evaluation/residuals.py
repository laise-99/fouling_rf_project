from __future__ import annotations

from pathlib import Path
from typing import Dict, Any, List

import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from statsmodels.graphics.tsaplots import plot_acf


class ResidualAnalysisError(Exception):
    """Erro base para análise de resíduos."""


REQUIRED_COLUMNS = [
    "datetime",
    "rf",
    "pred",
    "dataset",
    "residual",
    "abs_error",
    "squared_error",
]


def validate_predictions_df(predictions_df: pd.DataFrame) -> None:
    """
    Verifica se o DataFrame de predições contém as colunas necessárias.
    """
    missing = [col for col in REQUIRED_COLUMNS if col not in predictions_df.columns]
    if missing:
        raise ResidualAnalysisError(
            f"Predictions DataFrame sem colunas obrigatórias para análise de resíduos: {missing}"
        )

    if predictions_df.empty:
        raise ResidualAnalysisError("Predictions DataFrame está vazio.")


def ensure_output_dirs(base_output_dir: str = "outputs") -> Dict[str, Path]:
    """
    Garante a existência das pastas de saída.
    """
    base_dir = Path(base_output_dir)

    residuals_dir = base_dir / "residuals"
    plots_dir = base_dir / "plots" / "residuals"

    residuals_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    return {
        "residuals_dir": residuals_dir,
        "plots_dir": plots_dir,
    }


def save_residuals_csv(
    predictions_df: pd.DataFrame,
    exchanger_id: str,
    model_name: str,
    base_output_dir: str = "outputs",
) -> str:
    """
    Exporta o DataFrame completo de predições/resíduos em CSV.
    """
    dirs = ensure_output_dirs(base_output_dir)
    output_path = dirs["residuals_dir"] / f"{model_name}_residuals_{exchanger_id}.csv"
    predictions_df.to_csv(output_path, index=False)
    return str(output_path)


def plot_residuals_over_time(
    predictions_df: pd.DataFrame,
    exchanger_id: str,
    model_name: str,
    base_output_dir: str = "outputs",
) -> str:
    """
    Gera gráfico dos resíduos ao longo do tempo.
    """
    dirs = ensure_output_dirs(base_output_dir)
    df_plot = predictions_df.sort_values("datetime").copy()

    fig, ax = plt.subplots(figsize=(16, 6))
    ax.plot(df_plot["datetime"], df_plot["residual"], label="Residual")
    ax.axhline(0, linestyle="--", alpha=0.8)

    ax.set_title(f"{model_name.upper()} - Residuals over time - {exchanger_id}")
    ax.set_xlabel("Time")
    ax.set_ylabel("Residual")
    ax.grid(True, alpha=0.3)
    ax.legend()

    plt.tight_layout()

    output_path = dirs["plots_dir"] / f"{model_name}_residuals_time_{exchanger_id}.png"
    plt.savefig(output_path, dpi=300)
    plt.close()

    return str(output_path)


def plot_residual_histogram(
    predictions_df: pd.DataFrame,
    exchanger_id: str,
    model_name: str,
    base_output_dir: str = "outputs",
    bins: int = 50,
) -> str:
    """
    Gera histograma dos resíduos.
    """
    dirs = ensure_output_dirs(base_output_dir)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(predictions_df["residual"], bins=bins)
    ax.set_title(f"{model_name.upper()} - Residual histogram - {exchanger_id}")
    ax.set_xlabel("Residual")
    ax.set_ylabel("Frequency")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    output_path = dirs["plots_dir"] / f"{model_name}_hist_residuals_{exchanger_id}.png"
    plt.savefig(output_path, dpi=300)
    plt.close()

    return str(output_path)


def plot_residual_qq(
    predictions_df: pd.DataFrame,
    exchanger_id: str,
    model_name: str,
    base_output_dir: str = "outputs",
) -> str:
    """
    Gera Q-Q plot dos resíduos.
    """
    dirs = ensure_output_dirs(base_output_dir)

    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111)
    sm.qqplot(predictions_df["residual"], line="45", ax=ax)
    ax.set_title(f"{model_name.upper()} - Q-Q plot of residuals - {exchanger_id}")

    plt.tight_layout()

    output_path = dirs["plots_dir"] / f"{model_name}_qqplot_{exchanger_id}.png"
    plt.savefig(output_path, dpi=300)
    plt.close()

    return str(output_path)


def plot_residual_acf_chart(
    predictions_df: pd.DataFrame,
    exchanger_id: str,
    model_name: str,
    base_output_dir: str = "outputs",
    lags: int = 40,
) -> str:
    """
    Gera gráfico ACF dos resíduos.
    """
    dirs = ensure_output_dirs(base_output_dir)

    fig, ax = plt.subplots(figsize=(10, 6))
    plot_acf(predictions_df["residual"], lags=lags, ax=ax)
    ax.set_title(f"{model_name.upper()} - Residual ACF - {exchanger_id}")

    plt.tight_layout()

    output_path = dirs["plots_dir"] / f"{model_name}_acf_residuals_{exchanger_id}.png"
    plt.savefig(output_path, dpi=300)
    plt.close()

    return str(output_path)


def run_residual_analysis(
    predictions_df: pd.DataFrame,
    exchanger_id: str,
    model_name: str,
    base_output_dir: str = "outputs",
) -> Dict[str, Any]:
    """
    Executa o fluxo completo de análise de resíduos.

    Returns
    -------
    dict
        Caminhos dos artefatos gerados.
    """
    validate_predictions_df(predictions_df)

    residuals_csv_path = save_residuals_csv(
        predictions_df=predictions_df,
        exchanger_id=exchanger_id,
        model_name=model_name,
        base_output_dir=base_output_dir,
    )

    residuals_time_plot_path = plot_residuals_over_time(
        predictions_df=predictions_df,
        exchanger_id=exchanger_id,
        model_name=model_name,
        base_output_dir=base_output_dir,
    )

    residuals_hist_plot_path = plot_residual_histogram(
        predictions_df=predictions_df,
        exchanger_id=exchanger_id,
        model_name=model_name,
        base_output_dir=base_output_dir,
    )

    residuals_qq_plot_path = plot_residual_qq(
        predictions_df=predictions_df,
        exchanger_id=exchanger_id,
        model_name=model_name,
        base_output_dir=base_output_dir,
    )

    residuals_acf_plot_path = plot_residual_acf_chart(
        predictions_df=predictions_df,
        exchanger_id=exchanger_id,
        model_name=model_name,
        base_output_dir=base_output_dir,
    )

    return {
        "residuals_csv_path": residuals_csv_path,
        "residuals_time_plot_path": residuals_time_plot_path,
        "residuals_hist_plot_path": residuals_hist_plot_path,
        "residuals_qq_plot_path": residuals_qq_plot_path,
        "residuals_acf_plot_path": residuals_acf_plot_path,
    }


if __name__ == "__main__":
    from src.data.resolver import resolve_input
    from src.data.loader import load_dataset
    from src.data.validator import validate_dataset
    from src.data.preprocessing import run_preprocessing
    from src.split.temporal_split import temporal_split
    from src.models.ols_model import run_ols_pipeline

    metadata = resolve_input(exchanger_id="P-51AB")
    df = load_dataset(metadata)
    df_valid, validation_report = validate_dataset(df)
    df_proc, log_df, summary, plot_path = run_preprocessing(df_valid, metadata)
    df_train, df_val, df_test, split_report = temporal_split(df_proc)

    ols_result = run_ols_pipeline(
        df_train=df_train,
        df_val=df_val,
        df_test=df_test,
        exchanger_id=metadata["exchanger_id"],
    )

    residual_artifacts = run_residual_analysis(
        predictions_df=ols_result["predictions_df"],
        exchanger_id=metadata["exchanger_id"],
        model_name="ols",
    )

    print("\nRESIDUAL ANALYSIS OK\n")
    for key, value in residual_artifacts.items():
        print(f"{key}: {value}")