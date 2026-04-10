from __future__ import annotations

from pathlib import Path
from typing import Dict, Any, Tuple

import numpy as np
import pandas as pd
import statsmodels.api as sm
import joblib
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from pathlib import Path
import matplotlib.pyplot as plt

class OLSModelError(Exception):
    """Erro base do módulo OLS."""


DEFAULT_FEATURES = [
    "flow_1",
    "flow_2",
    "temp_1",
    "temp_2",
    "temp_3",
    "temp_4",
]

DEFAULT_TARGET = "rf"


def check_required_model_columns(
    df: pd.DataFrame,
    features: list[str],
    target: str,
) -> None:
    """
    Verifica se as colunas necessárias existem no DataFrame.
    """
    required = features + [target]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise OLSModelError(
            f"Colunas obrigatórias ausentes para modelagem OLS: {missing}"
        )


def prepare_xy(
    df: pd.DataFrame,
    features: list[str] = DEFAULT_FEATURES,
    target: str = DEFAULT_TARGET,
    add_constant: bool = True,
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Separa X e y para modelagem.
    """
    check_required_model_columns(df, features, target)

    X = df[features].copy()
    y = df[target].copy()

    if add_constant:
        X = sm.add_constant(X, has_constant="add")

    return X, y


def fit_ols(
    df_train: pd.DataFrame,
    features: list[str] = DEFAULT_FEATURES,
    target: str = DEFAULT_TARGET,
    add_constant: bool = True,
):
    """
    Ajusta modelo OLS em cima do conjunto de treino.
    """
    X_train, y_train = prepare_xy(
        df_train,
        features=features,
        target=target,
        add_constant=add_constant,
    )

    model = sm.OLS(y_train, X_train).fit()
    return model


def predict_ols(
    model,
    df: pd.DataFrame,
    features: list[str] = DEFAULT_FEATURES,
    add_constant: bool = True,
) -> np.ndarray:
    """
    Gera previsões a partir de um modelo OLS ajustado.
    """
    X, _ = prepare_xy(
        df.assign(rf=0.0) if "rf" not in df.columns else df,
        features=features,
        target="rf",
        add_constant=add_constant,
    )
    preds = model.predict(X)
    return np.asarray(preds)


def build_predictions_dataframe(
    df: pd.DataFrame,
    preds: np.ndarray,
    dataset_name: str,
    target: str = DEFAULT_TARGET,
) -> pd.DataFrame:
    """
    Monta DataFrame padronizado com valores reais, preditos e resíduos.
    """
    out = df.copy()
    out["pred"] = preds
    out["dataset"] = dataset_name
    out["residual"] = out[target] - out["pred"]
    out["abs_error"] = np.abs(out["residual"])
    out["squared_error"] = out["residual"] ** 2
    return out


def compute_metrics(
    y_true: pd.Series | np.ndarray,
    y_pred: pd.Series | np.ndarray,
) -> Dict[str, float]:
    """
    Calcula métricas de desempenho.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)

    return {
        "mae": float(mae),
        "rmse": float(rmse),
        "r2": float(r2),
    }


def evaluate_ols_model(
    model,
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    df_test: pd.DataFrame,
    features: list[str] = DEFAULT_FEATURES,
    target: str = DEFAULT_TARGET,
    add_constant: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Avalia o modelo nos conjuntos train/val/test.

    Returns
    -------
    predictions_df : pd.DataFrame
        Base concatenada com predições e resíduos.
    metrics_df : pd.DataFrame
        Métricas por conjunto.
    """
    results = []
    metrics_rows = []

    for dataset_name, df_part in [
        ("train", df_train),
        ("val", df_val),
        ("test", df_test),
    ]:
        preds = predict_ols(
            model,
            df_part,
            features=features,
            add_constant=add_constant,
        )

        pred_df = build_predictions_dataframe(
            df_part,
            preds,
            dataset_name=dataset_name,
            target=target,
        )
        results.append(pred_df)

        metrics = compute_metrics(df_part[target], preds)
        metrics_row = {
            "model": "ols",
            "dataset": dataset_name,
            **metrics,
        }
        metrics_rows.append(metrics_row)

    predictions_df = pd.concat(results, axis=0).reset_index(drop=True)
    metrics_df = pd.DataFrame(metrics_rows)

    return predictions_df, metrics_df


def save_ols_artifacts(
    model,
    predictions_df: pd.DataFrame,
    metrics_df: pd.DataFrame,
    exchanger_id: str,
    base_output_dir: str = "outputs",
) -> Dict[str, str]:
    """
    Salva artefatos do modelo OLS.
    """
    base_dir = Path(base_output_dir)

    model_dir = base_dir / "models" / "ols"
    pred_dir = base_dir / "predictions"
    metrics_dir = base_dir / "metrics"
    reports_dir = base_dir / "reports"

    model_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    model_path = model_dir / f"ols_model_{exchanger_id}.pkl"
    pred_path = pred_dir / f"ols_predictions_{exchanger_id}.csv"
    metrics_path = metrics_dir / f"ols_metrics_{exchanger_id}.csv"
    summary_path = reports_dir / f"ols_summary_{exchanger_id}.txt"

    joblib.dump(model, model_path)
    predictions_df.to_csv(pred_path, index=False)
    metrics_df.to_csv(metrics_path, index=False)

    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(model.summary().as_text())

    plot_path = plot_ols_timeseries(
        predictions_df=predictions_df,
        exchanger_id=exchanger_id,
        output_dir=str(base_dir / "plots" / "timeseries"),
    )

    return {
        "model_path": str(model_path),
        "predictions_path": str(pred_path),
        "metrics_path": str(metrics_path),
        "summary_path": str(summary_path),
        "timeseries_plot_path": str(plot_path),
    }


def run_ols_pipeline(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    df_test: pd.DataFrame,
    exchanger_id: str,
    features: list[str] = DEFAULT_FEATURES,
    target: str = DEFAULT_TARGET,
    add_constant: bool = True,
    save_outputs: bool = True,
    base_output_dir: str = "outputs",
) -> Dict[str, Any]:
    """
    Pipeline completo do modelo OLS.
    """
    model = fit_ols(
        df_train,
        features=features,
        target=target,
        add_constant=add_constant,
    )

    predictions_df, metrics_df = evaluate_ols_model(
        model,
        df_train=df_train,
        df_val=df_val,
        df_test=df_test,
        features=features,
        target=target,
        add_constant=add_constant,
    )

    output_paths = {}
    if save_outputs:
        output_paths = save_ols_artifacts(
            model=model,
            predictions_df=predictions_df,
            metrics_df=metrics_df,
            exchanger_id=exchanger_id,
            base_output_dir=base_output_dir,
        )

    return {
        "model": model,
        "predictions_df": predictions_df,
        "metrics_df": metrics_df,
        "summary_text": model.summary().as_text(),
        "output_paths": output_paths,
    }


def plot_ols_timeseries(
    predictions_df: pd.DataFrame,
    exchanger_id: str,
    datetime_col: str = "datetime",
    real_col: str = "rf",
    pred_col: str = "pred",
    dataset_col: str = "dataset",
    output_dir: str = "outputs/plots/timeseries",
) -> str:
    """
    Gera gráfico de série temporal real vs predita, destacando
    treino, validação e teste.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    df_plot = predictions_df.copy()
    df_plot = df_plot.sort_values(datetime_col).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(16, 6))

    # série real e predita
    ax.plot(df_plot[datetime_col], df_plot[real_col], label="Real")
    ax.plot(df_plot[datetime_col], df_plot[pred_col], label="Predicted")

    # marcar fronteiras entre conjuntos
    train_df = df_plot[df_plot[dataset_col] == "train"]
    val_df = df_plot[df_plot[dataset_col] == "val"]
    test_df = df_plot[df_plot[dataset_col] == "test"]

    if not train_df.empty:
        train_end = train_df[datetime_col].max()
        ax.axvline(train_end, linestyle="--", alpha=0.8)
        ax.text(train_df[datetime_col].min(), ax.get_ylim()[1]*0.98, "Train", va="top")

    if not val_df.empty:
        val_end = val_df[datetime_col].max()
        ax.axvline(val_end, linestyle="--", alpha=0.8)
        ax.text(val_df[datetime_col].min(), ax.get_ylim()[1]*0.98, "Validation", va="top")

    if not test_df.empty:
        ax.text(test_df[datetime_col].min(), ax.get_ylim()[1]*0.98, "Test", va="top")

    ax.set_title(f"OLS - Time Series - {exchanger_id}")
    ax.set_xlabel("Time")
    ax.set_ylabel("Rf( Kcal / m². K)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    output_path = Path(output_dir) / f"ols_timeseries_{exchanger_id}.png"
    plt.savefig(output_path, dpi=300)
    plt.close()

    return str(output_path)

if __name__ == "__main__":
    from src.data.resolver import resolve_input
    from src.data.loader import load_dataset
    from src.data.validator import validate_dataset
    from src.data.preprocessing import run_preprocessing
    from src.split.temporal_split import temporal_split

    metadata = resolve_input(exchanger_id="P-51AB")
    df = load_dataset(metadata)
    df_valid, validation_report = validate_dataset(df)
    df_proc, log_df, summary, plot_path = run_preprocessing(df_valid, metadata)

    df_train, df_val, df_test, split_report = temporal_split(df_proc)

    result = run_ols_pipeline(
        df_train=df_train,
        df_val=df_val,
        df_test=df_test,
        exchanger_id=metadata["exchanger_id"],
    )

    print("\nOLS PIPELINE OK\n")
    print("Métricas:")
    print(result["metrics_df"])
    print("\nArquivos salvos:")
    for k, v in result["output_paths"].items():
        print(f"{k}: {v}")