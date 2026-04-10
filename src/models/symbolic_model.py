from __future__ import annotations

from pathlib import Path
from typing import Dict, Any, Tuple
from src.evaluation.residuals import run_residual_analysis
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from pysr import PySRRegressor


class SymbolicModelError(Exception):
    """Erro base do módulo de regressão simbólica."""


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
    missing = [col for col in (features + [target]) if col not in df.columns]
    if missing:
        raise SymbolicModelError(
            f"Colunas obrigatórias ausentes para regressão simbólica: {missing}"
        )


def prepare_xy(
    df: pd.DataFrame,
    features: list[str] = DEFAULT_FEATURES,
    target: str = DEFAULT_TARGET,
) -> Tuple[pd.DataFrame, pd.Series]:
    check_required_model_columns(df, features, target)
    X = df[features].copy()
    y = df[target].copy()
    return X, y


def fit_symbolic_regression(
    df_train: pd.DataFrame,
    features: list[str] = DEFAULT_FEATURES,
    target: str = DEFAULT_TARGET,
    random_state: int = 42,
):
    """
    Ajusta um modelo de regressão simbólica com PySR.
    """
    X_train, y_train = prepare_xy(df_train, features=features, target=target)

    model = PySRRegressor(
        niterations=200,
        populations=8,
        population_size=40,
        binary_operators=["+", "-", "*", "/"],
        unary_operators=[],
        model_selection="best",
        maxsize=20,
        parsimony=1e-4,
        random_state=random_state,
        progress=True,
    )

    model.fit(X_train, y_train)
    return model


def predict_symbolic_regression(
    model,
    df: pd.DataFrame,
    features: list[str] = DEFAULT_FEATURES,
) -> np.ndarray:
    """
    Gera previsões com o modelo simbólico ajustado.
    """
    X = df[features].copy()
    preds = model.predict(X)
    return np.asarray(preds)


def build_predictions_dataframe(
    df: pd.DataFrame,
    preds: np.ndarray,
    dataset_name: str,
    target: str = DEFAULT_TARGET,
) -> pd.DataFrame:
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


def evaluate_symbolic_model(
    model,
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    df_test: pd.DataFrame,
    features: list[str] = DEFAULT_FEATURES,
    target: str = DEFAULT_TARGET,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    results = []
    metrics_rows = []

    for dataset_name, df_part in [
        ("train", df_train),
        ("val", df_val),
        ("test", df_test),
    ]:
        preds = predict_symbolic_regression(
            model=model,
            df=df_part,
            features=features,
        )

        pred_df = build_predictions_dataframe(
            df=df_part,
            preds=preds,
            dataset_name=dataset_name,
            target=target,
        )
        results.append(pred_df)

        metrics = compute_metrics(df_part[target], preds)
        metrics_rows.append(
            {
                "model": "symbolic",
                "dataset": dataset_name,
                **metrics,
            }
        )

    predictions_df = pd.concat(results, axis=0).reset_index(drop=True)
    metrics_df = pd.DataFrame(metrics_rows)

    return predictions_df, metrics_df


def plot_symbolic_timeseries(
    predictions_df: pd.DataFrame,
    exchanger_id: str,
    datetime_col: str = "datetime",
    real_col: str = "rf",
    pred_col: str = "pred",
    dataset_col: str = "dataset",
    output_dir: str = "outputs/plots/timeseries",
) -> str:
    """
    Gera gráfico de série temporal real vs predita.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    df_plot = predictions_df.copy().sort_values(datetime_col).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(16, 6))
    ax.plot(df_plot[datetime_col], df_plot[real_col], label="Real")
    ax.plot(df_plot[datetime_col], df_plot[pred_col], label="Predito")

    train_df = df_plot[df_plot[dataset_col] == "train"]
    val_df = df_plot[df_plot[dataset_col] == "val"]
    test_df = df_plot[df_plot[dataset_col] == "test"]

    if not train_df.empty:
        train_end = train_df[datetime_col].max()
        ax.axvline(train_end, linestyle="--", alpha=0.8)
        ax.text(train_df[datetime_col].min(), ax.get_ylim()[1] * 0.98, "Treino", va="top")

    if not val_df.empty:
        val_end = val_df[datetime_col].max()
        ax.axvline(val_end, linestyle="--", alpha=0.8)
        ax.text(val_df[datetime_col].min(), ax.get_ylim()[1] * 0.98, "Validação", va="top")

    if not test_df.empty:
        ax.text(test_df[datetime_col].min(), ax.get_ylim()[1] * 0.98, "Teste", va="top")

    ax.set_title(f"Symbolic Regression - Série temporal real vs predita - {exchanger_id}")
    ax.set_xlabel("Tempo")
    ax.set_ylabel("rf")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    output_path = Path(output_dir) / f"symbolic_timeseries_{exchanger_id}.png"
    plt.savefig(output_path, dpi=300)
    plt.close()

    return str(output_path)


def extract_symbolic_outputs(model) -> Dict[str, Any]:
    """
    Extrai artefatos textuais do PySR.
    """
    best_equation = None
    best_sympy = None

    try:
        best_sympy = str(model.sympy())
    except Exception:
        best_sympy = None

    try:
        best_equation = model.get_best()
    except Exception:
        best_equation = None

    equations_df = None
    try:
        equations_df = model.equations_
    except Exception:
        equations_df = None

    return {
        "best_sympy": best_sympy,
        "best_equation": best_equation,
        "equations_df": equations_df,
    }


def save_symbolic_artifacts(
    model,
    predictions_df: pd.DataFrame,
    metrics_df: pd.DataFrame,
    exchanger_id: str,
    base_output_dir: str = "outputs",
) -> Dict[str, str]:
    """
    Salva artefatos do modelo simbólico.
    """
    base_dir = Path(base_output_dir)

    model_dir = base_dir / "models" / "symbolic"
    pred_dir = base_dir / "predictions"
    metrics_dir = base_dir / "metrics"
    reports_dir = base_dir / "reports"

    model_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    model_path = model_dir / f"symbolic_model_{exchanger_id}.pkl"
    pred_path = pred_dir / f"symbolic_predictions_{exchanger_id}.csv"
    metrics_path = metrics_dir / f"symbolic_metrics_{exchanger_id}.csv"
    summary_path = reports_dir / f"symbolic_summary_{exchanger_id}.txt"
    equations_path = reports_dir / f"symbolic_equations_{exchanger_id}.csv"

    predictions_df.to_csv(pred_path, index=False)
    metrics_df.to_csv(metrics_path, index=False)

    extracted = extract_symbolic_outputs(model)

    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("Best symbolic expression (sympy):\n")
        f.write(f"{extracted['best_sympy']}\n\n")
        f.write("Best equation object:\n")
        f.write(f"{extracted['best_equation']}\n")

    if extracted["equations_df"] is not None:
        extracted["equations_df"].to_csv(equations_path, index=False)

    # Tentativa de serialização do modelo
    serialization_note_path = reports_dir / f"symbolic_model_serialization_{exchanger_id}.txt"
    try:
        joblib.dump(model, model_path)
        model_saved_path = str(model_path)
        serialization_note = "Model serialized with joblib successfully."
    except Exception as exc:
        model_saved_path = ""
        serialization_note = (
            "Model serialization with joblib failed.\n"
            f"Original error: {exc}\n"
            "Use the exported equations and summary files instead."
        )

    with open(serialization_note_path, "w", encoding="utf-8") as f:
        f.write(serialization_note)

    plot_path = plot_symbolic_timeseries(
        predictions_df=predictions_df,
        exchanger_id=exchanger_id,
        output_dir=str(base_dir / "plots" / "timeseries"),
    )

    return {
        "model_path": model_saved_path,
        "predictions_path": str(pred_path),
        "metrics_path": str(metrics_path),
        "summary_path": str(summary_path),
        "equations_path": str(equations_path),
        "timeseries_plot_path": str(plot_path),
        "serialization_note_path": str(serialization_note_path),
    }


def run_symbolic_pipeline(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    df_test: pd.DataFrame,
    exchanger_id: str,
    features: list[str] = DEFAULT_FEATURES,
    target: str = DEFAULT_TARGET,
    random_state: int = 42,
    save_outputs: bool = True,
    base_output_dir: str = "outputs",
) -> Dict[str, Any]:
    """
    Pipeline completo do modelo simbólico.
    """
    model = fit_symbolic_regression(
        df_train=df_train,
        features=features,
        target=target,
        random_state=random_state,
    )

    predictions_df, metrics_df = evaluate_symbolic_model(
        model=model,
        df_train=df_train,
        df_val=df_val,
        df_test=df_test,
        features=features,
        target=target,
    )

    extracted = extract_symbolic_outputs(model)

    output_paths = {}
    if save_outputs:
        output_paths = save_symbolic_artifacts(
            model=model,
            predictions_df=predictions_df,
            metrics_df=metrics_df,
            exchanger_id=exchanger_id,
            base_output_dir=base_output_dir,
        )

    residual_artifacts = run_residual_analysis(
        predictions_df=predictions_df,
        exchanger_id=exchanger_id,
        model_name="symbolic",
        base_output_dir=base_output_dir,
    )

    return {
        "model": model,
        "predictions_df": predictions_df,
        "metrics_df": metrics_df,
        "best_sympy": extracted["best_sympy"],
        "best_equation": extracted["best_equation"],
        "equations_df": extracted["equations_df"],
        "output_paths": output_paths,
        "residual_artifacts": residual_artifacts,
    }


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

    result = run_symbolic_pipeline(
        df_train=df_train,
        df_val=df_val,
        df_test=df_test,
        exchanger_id=metadata["exchanger_id"],
    )

    print("\nSYMBOLIC REGRESSION PIPELINE OK\n")
    print("Métricas:")
    print(result["metrics_df"])
    print("\nMelhor expressão:")
    print(result["best_sympy"])
    print("\nArquivos salvos:")
    for k, v in result["output_paths"].items():
        print(f"{k}: {v}")
    print("\nArquivos de resíduos:")
    for k, v in result["residual_artifacts"].items():
        print(f"{k}: {v}")  