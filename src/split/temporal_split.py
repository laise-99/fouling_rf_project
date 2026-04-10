from __future__ import annotations

from typing import Dict, Tuple, Any
import pandas as pd


class SplitError(Exception):
    """Erro base para operações de split temporal."""


def validate_split_proportions(
    train_size: float,
    val_size: float,
    test_size: float,
    tol: float = 1e-9,
) -> None:
    """
    Valida se as proporções de split são válidas e somam 1.
    """
    for name, value in {
        "train_size": train_size,
        "val_size": val_size,
        "test_size": test_size,
    }.items():
        if value <= 0 or value >= 1:
            raise SplitError(f"{name} deve estar entre 0 e 1.")

    total = train_size + val_size + test_size
    if abs(total - 1.0) > tol:
        raise SplitError(
            f"As proporções devem somar 1. Valor atual: {total:.6f}"
        )


def check_datetime_sorted(df: pd.DataFrame, datetime_col: str = "datetime") -> None:
    """
    Verifica se a base está ordenada temporalmente.
    """
    if datetime_col not in df.columns:
        raise SplitError(f"Coluna '{datetime_col}' não encontrada no DataFrame.")

    if not df[datetime_col].is_monotonic_increasing:
        raise SplitError(
            f"O DataFrame não está ordenado crescentemente por '{datetime_col}'."
        )


def temporal_split(
    df: pd.DataFrame,
    train_size: float = 0.80,
    val_size: float = 0.15,
    test_size: float = 0.05,
    datetime_col: str = "datetime",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    Realiza split temporal sem embaralhamento.

    Parameters
    ----------
    df : pd.DataFrame
        Base já validada e pré-processada.
    train_size : float
        Fração para treino.
    val_size : float
        Fração para validação.
    test_size : float
        Fração para teste.
    datetime_col : str
        Nome da coluna temporal.

    Returns
    -------
    df_train, df_val, df_test, split_report
    """
    validate_split_proportions(train_size, val_size, test_size)
    check_datetime_sorted(df, datetime_col=datetime_col)

    n = len(df)
    if n < 3:
        raise SplitError(
            "A base precisa ter pelo menos 3 observações para split em treino/val/teste."
        )

    train_end = int(n * train_size)
    val_end = train_end + int(n * val_size)

    # garantir pelo menos 1 amostra em cada conjunto
    if train_end < 1:
        raise SplitError("Treino ficou com menos de 1 observação.")
    if val_end - train_end < 1:
        raise SplitError("Validação ficou com menos de 1 observação.")
    if n - val_end < 1:
        raise SplitError("Teste ficou com menos de 1 observação.")

    df_train = df.iloc[:train_end].copy()
    df_val = df.iloc[train_end:val_end].copy()
    df_test = df.iloc[val_end:].copy()

    split_report = {
        "n_total": n,
        "n_train": len(df_train),
        "n_val": len(df_val),
        "n_test": len(df_test),
        "train_fraction_real": len(df_train) / n,
        "val_fraction_real": len(df_val) / n,
        "test_fraction_real": len(df_test) / n,
        "train_start": df_train[datetime_col].min(),
        "train_end": df_train[datetime_col].max(),
        "val_start": df_val[datetime_col].min(),
        "val_end": df_val[datetime_col].max(),
        "test_start": df_test[datetime_col].min(),
        "test_end": df_test[datetime_col].max(),
    }

    return df_train, df_val, df_test, split_report


if __name__ == "__main__":
    from src.data.resolver import resolve_input
    from src.data.loader import load_dataset
    from src.data.validator import validate_dataset
    from src.data.preprocessing import run_preprocessing

    metadata = resolve_input(exchanger_id="P-51AB")
    df = load_dataset(metadata)
    df_valid, validation_report = validate_dataset(df)
    df_proc, log_df, summary, plot_path = run_preprocessing(df_valid, metadata)

    df_train, df_val, df_test, split_report = temporal_split(df_proc)

    print("\nTEMPORAL SPLIT OK\n")
    for k, v in split_report.items():
        print(f"{k}: {v}")