from __future__ import annotations

from typing import Tuple, Dict, Any
import pandas as pd


class ValidationError(Exception):
    """Erro base para validação de dataset."""


REQUIRED_COLUMNS = [
    "datetime",
    "flow_1",
    "flow_2",
    "temp_1",
    "temp_2",
    "temp_3",
    "temp_4",
    "rf",
]


# =========================
# ETAPA 1 — CHECAGEM DE COLUNAS
# =========================
def check_required_columns(df: pd.DataFrame) -> None:
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValidationError(
            f"Colunas obrigatórias ausentes após load: {missing}"
        )


# =========================
# ETAPA 2 — CONVERSÃO DE TIPOS
# =========================
def coerce_types(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # datetime
    df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")

    # numéricos
    numeric_cols = [
        "flow_1",
        "flow_2",
        "temp_1",
        "temp_2",
        "temp_3",
        "temp_4",
        "rf",
    ]

    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


# =========================
# ETAPA 3 — LIMPEZA BÁSICA
# =========================
def clean_basic(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    df = df.copy()

    report = {}

    report["n_rows_initial"] = len(df)

    # remover duplicatas
    before = len(df)
    df = df.drop_duplicates()
    report["duplicates_removed"] = before - len(df)

    # remover linhas com NA nas colunas obrigatórias
    before = len(df)
    df = df.dropna(subset=REQUIRED_COLUMNS)
    report["missing_removed"] = before - len(df)

    report["n_rows_final"] = len(df)

    return df, report


# =========================
# ETAPA 4 — ORDENAÇÃO TEMPORAL
# =========================
def sort_by_datetime(df: pd.DataFrame) -> pd.DataFrame:
    return df.sort_values("datetime").reset_index(drop=True)


# =========================
# ETAPA 5 — VALIDAÇÃO FINAL
# =========================
def validate_dataset(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Pipeline completo de validação.

    Returns:
        df_validado, report
    """

    # 1. colunas
    check_required_columns(df)

    # 2. tipos
    df = coerce_types(df)

    # 3. limpeza
    df, report = clean_basic(df)

    # 4. ordenação
    df = sort_by_datetime(df)

    # 5. validações finais
    report["datetime_null"] = df["datetime"].isna().sum()
    report["final_rows"] = len(df)

    if report["final_rows"] == 0:
        raise ValidationError("Dataset vazio após validação.")

    return df, report


# =========================
# TESTE RÁPIDO
# =========================
if __name__ == "__main__":
    from src.data.resolver import resolve_input
    from src.data.loader import load_dataset

    try:
        metadata = resolve_input(
            exchanger_id="P-51AB",
            catalog_path="metadata/exchangers_catalog.csv",
        )

        df = load_dataset(metadata)

        df_valid, report = validate_dataset(df)

        print("\nVALIDAÇÃO OK\n")
        print("Shape final:", df_valid.shape)
        print("\nReport:")
        for k, v in report.items():
            print(f"{k}: {v}")

        print("\nHead:")
        print(df_valid.head())

    except Exception as e:
        print(f"[ERRO] {e}")