from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import pandas as pd


class LoaderError(Exception):
    """Erro base para o módulo de carregamento."""


class FileLoadError(LoaderError):
    """Erro ao localizar ou ler o arquivo de dados."""


class ColumnMappingError(LoaderError):
    """Erro relacionado ao mapeamento de colunas."""


REQUIRED_METADATA_FIELDS = {
    "file_path_abs",
    "separator",
    "datetime_col",
    "target_col",
    "flow_1_col",
    "flow_2_col",
    "temp_1_col",
    "temp_2_col",
    "temp_3_col",
    "temp_4_col",
}


OPTIONAL_METADATA_FIELDS = {
    "period_col",
    "exchanger_col",
    "exchanger_id",
}


def validate_metadata_for_loading(metadata: Dict[str, Any]) -> None:
    """
    Verifica se os metadados possuem os campos mínimos para leitura e padronização.

    Parameters
    ----------
    metadata : dict
        Dicionário retornado pelo resolver.

    Raises
    ------
    ColumnMappingError
        Se faltarem campos obrigatórios nos metadados.
    """
    missing = REQUIRED_METADATA_FIELDS - set(metadata.keys())
    if missing:
        raise ColumnMappingError(
            "Metadados insuficientes para o carregamento. "
            f"Campos ausentes: {sorted(missing)}"
        )


def build_column_mapping(metadata: Dict[str, Any]) -> Dict[str, str]:
    """
    Monta o dicionário de renomeação das colunas brutas para os nomes internos do projeto.

    Parameters
    ----------
    metadata : dict
        Metadados do dataset.

    Returns
    -------
    dict
        Mapeamento de colunas no formato {coluna_original: coluna_padronizada}.
    """
    validate_metadata_for_loading(metadata)

    mapping = {
        metadata["datetime_col"]: "datetime",
        metadata["flow_1_col"]: "flow_1",
        metadata["flow_2_col"]: "flow_2",
        metadata["temp_1_col"]: "temp_1",
        metadata["temp_2_col"]: "temp_2",
        metadata["temp_3_col"]: "temp_3",
        metadata["temp_4_col"]: "temp_4",
        metadata["target_col"]: "rf",
    }

    period_col = metadata.get("period_col")
    if period_col:
        mapping[period_col] = "periodo"

    exchanger_col = metadata.get("exchanger_col")
    if exchanger_col:
        mapping[exchanger_col] = "trocador"

    return mapping


def load_raw_dataset(metadata: Dict[str, Any], **read_csv_kwargs) -> pd.DataFrame:
    """
    Lê o arquivo bruto a partir dos metadados resolvidos.

    Parameters
    ----------
    metadata : dict
        Metadados do dataset.
    **read_csv_kwargs
        Argumentos extras repassados ao pandas.read_csv.

    Returns
    -------
    pd.DataFrame
        DataFrame bruto lido do arquivo.

    Raises
    ------
    FileLoadError
        Se o arquivo não existir ou falhar na leitura.
    """
    validate_metadata_for_loading(metadata)

    file_path = Path(metadata["file_path_abs"])
    separator = metadata["separator"]

    if not file_path.exists():
        raise FileLoadError(
            f"Arquivo de dados não encontrado em: {file_path}"
        )

    try:
        df = pd.read_csv(file_path, sep=separator, **read_csv_kwargs)
    except Exception as exc:
        raise FileLoadError(
            f"Falha ao ler o arquivo '{file_path.name}'. Erro original: {exc}"
        ) from exc

    return df


def check_raw_columns(df: pd.DataFrame, metadata: Dict[str, Any]) -> None:
    """
    Verifica se as colunas informadas nos metadados existem no DataFrame bruto.

    Parameters
    ----------
    df : pd.DataFrame
        Base bruta carregada.
    metadata : dict
        Metadados do dataset.

    Raises
    ------
    ColumnMappingError
        Se alguma coluna esperada não existir no arquivo.
    """
    expected_raw_columns = [
        metadata["datetime_col"],
        metadata["flow_1_col"],
        metadata["flow_2_col"],
        metadata["temp_1_col"],
        metadata["temp_2_col"],
        metadata["temp_3_col"],
        metadata["temp_4_col"],
        metadata["target_col"],
    ]

    if metadata.get("period_col"):
        expected_raw_columns.append(metadata["period_col"])

    if metadata.get("exchanger_col"):
        expected_raw_columns.append(metadata["exchanger_col"])

    missing = [col for col in expected_raw_columns if col not in df.columns]
    if missing:
        raise ColumnMappingError(
            "O arquivo foi carregado, mas não contém todas as colunas esperadas. "
            f"Ausentes: {missing}"
        )


def standardize_columns(df: pd.DataFrame, metadata: Dict[str, Any]) -> pd.DataFrame:
    """
    Renomeia as colunas da base bruta para os nomes internos do projeto.

    Parameters
    ----------
    df : pd.DataFrame
        Base bruta.
    metadata : dict
        Metadados do dataset.

    Returns
    -------
    pd.DataFrame
        DataFrame com colunas padronizadas.

    Raises
    ------
    ColumnMappingError
        Se houver conflito ou ausência de colunas.
    """
    check_raw_columns(df, metadata)

    mapping = build_column_mapping(metadata)

    # Detectar possível colisão no mapeamento, caso duas colunas diferentes
    # fossem mapeadas para o mesmo nome interno por erro no catálogo.
    standardized_names = list(mapping.values())
    duplicates = {name for name in standardized_names if standardized_names.count(name) > 1}
    if duplicates:
        raise ColumnMappingError(
            "O mapeamento de colunas gerou nomes padronizados duplicados. "
            f"Verifique o catálogo. Duplicados: {sorted(duplicates)}"
        )

    df_std = df.rename(columns=mapping).copy()

    return df_std


def add_missing_optional_columns(
    df: pd.DataFrame,
    metadata: Dict[str, Any],
    fill_with_exchanger_id: bool = True,
) -> pd.DataFrame:
    """
    Garante a existência das colunas opcionais 'periodo' e 'trocador'.

    Regras:
    - Se 'periodo' não existir, cria com NA.
    - Se 'trocador' não existir, cria com exchanger_id (quando disponível) ou NA.

    Parameters
    ----------
    df : pd.DataFrame
        Base já padronizada.
    metadata : dict
        Metadados do dataset.
    fill_with_exchanger_id : bool
        Se True, preenche 'trocador' com exchanger_id quando a coluna não existir.

    Returns
    -------
    pd.DataFrame
        DataFrame com colunas opcionais garantidas.
    """
    df = df.copy()

    if "periodo" not in df.columns:
        df["periodo"] = pd.NA

    if "trocador" not in df.columns:
        if fill_with_exchanger_id and metadata.get("exchanger_id"):
            df["trocador"] = metadata["exchanger_id"]
        else:
            df["trocador"] = pd.NA

    return df


def reorder_standard_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Reordena as colunas padronizadas em uma sequência lógica.

    Parameters
    ----------
    df : pd.DataFrame
        Base padronizada.

    Returns
    -------
    pd.DataFrame
        DataFrame com colunas reordenadas.
    """
    preferred_order = [
        "datetime",
        "flow_1",
        "flow_2",
        "temp_1",
        "temp_2",
        "temp_3",
        "temp_4",
        "rf",
        "periodo",
        "trocador",
    ]

    existing = [col for col in preferred_order if col in df.columns]
    others = [col for col in df.columns if col not in existing]

    return df[existing + others].copy()


def load_dataset(metadata: Dict[str, Any], **read_csv_kwargs) -> pd.DataFrame:
    """
    Fluxo completo de carregamento e padronização da base.

    Etapas:
    1. lê o CSV bruto;
    2. verifica se as colunas do catálogo existem;
    3. renomeia para os nomes internos;
    4. garante colunas opcionais;
    5. reordena colunas.

    Parameters
    ----------
    metadata : dict
        Metadados resolvidos pelo resolver.
    **read_csv_kwargs
        Argumentos extras para pandas.read_csv.

    Returns
    -------
    pd.DataFrame
        DataFrame padronizado.
    """
    df_raw = load_raw_dataset(metadata, **read_csv_kwargs)
    df_std = standardize_columns(df_raw, metadata)
    df_std = add_missing_optional_columns(df_std, metadata)
    df_std = reorder_standard_columns(df_std)

    return df_std


if __name__ == "__main__":
    # Exemplo de teste manual
    from src.data.resolver import resolve_input

    try:
        metadata = resolve_input(
            exchanger_id="P-51AB",
            catalog_path="metadata/exchangers_catalog.csv",
        )
        df = load_dataset(metadata)

        print("\nBase carregada e padronizada com sucesso.\n")
        print("Shape:", df.shape)
        print("\nColunas padronizadas:")
        print(df.columns.tolist())
        print("\nPrimeiras linhas:")
        print(df.head())
    except Exception as exc:
        print(f"[ERRO] {exc}")