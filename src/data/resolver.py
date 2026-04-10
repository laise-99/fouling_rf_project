from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd


DEFAULT_CATALOG_PATH = Path("metadata/exchangers_catalog.csv")


class ResolverError(Exception):
    """Erro base para o módulo de resolução de datasets."""


class CatalogNotFoundError(ResolverError):
    """Lançado quando o catálogo não é encontrado."""


class CatalogSchemaError(ResolverError):
    """Lançado quando o catálogo não possui as colunas obrigatórias."""


class DatasetResolutionError(ResolverError):
    """Lançado quando não é possível resolver o dataset solicitado."""


REQUIRED_CATALOG_COLUMNS = {
    "exchanger_id",
    "file_name",
    "file_path",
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


OPTIONAL_CATALOG_COLUMNS = {
    "period_col",
    "exchanger_col",
    "active",
}


def load_catalog(catalog_path: str | Path = DEFAULT_CATALOG_PATH) -> pd.DataFrame:
    """
    Carrega o catálogo de trocadores.

    Parameters
    ----------
    catalog_path : str | Path
        Caminho para o arquivo exchangers_catalog.csv.

    Returns
    -------
    pd.DataFrame
        DataFrame do catálogo validado.

    Raises
    ------
    CatalogNotFoundError
        Se o arquivo do catálogo não existir.
    CatalogSchemaError
        Se faltarem colunas obrigatórias.
    """
    catalog_path = Path(catalog_path)

    if not catalog_path.exists():
        raise CatalogNotFoundError(
            f"Catálogo não encontrado em: {catalog_path.resolve()}"
        )

    df = pd.read_csv(catalog_path)

    missing = REQUIRED_CATALOG_COLUMNS - set(df.columns)
    if missing:
        raise CatalogSchemaError(
            "O catálogo está incompleto. "
            f"Colunas obrigatórias ausentes: {sorted(missing)}"
        )

    if df["exchanger_id"].isna().any():
        raise CatalogSchemaError(
            "A coluna 'exchanger_id' contém valores nulos."
        )

    if df["exchanger_id"].duplicated().any():
        duplicated_ids = df.loc[df["exchanger_id"].duplicated(), "exchanger_id"].tolist()
        raise CatalogSchemaError(
            "A coluna 'exchanger_id' deve ser única. "
            f"Duplicados encontrados: {duplicated_ids}"
        )

    return df


def _normalize_str(value: Any) -> str:
    """Normaliza string para comparação robusta."""
    return str(value).strip()


def _row_to_metadata(row: pd.Series, catalog_path: str | Path) -> Dict[str, Any]:
    """
    Converte uma linha do catálogo em um dicionário padronizado de metadados.
    """
    catalog_path = Path(catalog_path)
    project_root = catalog_path.parent.parent if catalog_path.parent.name == "metadata" else Path(".")

    file_path_raw = Path(_normalize_str(row["file_path"]))
    file_path_abs = file_path_raw if file_path_raw.is_absolute() else (project_root / file_path_raw)

    metadata = {
        "exchanger_id": _normalize_str(row["exchanger_id"]),
        "file_name": _normalize_str(row["file_name"]),
        "file_path": str(file_path_raw),
        "file_path_abs": str(file_path_abs.resolve()),
        "separator": _normalize_str(row["separator"]),
        "datetime_col": _normalize_str(row["datetime_col"]),
        "target_col": _normalize_str(row["target_col"]),
        "flow_1_col": _normalize_str(row["flow_1_col"]),
        "flow_2_col": _normalize_str(row["flow_2_col"]),
        "temp_1_col": _normalize_str(row["temp_1_col"]),
        "temp_2_col": _normalize_str(row["temp_2_col"]),
        "temp_3_col": _normalize_str(row["temp_3_col"]),
        "temp_4_col": _normalize_str(row["temp_4_col"]),
        "period_col": _normalize_str(row["period_col"]) if "period_col" in row and pd.notna(row["period_col"]) else None,
        "exchanger_col": _normalize_str(row["exchanger_col"]) if "exchanger_col" in row and pd.notna(row["exchanger_col"]) else None,
        "active": int(row["active"]) if "active" in row and pd.notna(row["active"]) else 1,
    }

    return metadata


def resolve_by_exchanger_id(
    exchanger_id: str,
    catalog_path: str | Path = DEFAULT_CATALOG_PATH,
    only_active: bool = True,
) -> Dict[str, Any]:
    """
    Resolve os metadados de um dataset a partir do exchanger_id.

    Parameters
    ----------
    exchanger_id : str
        Identificador do trocador, ex.: 'P-51AB'.
    catalog_path : str | Path
        Caminho para o catálogo.
    only_active : bool
        Se True, retorna apenas trocadores com active = 1.

    Returns
    -------
    dict
        Dicionário padronizado com os metadados do trocador.

    Raises
    ------
    DatasetResolutionError
        Se o trocador não for encontrado ou estiver inativo.
    """
    df = load_catalog(catalog_path)
    exchanger_id = _normalize_str(exchanger_id)

    mask = df["exchanger_id"].astype(str).str.strip() == exchanger_id
    matches = df.loc[mask]

    if matches.empty:
        available = sorted(df["exchanger_id"].astype(str).tolist())
        raise DatasetResolutionError(
            f"Trocador '{exchanger_id}' não encontrado no catálogo. "
            f"Disponíveis: {available}"
        )

    row = matches.iloc[0]

    if only_active and "active" in df.columns:
        active_value = int(row["active"]) if pd.notna(row["active"]) else 1
        if active_value != 1:
            raise DatasetResolutionError(
                f"O trocador '{exchanger_id}' foi encontrado, mas está marcado como inativo."
            )

    return _row_to_metadata(row, catalog_path)


def resolve_by_data_path(
    data_path: str | Path,
    catalog_path: str | Path = DEFAULT_CATALOG_PATH,
    only_active: bool = True,
) -> Dict[str, Any]:
    """
    Resolve os metadados de um dataset a partir do caminho do arquivo.

    O caminho informado é comparado com:
    - file_path
    - file_name

    Parameters
    ----------
    data_path : str | Path
        Caminho do arquivo CSV ou nome do arquivo.
    catalog_path : str | Path
        Caminho para o catálogo.
    only_active : bool
        Se True, retorna apenas trocadores com active = 1.

    Returns
    -------
    dict
        Dicionário padronizado com os metadados do trocador.

    Raises
    ------
    DatasetResolutionError
        Se o arquivo não for encontrado no catálogo.
    """
    df = load_catalog(catalog_path)
    data_path = Path(data_path)

    data_path_str = _normalize_str(data_path)
    data_name = _normalize_str(data_path.name)

    file_path_series = df["file_path"].astype(str).str.strip()
    file_name_series = df["file_name"].astype(str).str.strip()

    mask = (file_path_series == data_path_str) | (file_name_series == data_name)
    matches = df.loc[mask]

    if matches.empty:
        raise DatasetResolutionError(
            f"Arquivo '{data_path_str}' não encontrado no catálogo "
            "nem por file_path nem por file_name."
        )

    row = matches.iloc[0]

    if only_active and "active" in df.columns:
        active_value = int(row["active"]) if pd.notna(row["active"]) else 1
        if active_value != 1:
            raise DatasetResolutionError(
                f"O arquivo '{data_path_str}' foi encontrado, mas o trocador correspondente está inativo."
            )

    return _row_to_metadata(row, catalog_path)


def resolve_input(
    exchanger_id: Optional[str] = None,
    data_path: Optional[str | Path] = None,
    catalog_path: str | Path = DEFAULT_CATALOG_PATH,
    only_active: bool = True,
) -> Dict[str, Any]:
    """
    Resolve os metadados do dataset a partir de exchanger_id ou data_path.

    Regras:
    - deve ser informado exatamente um entre exchanger_id e data_path.

    Parameters
    ----------
    exchanger_id : str | None
        ID do trocador.
    data_path : str | Path | None
        Caminho do arquivo de dados.
    catalog_path : str | Path
        Caminho do catálogo.
    only_active : bool
        Se True, resolve apenas trocadores ativos.

    Returns
    -------
    dict
        Metadados padronizados do dataset.

    Raises
    ------
    DatasetResolutionError
        Se a entrada for ambígua ou ausente.
    """
    if exchanger_id and data_path:
        raise DatasetResolutionError(
            "Informe apenas um entre 'exchanger_id' e 'data_path', não ambos."
        )

    if not exchanger_id and not data_path:
        raise DatasetResolutionError(
            "É necessário informar 'exchanger_id' ou 'data_path'."
        )

    if exchanger_id:
        return resolve_by_exchanger_id(
            exchanger_id=exchanger_id,
            catalog_path=catalog_path,
            only_active=only_active,
        )

    return resolve_by_data_path(
        data_path=data_path,
        catalog_path=catalog_path,
        only_active=only_active,
    )


if __name__ == "__main__":
    # Exemplo rápido de uso
    try:
        metadata = resolve_input(exchanger_id="P-51AB")
        print("Metadados resolvidos com sucesso:")
        for k, v in metadata.items():
            print(f"{k}: {v}")
    except ResolverError as exc:
        print(f"[ERRO] {exc}")