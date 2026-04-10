from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd


REQUIRED_COLUMNS = [
    "exchanger_id",
    "file_name",
    "file_path",
    "separator",
    "datetime_col",
    "period_col",
    "exchanger_col",
    "target_col",
    "flow_1_col",
    "flow_2_col",
    "temp_1_col",
    "temp_2_col",
    "temp_3_col",
    "temp_4_col",
    "active",
]


def load_catalog(catalog_path: Path) -> pd.DataFrame:
    """
    Carrega o catálogo existente. Se não existir, cria um DataFrame vazio
    com a estrutura esperada.
    """
    if not catalog_path.exists():
        return pd.DataFrame(columns=REQUIRED_COLUMNS)

    df = pd.read_csv(catalog_path)

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"Catálogo sem colunas obrigatórias: {missing}"
        )

    return df


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Adiciona ou atualiza um trocador em metadata/exchangers_catalog.csv"
    )

    parser.add_argument(
        "--catalog",
        type=str,
        default="metadata/exchangers_catalog.csv",
        help="Caminho do catálogo de trocadores.",
    )

    parser.add_argument("--exchanger-id", required=True, type=str)
    parser.add_argument("--file-name", required=True, type=str)
    parser.add_argument("--file-path", required=True, type=str)
    parser.add_argument("--separator", default=";", type=str)

    parser.add_argument("--datetime-col", default="Descricao", type=str)
    parser.add_argument("--period-col", default="periodo", type=str)
    parser.add_argument("--exchanger-col", default="trocador", type=str)

    parser.add_argument("--target-col", required=True, type=str)
    parser.add_argument("--flow-1-col", required=True, type=str)
    parser.add_argument("--flow-2-col", required=True, type=str)
    parser.add_argument("--temp-1-col", required=True, type=str)
    parser.add_argument("--temp-2-col", required=True, type=str)
    parser.add_argument("--temp-3-col", required=True, type=str)
    parser.add_argument("--temp-4-col", required=True, type=str)

    parser.add_argument(
        "--active",
        default=1,
        type=int,
        help="1 para ativo, 0 para inativo.",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Sobrescreve a linha caso o exchanger_id já exista.",
    )

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    catalog_path = Path(args.catalog)
    catalog_path.parent.mkdir(parents=True, exist_ok=True)

    df = load_catalog(catalog_path)

    new_row = {
        "exchanger_id": args.exchanger_id,
        "file_name": args.file_name,
        "file_path": args.file_path,
        "separator": args.separator,
        "datetime_col": args.datetime_col,
        "period_col": args.period_col,
        "exchanger_col": args.exchanger_col,
        "target_col": args.target_col,
        "flow_1_col": args.flow_1_col,
        "flow_2_col": args.flow_2_col,
        "temp_1_col": args.temp_1_col,
        "temp_2_col": args.temp_2_col,
        "temp_3_col": args.temp_3_col,
        "temp_4_col": args.temp_4_col,
        "active": args.active,
    }

    exists_mask = (
        df["exchanger_id"].astype(str).str.strip()
        == str(args.exchanger_id).strip()
    )

    if exists_mask.any():
        if not args.overwrite:
            raise ValueError(
                f"O exchanger_id '{args.exchanger_id}' já existe no catálogo. "
                "Use --overwrite para sobrescrever."
            )

        df.loc[exists_mask, REQUIRED_COLUMNS] = [
            new_row[c] for c in REQUIRED_COLUMNS
        ]
        action = "atualizado"
    else:
        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
        action = "adicionado"

    df = df[REQUIRED_COLUMNS].sort_values("exchanger_id").reset_index(drop=True)
    df.to_csv(catalog_path, index=False, encoding="utf-8")

    print(f"Catálogo atualizado com sucesso: {catalog_path}")
    print(f"Trocador {action}: {args.exchanger_id}")


if __name__ == "__main__":
    main()