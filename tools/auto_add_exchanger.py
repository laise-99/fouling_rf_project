from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd
import subprocess


def guess_columns(columns):
    """
    Heurística simples para sugerir colunas.
    """
    cols_lower = {c.lower(): c for c in columns}

    def find(keyword):
        return [cols_lower[c] for c in cols_lower if keyword in c]

    suggestions = {
        "datetime": find("descr"),
        "rf": find("rf"),
        "flow": find("vaz"),
        "temp": find("temp"),
    }

    return suggestions


def print_suggestions(suggestions):
    print("\nSugestões automáticas:")
    for k, v in suggestions.items():
        print(f"{k}: {v}")


def ask(prompt, default=None):
    val = input(f"{prompt} [{default}]: ")
    return val.strip() if val.strip() else default


def main():
    parser = argparse.ArgumentParser(
        description="Detecta colunas automaticamente e adiciona trocador ao catálogo"
    )
    parser.add_argument("--file", required=True, help="Caminho do CSV")
    parser.add_argument("--separator", default=";", help="Separador")
    parser.add_argument("--catalog", default="metadata/exchangers_catalog.csv")

    args = parser.parse_args()

    file_path = Path(args.file)

    if not file_path.exists():
        raise FileNotFoundError(f"Arquivo não encontrado: {file_path}")

    print("\nLendo arquivo...")
    df = pd.read_csv(file_path, sep=args.separator, nrows=100)

    print("\nColunas detectadas:")
    for c in df.columns:
        print("-", c)

    suggestions = guess_columns(df.columns)
    print_suggestions(suggestions)

    print("\n--- CONFIRMAÇÃO ---")

    exchanger_id = ask("Exchanger ID", file_path.stem)
    target_col = ask("Coluna target (rf)", suggestions["rf"][0] if suggestions["rf"] else None)

    flow_1 = ask("Flow 1", suggestions["flow"][0] if len(suggestions["flow"]) > 0 else None)
    flow_2 = ask("Flow 2", suggestions["flow"][1] if len(suggestions["flow"]) > 1 else None)

    temp_1 = ask("Temp 1", suggestions["temp"][0] if len(suggestions["temp"]) > 0 else None)
    temp_2 = ask("Temp 2", suggestions["temp"][1] if len(suggestions["temp"]) > 1 else None)
    temp_3 = ask("Temp 3", suggestions["temp"][2] if len(suggestions["temp"]) > 2 else None)
    temp_4 = ask("Temp 4", suggestions["temp"][3] if len(suggestions["temp"]) > 3 else None)

    datetime_col = ask("Datetime column", suggestions["datetime"][0] if suggestions["datetime"] else "Descricao")

    print("\nRegistrando no catálogo...")

    cmd = [
        "python",
        "tools/add_exchanger.py",
        "--catalog", args.catalog,
        "--exchanger-id", exchanger_id,
        "--file-name", file_path.name,
        "--file-path", str(file_path),
        "--separator", args.separator,
        "--datetime-col", datetime_col,
        "--target-col", target_col,
        "--flow-1-col", flow_1,
        "--flow-2-col", flow_2,
        "--temp-1-col", temp_1,
        "--temp-2-col", temp_2,
        "--temp-3-col", temp_3,
        "--temp-4-col", temp_4,
    ]

    subprocess.run(cmd)

    print("\nTrocador adicionado com sucesso!")
    print(f"Agora você pode rodar:\npython main.py --exchanger {exchanger_id}")


if __name__ == "__main__":
    main()