from __future__ import annotations

import argparse

from src.pipeline.run_pipeline import run_full_pipeline


def parse_args():
    parser = argparse.ArgumentParser(
        description="Pipeline de predição de rf em trocadores de calor."
    )

    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--exchanger",
        type=str,
        help="ID do trocador no catálogo, ex.: P-51AB",
    )
    group.add_argument(
        "--data",
        type=str,
        help="Caminho direto para o arquivo de dados",
    )

    parser.add_argument(
        "--model",
        type=str,
        choices=["ols", "symbolic", "both"],
        default="both",
        help="Modelo a executar",
    )

    parser.add_argument(
        "--catalog",
        type=str,
        default="metadata/exchangers_catalog.csv",
        help="Caminho para o catálogo de trocadores",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    run_ols = args.model in {"ols", "both"}
    run_symbolic = args.model in {"symbolic", "both"}

    result = run_full_pipeline(
        exchanger_id=args.exchanger,
        data_path=args.data,
        catalog_path=args.catalog,
        run_ols=run_ols,
        run_symbolic=run_symbolic,
    )

    print("\nPIPELINE EXECUTADO COM SUCESSO\n")
    print(f"Trocador: {result['metadata']['exchanger_id']}")
    print("\nValidação:")
    print(result["validation_report"])

    print("\nPré-processamento:")
    print(result["preprocessing_summary"])

    print("\nSplit:")
    print(result["split_report"])

    if "ols" in result:
        print("\nMétricas OLS:")
        print(result["ols"]["metrics_df"])

    if "symbolic" in result:
        print("\nMétricas Regressão Simbólica:")
        print(result["symbolic"]["metrics_df"])

    if "comparison" in result:
        print("\nComparação estatística:")
        print(result["comparison"]["stats_df"])


if __name__ == "__main__":
    main()