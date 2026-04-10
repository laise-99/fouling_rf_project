from __future__ import annotations

from typing import Dict, Any, Optional

from src.data.resolver import resolve_input
from src.data.loader import load_dataset
from src.data.validator import validate_dataset
from src.data.preprocessing import run_preprocessing
from src.split.temporal_split import temporal_split
from src.models.ols_model import run_ols_pipeline
from src.models.symbolic_model import run_symbolic_pipeline
from src.evaluation.residuals import run_residual_analysis
from src.evaluation.statistical_comparison import run_statistical_comparison


class PipelineError(Exception):
    """Erro base do pipeline principal."""


def run_full_pipeline(
    exchanger_id: Optional[str] = None,
    data_path: Optional[str] = None,
    catalog_path: str = "metadata/exchangers_catalog.csv",
    run_ols: bool = True,
    run_symbolic: bool = True,
) -> Dict[str, Any]:
    """
    Executa o pipeline completo de modelagem de rf.

    Parameters
    ----------
    exchanger_id : str | None
        ID do trocador no catálogo.
    data_path : str | None
        Caminho direto para o arquivo de dados.
    catalog_path : str
        Caminho do catálogo de trocadores.
    run_ols : bool
        Se True, executa o modelo OLS.
    run_symbolic : bool
        Se True, executa o modelo simbólico.

    Returns
    -------
    dict
        Dicionário com todos os artefatos e relatórios do pipeline.
    """
    if not run_ols and not run_symbolic:
        raise PipelineError(
            "Pelo menos um modelo deve ser executado: run_ols=True ou run_symbolic=True."
        )

    # 1. Resolver
    metadata = resolve_input(
        exchanger_id=exchanger_id,
        data_path=data_path,
        catalog_path=catalog_path,
    )

    # 2. Load
    df = load_dataset(metadata)

    # 3. Validate
    df_valid, validation_report = validate_dataset(df)

    # 4. Preprocess
    df_proc, iqr_log_df, preprocessing_summary, preprocessing_plot_path = run_preprocessing(
        df_valid,
        metadata,
    )

    # 5. Split
    df_train, df_val, df_test, split_report = temporal_split(df_proc)

    results: Dict[str, Any] = {
        "metadata": metadata,
        "validation_report": validation_report,
        "preprocessing_summary": preprocessing_summary,
        "preprocessing_plot_path": str(preprocessing_plot_path),
        "iqr_log_df": iqr_log_df,
        "split_report": split_report,
    }

    # 6. OLS
    if run_ols:
        ols_result = run_ols_pipeline(
            df_train=df_train,
            df_val=df_val,
            df_test=df_test,
            exchanger_id=metadata["exchanger_id"],
        )

        ols_residuals = run_residual_analysis(
            predictions_df=ols_result["predictions_df"],
            exchanger_id=metadata["exchanger_id"],
            model_name="ols",
        )

        results["ols"] = ols_result
        results["ols_residuals"] = ols_residuals

    # 7. Symbolic
    if run_symbolic:
        symbolic_result = run_symbolic_pipeline(
            df_train=df_train,
            df_val=df_val,
            df_test=df_test,
            exchanger_id=metadata["exchanger_id"],
        )

        symbolic_residuals = run_residual_analysis(
            predictions_df=symbolic_result["predictions_df"],
            exchanger_id=metadata["exchanger_id"],
            model_name="symbolic",
        )

        results["symbolic"] = symbolic_result
        results["symbolic_residuals"] = symbolic_residuals

    # 8. Comparação estatística
    if run_ols and run_symbolic:
        comparison_result = run_statistical_comparison(
            ols_predictions_df=results["ols"]["predictions_df"],
            symbolic_predictions_df=results["symbolic"]["predictions_df"],
            exchanger_id=metadata["exchanger_id"],
        )
        results["comparison"] = comparison_result

    return results


if __name__ == "__main__":
    result = run_full_pipeline(exchanger_id="P-51AB", run_ols=True, run_symbolic=True)

    print("\nFULL PIPELINE OK\n")
    print("Exchanger:", result["metadata"]["exchanger_id"])
    print("Validation report:", result["validation_report"])
    print("Preprocessing summary:", result["preprocessing_summary"])
    print("Split report:", result["split_report"])

    if "ols" in result:
        print("\nOLS metrics:")
        print(result["ols"]["metrics_df"])

    if "symbolic" in result:
        print("\nSymbolic metrics:")
        print(result["symbolic"]["metrics_df"])

    if "comparison" in result:
        print("\nComparison metrics:")
        print(result["comparison"]["metrics_df"])
        print("\nComparison stats:")
        print(result["comparison"]["stats_df"])