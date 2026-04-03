"""
Regla de Oro para clasificación de epítopos por consenso.

Un residuo se clasifica como epítopo (TRUE) ÚNICAMENTE si sus scores
superan SIMULTÁNEAMENTE los umbrales de los predictores disponibles
(Lógica AND estricta sobre predictores con datos reales).

Los umbrales son configurables desde el sidebar de Streamlit.
"""

import pandas as pd
from typing import Dict


# Umbrales por defecto (ajustables desde sidebar)
DEFAULT_THRESHOLDS = {
    "score_abcpred": 0.51,
    "score_bepipred": 0.50,
    "score_iedb": 0.50,
    "score_bcepred": 0.50,
}


def apply_consensus(
    df: pd.DataFrame,
    thresholds: Dict[str, float],
    active_predictors: Dict[str, bool] = None,
) -> pd.DataFrame:
    """
    Aplica la Regla de Oro y agrega columnas de decisión al DataFrame.

    Para cada predictor ACTIVO, agrega una columna booleana '{predictor}_pass'
    y una columna final 'consensus' (True solo si TODOS los activos pasan).

    Parámetros
    ----------
    df : pd.DataFrame
        DataFrame completo con todas las columnas de score.
    thresholds : dict
        Diccionario {nombre_columna: umbral} con los umbrales actuales.
    active_predictors : dict, opcional
        Diccionario {nombre_columna: bool} indicando cuáles predictores
        tuvieron datos reales. Si es None, se usan todos los disponibles.

    Retorna
    -------
    pd.DataFrame con columnas adicionales:
        - abcpred_pass, bepipred_pass, iedb_pass, bcepred_pass (bool)
        - consensus (bool): TRUE solo si todos los predictores activos pasan
        - epitope_label (str): "EPÍTOPO" o "-"
    """
    result = df.copy()
    pass_cols = []

    for score_col, threshold in thresholds.items():
        if score_col not in result.columns:
            continue

        # Si el predictor no tuvo datos (todo 0), excluirlo del consenso
        if active_predictors is not None:
            if not active_predictors.get(score_col, True):
                continue

        pass_col = score_col.replace("score_", "") + "_pass"
        result[pass_col] = result[score_col] >= threshold
        pass_cols.append(pass_col)

    if pass_cols:
        result["consensus"] = result[pass_cols].all(axis=1)
    else:
        result["consensus"] = False

    result["epitope_label"] = result["consensus"].map({True: "EPÍTOPO", False: "-"})

    return result


def get_epitope_regions(df: pd.DataFrame, min_length: int = 6) -> pd.DataFrame:
    """
    Identifica regiones continuas de consenso (epítopos de longitud ≥ min_length).

    Útil para el reporte final: muestra solo los epítopos "sólidos",
    no residuos individuales aislados.

    Retorna
    -------
    pd.DataFrame con columnas:
        - epitope_id (int)
        - start (int)
        - end (int)
        - length (int)
        - sequence (str): subsecuencia del epítopo
        - avg_score_abcpred, avg_score_bepipred, avg_score_iedb, avg_score_bcepred
    """
    epitopes = []
    in_epitope = False
    start = 0
    current_seq = []

    for _, row in df.iterrows():
        if row.get("consensus", False):
            if not in_epitope:
                in_epitope = True
                start = int(row["position"])
                current_seq = []
            current_seq.append(row["residue"])
        else:
            if in_epitope:
                end = start + len(current_seq) - 1
                if len(current_seq) >= min_length:
                    region_df = df[
                        (df["position"] >= start) & (df["position"] <= end)
                    ]
                    epitopes.append({
                        "epitope_id": len(epitopes) + 1,
                        "inicio": start,
                        "fin": end,
                        "longitud": len(current_seq),
                        "secuencia": "".join(current_seq),
                        "prom_abcpred": round(region_df["score_abcpred"].mean(), 4) if "score_abcpred" in region_df.columns else 0,
                        "prom_bepipred": round(region_df["score_bepipred"].mean(), 4) if "score_bepipred" in region_df.columns else 0,
                        "prom_iedb": round(region_df["score_iedb"].mean(), 4) if "score_iedb" in region_df.columns else 0,
                        "prom_bcepred": round(region_df["score_bcepred"].mean(), 4) if "score_bcepred" in region_df.columns else 0,
                    })
                in_epitope = False
                current_seq = []

    # Cerrar el último epítopo si termina al final de la secuencia
    if in_epitope and len(current_seq) >= min_length:
        end = start + len(current_seq) - 1
        region_df = df[(df["position"] >= start) & (df["position"] <= end)]
        epitopes.append({
            "epitope_id": len(epitopes) + 1,
            "inicio": start,
            "fin": end,
            "longitud": len(current_seq),
            "secuencia": "".join(current_seq),
            "prom_abcpred": round(region_df["score_abcpred"].mean(), 4) if "score_abcpred" in region_df.columns else 0,
            "prom_bepipred": round(region_df["score_bepipred"].mean(), 4) if "score_bepipred" in region_df.columns else 0,
            "prom_iedb": round(region_df["score_iedb"].mean(), 4) if "score_iedb" in region_df.columns else 0,
            "prom_bcepred": round(region_df["score_bcepred"].mean(), 4) if "score_bcepred" in region_df.columns else 0,
        })

    return pd.DataFrame(epitopes) if epitopes else pd.DataFrame()
