"""
Construcción del DataFrame Maestro y alineamiento de todos los predictores.

Replica la lógica de la hoja de cálculo EPITOPES.xlsx:
  1. Crea una fila por posición (1 a N) con el aminoácido correspondiente.
  2. Expande ABCpred: asigna el score del péptido a cada residuo del rango.
  3. Fusiona (merge) BCEpred, IEDB y BepiPred por posición.
  4. Rellena NaN con 0.0 para posiciones sin cobertura.
"""

import pandas as pd
import numpy as np
from typing import Optional


def build_master_df(sequence: str) -> pd.DataFrame:
    """
    Construye el DataFrame Maestro con una fila por residuo.

    Columnas iniciales:
        - position (int): 1-indexed, de 1 a len(sequence)
        - residue (str): aminoácido en esa posición
    """
    return pd.DataFrame({
        "position": range(1, len(sequence) + 1),
        "residue": list(sequence),
    })


def expand_abcpred(
    master_df: pd.DataFrame,
    abcpred_df: Optional[pd.DataFrame],
) -> pd.DataFrame:
    """
    Expande los scores de ABCpred (ventanas) a nivel de residuo individual.

    ABCpred entrega péptidos con (start_position, end_position, score_abcpred).
    Esta función asigna el score de cada péptido a TODOS los residuos dentro
    de [start_position, end_position], tomando el máximo si hay superposición.

    Parámetros
    ----------
    master_df : pd.DataFrame
        DataFrame Maestro (ya construido con build_master_df).
    abcpred_df : pd.DataFrame o None
        Resultado de run_abcpred(). Si es None, agrega columna con 0.0.

    Retorna
    -------
    pd.DataFrame
        master_df con columna 'score_abcpred' añadida.
    """
    df = master_df.copy()
    df["score_abcpred"] = 0.0

    if abcpred_df is None or abcpred_df.empty:
        return df

    for _, peptide in abcpred_df.iterrows():
        start = int(peptide["start_position"])
        end = int(peptide["end_position"])
        score = float(peptide["score_abcpred"])

        mask = (df["position"] >= start) & (df["position"] <= end)
        df.loc[mask, "score_abcpred"] = df.loc[mask, "score_abcpred"].clip(lower=score)

    # Normalizar score_abcpred al rango [0, 1]
    s = df["score_abcpred"]
    if s.max() > s.min():
        df["score_abcpred"] = (s - s.min()) / (s.max() - s.min())

    return df


def merge_all_predictors(
    master_df: pd.DataFrame,
    bepipred_df: Optional[pd.DataFrame],
    iedb_df: Optional[pd.DataFrame],
    bcepred_df: Optional[pd.DataFrame],
) -> pd.DataFrame:
    """
    Fusiona (merge left) los resultados de todos los predictores al DataFrame Maestro.

    La llave de unión es 'position' (número de residuo, 1-indexed).
    Todas las columnas de score de predictores ausentes se rellenan con 0.0.

    Retorna
    -------
    pd.DataFrame
        DataFrame completo con columnas paralelas de todos los predictores:
        position | residue | score_abcpred | score_bepipred |
        score_iedb | score_bcepred
    """
    df = master_df.copy()

    # Merge BepiPred
    if bepipred_df is not None and not bepipred_df.empty:
        bp_cols = ["position", "score_bepipred"]
        if "label_bepipred" in bepipred_df.columns:
            bp_cols.append("label_bepipred")
        df = df.merge(bepipred_df[bp_cols], on="position", how="left")
    else:
        df["score_bepipred"] = 0.0
        df["label_bepipred"] = "N/A"

    # Merge IEDB
    if iedb_df is not None and not iedb_df.empty:
        df = df.merge(
            iedb_df[["position", "score_iedb"]],
            on="position",
            how="left",
        )
    else:
        df["score_iedb"] = 0.0

    # Merge BCEpred
    if bcepred_df is not None and not bcepred_df.empty:
        df = df.merge(
            bcepred_df[["position", "score_bcepred"]],
            on="position",
            how="left",
        )
    else:
        df["score_bcepred"] = 0.0

    # Rellenar NaN en columnas de score con 0.0
    score_cols = ["score_abcpred", "score_bepipred", "score_iedb", "score_bcepred"]
    for col in score_cols:
        if col in df.columns:
            df[col] = df[col].fillna(0.0)

    return df.reset_index(drop=True)
