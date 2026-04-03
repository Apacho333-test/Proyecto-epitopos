"""
Integración con la API REST del IEDB para predicción de epítopos de células B.

Endpoint: https://tools-api.iedb.org/tools_api/bcell/
Método: POST, retorna tabla TSV de scores por residuo.

Documentación oficial:
https://help.iedb.org/hc/en-us/articles/114094151851
"""

import io
import time
import requests
import pandas as pd
from typing import Optional


IEDB_URL = "https://tools-api.iedb.org/tools_api/bcell/"

# Métodos disponibles en IEDB para células B lineales
IEDB_METHODS = {
    "BepiPred-1.0": "Bepipred",
    "Bepipred-2.0": "Bepipred-2.0",
    "Chou & Fasman": "Chou-Fasman",
    "Emini": "Emini",
    "Karplus & Schulz": "Karplus-Schulz",
    "Kolaskar & Tongaonkar": "Kolaskar-Tongaonkar",
    "Parker": "Parker",
}


def run_iedb(
    sequence: str,
    method: str = "Bepipred-2.0",
    timeout: int = 60,
    retries: int = 3,
) -> Optional[pd.DataFrame]:
    """
    Ejecuta una predicción en IEDB y retorna DataFrame con scores por residuo.

    Parámetros
    ----------
    sequence : str
        Secuencia de aminoácidos limpia.
    method : str
        Nombre de display del método (clave de IEDB_METHODS) o código directo.
        Ejemplos: "BepiPred-1.0", "Bepipred-2.0", "Emini", etc.
    timeout : int
        Segundos máximos de espera por solicitud.
    retries : int
        Número de reintentos ante fallo de red.

    Retorna
    -------
    pd.DataFrame con columnas:
        - position (int): 1-indexed
        - residue (str): aminoácido
        - score_iedb (float): score normalizado [0, 1]
        - raw_score (float): score original del método

    Retorna None si todos los reintentos fallan.
    """
    # Traducir el nombre de pantalla al código que acepta la API de IEDB
    method_code = IEDB_METHODS.get(method, method)

    payload = {
        "sequence_text": sequence,
        "method": method_code,
        "window_size": 10,
    }

    for attempt in range(retries):
        try:
            response = requests.post(
                IEDB_URL,
                data=payload,
                timeout=timeout,
                verify=False,
            )
            response.raise_for_status()
            df = _parse_iedb_response(response.text)
            if df is not None and not df.empty:
                return df

        except requests.exceptions.Timeout:
            if attempt < retries - 1:
                time.sleep(2 ** attempt)
            else:
                return None

        except requests.exceptions.RequestException:
            if attempt < retries - 1:
                time.sleep(2 ** attempt)
            else:
                return None

        except Exception:
            if attempt < retries - 1:
                time.sleep(2 ** attempt)
            else:
                return None

    return None


def _parse_iedb_response(text: str) -> Optional[pd.DataFrame]:
    """
    Parsea la respuesta TSV de IEDB.

    Columnas esperadas en la respuesta TSV:
      Position | Residue | Score (método-dependiente)

    La función normaliza el score al rango [0, 1] con min-max.
    """
    try:
        df = pd.read_csv(io.StringIO(text), sep="\t", comment="#")
        df.columns = [c.strip().lower() for c in df.columns]

        # Mapear nombres de columnas al esquema interno
        col_map = {}
        for col in df.columns:
            if "pos" in col:
                col_map[col] = "position"
            elif col in ("residue", "aa", "amino_acid", "amino acid"):
                col_map[col] = "residue"
            elif col in ("score", "value", "prediction", "start", "end"):
                if col not in ("start", "end"):
                    col_map[col] = "raw_score"

        # Si hay una columna "score" exacta, priorizarla
        for col in df.columns:
            if col == "score":
                col_map[col] = "raw_score"
                break

        df = df.rename(columns=col_map)

        # Buscar columna de score si no se encontró
        if "raw_score" not in df.columns:
            numeric_cols = df.select_dtypes(include="number").columns.tolist()
            if "position" in numeric_cols:
                numeric_cols.remove("position")
            if numeric_cols:
                df = df.rename(columns={numeric_cols[0]: "raw_score"})

        if "raw_score" not in df.columns or "position" not in df.columns:
            return None

        df["raw_score"] = pd.to_numeric(df["raw_score"], errors="coerce")
        df = df.dropna(subset=["raw_score"])

        # Normalización min-max a [0, 1]
        min_s, max_s = df["raw_score"].min(), df["raw_score"].max()
        if max_s - min_s > 0:
            df["score_iedb"] = (df["raw_score"] - min_s) / (max_s - min_s)
        else:
            df["score_iedb"] = 0.5

        df["position"] = df["position"].astype(int)

        # IEDB retorna posiciones 0-indexed — convertir a 1-indexed
        if df["position"].min() == 0:
            df["position"] = df["position"] + 1

        # Asegurar columna residue
        if "residue" not in df.columns:
            df["residue"] = "?"

        return df[["position", "residue", "score_iedb", "raw_score"]].reset_index(drop=True)

    except Exception:
        return None
