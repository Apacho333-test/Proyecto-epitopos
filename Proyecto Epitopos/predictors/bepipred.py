"""
Predicción de epítopos usando BepiPred-3.0 vía API web del servidor de DTU.

URL: https://services.healthtech.dtu.dk/services/BepiPred-3.0/
Método: POST a la API REST del servidor DTU.

Este módulo NO requiere el paquete local bp3.
Envía la secuencia al servidor BepiPred-3.0 de DTU y parsea la respuesta.

Si el servidor no está disponible o falla, retorna None graciosamente.
"""

import io
import time
import requests
import pandas as pd
from typing import Optional

# URL de la API REST de BepiPred-3.0 (DTU Health Tech)
BEPIPRED3_API = "https://services.healthtech.dtu.dk/cgi-bin/webface2.fcgi"
BEPIPRED3_SUBMIT = "https://services.healthtech.dtu.dk/services/BepiPred-3.0/"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Referer": "https://services.healthtech.dtu.dk/services/BepiPred-3.0/",
}


def run_bepipred(sequence: str, timeout: int = 90) -> Optional[pd.DataFrame]:
    """
    Ejecuta BepiPred-3.0 vía API web del servidor DTU.

    Parámetros
    ----------
    sequence : str
        Secuencia de aminoácidos limpia (20 aa estándar).
    timeout : int
        Segundos máximos de espera total.

    Retorna
    -------
    pd.DataFrame con columnas:
        - position (int): 1-indexed
        - residue (str): aminoácido
        - score_bepipred (float): score normalizado [0, 1]
        - label_bepipred (str): 'Epítopo' o 'No-epítopo'

    Retorna None si el servidor no está disponible.
    """
    # Intento 1: API REST directa de BepiPred-3.0
    result = _try_bepipred3_rest(sequence, timeout)
    if result is not None:
        return result

    # Intento 2: API IEDB con BepiPred-2.0 (fallback confiable)
    result = _try_iedb_bepipred2(sequence, timeout)
    if result is not None:
        return result

    return None


def _try_bepipred3_rest(sequence: str, timeout: int) -> Optional[pd.DataFrame]:
    """
    Intenta consumir la API REST de BepiPred-3.0 en el servidor de DTU.
    Usa el endpoint de submisión con polling del jobid.
    """
    try:
        session = requests.Session()
        session.headers.update(HEADERS)

        # Datos del formulario de submisión (Campos actualizados según DOM de DTU)
        fasta_input = f">query\n{sequence}\n"
        payload = {
            "configfile": "/var/www/services/services/BepiPred-3.0/webface.cf",
            "fasta": fasta_input,
            "thr_epi": "0.1512",   # Umbral equivalente a FPR 0.1
            "top_epi": "0.5",      # Nivel de confianza moderada (estándar)
            "roll_mean": "no",    # Sin suavizado por defecto
            "uploadfile": "",     # Campo de archivo vacío
        }

        # Enviar secuencia
        resp = session.post(
            BEPIPRED3_API,
            data=payload,
            timeout=30,
            verify=False,
        )

        if resp.status_code != 200:
            return None

        # Extraer jobid de la respuesta
        jobid = None
        for line in resp.text.split("\n"):
            if "jobid" in line.lower() or "job_id" in line.lower():
                parts = line.split("=")
                if len(parts) >= 2:
                    jobid = parts[-1].strip().strip("'\"&; ")
                    break

        if not jobid:
            # Intentar extraer del URL de redirección
            if "jobid=" in resp.url:
                jobid = resp.url.split("jobid=")[-1].split("&")[0]
            elif "jobid=" in resp.text:
                jobid = resp.text.split("jobid=")[-1].split("&")[0].split("'")[0].strip()

        if not jobid:
            return None

        # Polling hasta que el job termine
        result_url = f"https://services.healthtech.dtu.dk/cgi-bin/webface2.fcgi?jobid={jobid}&wait=20"
        deadline = time.time() + timeout

        while time.time() < deadline:
            time.sleep(5)
            r = session.get(result_url, timeout=20, verify=False)
            if r.status_code != 200:
                continue

            # Cuando el resultado está listo, el texto contiene datos CSV o TSV
            if "Position" in r.text and "Score" in r.text and "Residue" in r.text:
                return _parse_bepipred3_output(r.text)

            # Si aún está procesando, continuar polling
            if "queued" in r.text.lower() or "running" in r.text.lower():
                continue

        return None

    except Exception:
        return None


def _try_iedb_bepipred2(sequence: str, timeout: int) -> Optional[pd.DataFrame]:
    """
    Fallback: usa BepiPred-2.0 de la API IEDB como sustituto de BepiPred-3.0.
    Los scores son similares y se renombran al esquema de bepipred para
    que el consenso pueda usarlos.
    """
    try:
        payload = {
            "sequence_text": sequence,
            "method": "Bepipred-2.0",
            "window_size": 10,
        }
        resp = requests.post(
            "https://tools-api.iedb.org/tools_api/bcell/",
            data=payload,
            timeout=timeout,
            verify=False,
        )
        if resp.status_code != 200:
            return None

        text = resp.text
        df = pd.read_csv(io.StringIO(text), sep="\t", comment="#")
        df.columns = [c.strip().lower() for c in df.columns]

        col_map = {}
        for col in df.columns:
            if "pos" in col:
                col_map[col] = "position"
            elif col in ("residue", "aa", "amino_acid", "amino acid"):
                col_map[col] = "residue"
            elif col == "score":
                col_map[col] = "raw_score"

        df = df.rename(columns=col_map)

        if "raw_score" not in df.columns or "position" not in df.columns:
            return None

        df["raw_score"] = pd.to_numeric(df["raw_score"], errors="coerce")
        df = df.dropna(subset=["raw_score"])

        # Convertir 0-indexed a 1-indexed
        if df["position"].min() == 0:
            df["position"] = df["position"] + 1

        # Normalizar min-max
        mn, mx = df["raw_score"].min(), df["raw_score"].max()
        if mx - mn > 0:
            df["score_bepipred"] = (df["raw_score"] - mn) / (mx - mn)
        else:
            df["score_bepipred"] = 0.5

        df["label_bepipred"] = df["score_bepipred"].apply(
            lambda x: "Epítopo" if x >= 0.5 else "No-epítopo"
        )

        if "residue" not in df.columns:
            df["residue"] = "?"

        df["position"] = df["position"].astype(int)

        return df[["position", "residue", "score_bepipred", "label_bepipred"]].reset_index(drop=True)

    except Exception:
        return None


def _parse_bepipred3_output(text: str) -> Optional[pd.DataFrame]:
    """
    Parsea la salida TSV/CSV de BepiPred-3.0.
    El formato esperado es:
        Position  Residue  Score  Label
    """
    try:
        # Intentar detectar si es TSV o CSV
        sep = "\t" if "\t" in text[:200] else ","
        df = pd.read_csv(io.StringIO(text), sep=sep, comment="#")
        df.columns = [c.strip().lower() for c in df.columns]

        col_map = {}
        for col in df.columns:
            if "pos" in col:
                col_map[col] = "position"
            elif col in ("residue", "aa", "amino_acid", "amino acid"):
                col_map[col] = "residue"
            elif col in ("score", "prediction", "probability", "epitope_score", "bp3_score"):
                col_map[col] = "raw_score"
            elif col in ("label", "epitope", "class", "prediction_label"):
                col_map[col] = "label_raw"

        df = df.rename(columns=col_map)

        if "position" not in df.columns:
            df["position"] = range(1, len(df) + 1)

        if "raw_score" not in df.columns:
            num_cols = df.select_dtypes(include="number").columns.tolist()
            if "position" in num_cols:
                num_cols.remove("position")
            if num_cols:
                df = df.rename(columns={num_cols[0]: "raw_score"})
            else:
                return None

        df["raw_score"] = pd.to_numeric(df["raw_score"], errors="coerce").fillna(0.0)

        # Convertir 0-indexed a 1-indexed si es necesario
        if df["position"].min() == 0:
            df["position"] = df["position"] + 1

        # Normalizar a [0, 1]
        mn, mx = df["raw_score"].min(), df["raw_score"].max()
        if mx - mn > 0:
            df["score_bepipred"] = (df["raw_score"] - mn) / (mx - mn)
        else:
            df["score_bepipred"] = 0.5

        # Etiquetas
        if "label_raw" in df.columns:
            df["label_bepipred"] = df["label_raw"].apply(
                lambda x: "Epítopo" if str(x).strip().lower() in ("e", "epitope", "1", "true", "epítopo") else "No-epítopo"
            )
        else:
            df["label_bepipred"] = df["score_bepipred"].apply(
                lambda x: "Epítopo" if x >= 0.5 else "No-epítopo"
            )

        if "residue" not in df.columns:
            df["residue"] = "?"

        df["position"] = df["position"].astype(int)

        return df[["position", "residue", "score_bepipred", "label_bepipred"]].reset_index(drop=True)

    except Exception:
        return None
