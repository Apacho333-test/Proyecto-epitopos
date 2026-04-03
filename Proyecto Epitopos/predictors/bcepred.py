"""
Web scraping de BCEpred para obtener scores por aminoácido.

URL: https://webs.iiitd.edu.in/cgibin/bcepred/bcepred.pl
Método: POST → tabla de texto con score por residuo.

BCEpred predice basándose en propiedades fisicoquímicas:
  - Hydrophilicity, Flexibility, Accessibility, Turns, Exposed surface,
    Polarity, Antigenic propensity

La tabla de respuesta tiene una fila por aminoácido con su score.
"""

import re
import time
import requests
import pandas as pd
from bs4 import BeautifulSoup
from typing import Optional


BCEPRED_URL = "https://webs.iiitd.edu.in/cgibin/bcepred/bcepred.pl"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Referer": "https://webs.iiitd.edu.in/raghava/bcepred/",
}

# Propiedades disponibles en BCEpred
BCEPRED_PROPERTIES = {
    "Todas (Combinado)": "combined",
    "Hydrophilicity": "hydro",
    "Flexibility": "flexi",
    "Accessibility": "access",
    "Turns": "turns",
    "Exposed surface": "surface",
    "Polarity": "polar",
    "Antigenic propensity": "antipro",
}

# Todas las propiedades individuales (para modo combinado)
_ALL_PROPS = ["hydro", "flexi", "access", "turns", "surface", "polar", "antipro"]

# Umbrales predeterminados por propiedad
BCEPRED_THRESHOLDS = {
    "hydro": "2",
    "flexi": "1.9",
    "access": "2",
    "turns": "1.9",
    "surface": "2.4",
    "polar": "2.3",
    "antipro": "1.8",
    "combined": "2",
}


def run_bcepred(
    sequence: str,
    property_name: str = "Hydrophilicity",
    timeout: int = 90,
    retries: int = 3,
) -> Optional[pd.DataFrame]:
    """
    Envía secuencia a BCEpred y retorna tabla de scores por residuo.

    Parámetros
    ----------
    sequence : str
        Secuencia de aminoácidos limpia.
    property_name : str
        Nombre de la propiedad fisicoquímica (ver BCEPRED_PROPERTIES).
    timeout : int
        Segundos máximos de espera.
    retries : int
        Reintentos ante fallo de red.

    Retorna
    -------
    pd.DataFrame con columnas:
        - position (int): 1-indexed
        - residue (str): aminoácido
        - score_bcepred (float): score normalizado [0, 1]
        - raw_score_bcepred (float): score original
    """
    prop_id = BCEPRED_PROPERTIES.get(property_name, "hydro")

    # En modo combinado se envían todas las propiedades
    if prop_id == "combined":
        props_to_send = _ALL_PROPS
    else:
        props_to_send = [prop_id]

    # BCEpred usa múltiples valores con el mismo nombre de campo
    data = [
        ("SEQ", sequence),
        ("Threshold", "2"),    # Hydrophilicity
        ("Threshold", "1.9"),  # Flexibility
        ("Threshold", "2"),    # Accessibility
        ("Threshold", "1.9"),  # Turns
        ("Threshold", "2.4"),  # Exposed Surface
        ("Threshold", "2.3"),  # Polarity
        ("Threshold", "1.8"),  # Antigenic Propensity
        ("Threshold", "1.9"),  # Combined
    ]
    for p in props_to_send:
        data.append(("propno", p))

    session = requests.Session()
    session.headers.update(HEADERS)

    for attempt in range(retries):
        try:
            response = session.post(
                BCEPRED_URL,
                data=data,
                timeout=timeout,
                verify=False,
            )
            response.raise_for_status()

            df = _parse_bcepred_response(response.text)
            if df is not None and not df.empty:
                return df

            time.sleep(3)

        except requests.exceptions.Timeout:
            if attempt < retries - 1:
                time.sleep(5 * (attempt + 1))
            else:
                return None

        except requests.exceptions.RequestException:
            if attempt < retries - 1:
                time.sleep(5 * (attempt + 1))
            else:
                return None

        except Exception:
            if attempt < retries - 1:
                time.sleep(3)
            else:
                return None

    return None


def _parse_bcepred_response(html: str) -> Optional[pd.DataFrame]:
    """
    Parsea la respuesta de BCEpred.

    BCEpred devuelve texto dentro de <pre> o en líneas con formato:
        Posición  Residuo  Score1  Score2 ...  MIN  MAX  AVG

    Estrategia:
    1. Extraer la cabecera para identificar columnas MIN/MAX/AVG.
    2. Buscar líneas con patrón numérico (posición + residuo + scores).
    3. También busca tablas HTML si el formato es diferente.
    """
    # Palabras clave del servidor que NO son propiedades reales
    _SUMMARY_KEYWORDS = {"min", "max", "avg", "average", "combined"}

    html_text = html.replace("<br>", "\n").replace("<BR>", "\n")
    plain_text = BeautifulSoup(html_text, "html.parser").get_text()
    lines = plain_text.split("\n")

    # Buscar la línea de cabecera (contiene "Position"/"Residue" o nombres de propiedades)
    header_cols = []
    _HEADER_ANCHORS = {"position", "residue", "hydro", "flexi", "access",
                       "turns", "surface", "polar", "antipro"}
    for line in lines:
        tokens = re.split(r"\s+", line.strip().lower())
        if any(t in _HEADER_ANCHORS for t in tokens) and len(tokens) >= 3:
            header_cols = [t.lower() for t in re.split(r"\s+", line.strip())]
            break

    # Determinar índices de columnas que SÍ son propiedades (excluir resumen)
    # header_cols[0] = Position, header_cols[1] = Residue, header_cols[2:] = scores + resumen
    if header_cols:
        valid_score_indices = [
            i - 2                           # relativo a la parte de scores
            for i, h in enumerate(header_cols)
            if i >= 2 and h not in _SUMMARY_KEYWORDS
        ]
    else:
        valid_score_indices = None          # se determina heurísticamente en _build_bcepred_df

    # Estrategia 1: líneas de texto con formato numérico
    all_results = []
    for line in lines:
        clean_line = line.strip()
        # Regex flexible: (\d+) captura posición, \s* permite 0 o más espacios, ([A-Z]) captura el residuo
        match = re.match(r"^(\d+)\s*([A-Z])\s+(.+)$", clean_line)
        if match:
            pos = match.group(1)
            res = match.group(2)
            rest = match.group(3).strip()
            # Unir posición y residuo con el resto de scores
            parts = [pos, res] + re.split(r"\s+", rest)
            all_results.append(parts)

    if all_results:
        return _build_bcepred_df(all_results, valid_score_indices)

    # Estrategia 2: tablas HTML
    soup = BeautifulSoup(html, "lxml")
    for table in soup.find_all("table"):
        # Intentar extraer cabecera desde <th> o primera fila
        th_row = table.find("tr")
        if th_row and not header_cols:
            ths = [td.get_text(strip=True).lower() for td in th_row.find_all(["th", "td"])]
            if any(t in _HEADER_ANCHORS for t in ths):
                valid_score_indices = [
                    i - 2
                    for i, h in enumerate(ths)
                    if i >= 2 and h not in _SUMMARY_KEYWORDS
                ]

        rows = []
        for tr in table.find_all("tr")[1:]:
            cells = [td.get_text(strip=True) for td in tr.find_all("td")]
            if cells and re.match(r"^\d+$", cells[0]):
                rows.append(cells)
        if rows:
            return _build_bcepred_df(rows, valid_score_indices)

    return None


def _build_bcepred_df(rows: list, valid_score_indices=None) -> Optional[pd.DataFrame]:
    """
    Construye el DataFrame normalizado de BCEpred.

    - valid_score_indices: lista de índices (relativos a las columnas de score,
      es decir, col_real = idx + 2) que corresponden a propiedades reales,
      excluyendo columnas de resumen del servidor (MIN, MAX, AVG).
    - Si es None, se aplica un heurístico: excluir las últimas 3 si hay > 3 scores.
    - El raw_score_bcepred se calcula como el PROMEDIO de esas columnas.
    """
    _PROP_NAMES = ["hydro", "flexi", "access", "turns", "surface", "polar", "antipro"]

    try:
        if not rows:
            return None

        n_cols = len(rows[0])
        n_score_cols = n_cols - 2       # columnas totales sin Posición y Residuo
        if n_score_cols < 1:
            return None

        # Heurístico si no tenemos cabecera: las últimas 3 cols son MIN/MAX/AVG
        if valid_score_indices is None:
            if n_score_cols > 3:
                valid_score_indices = list(range(n_score_cols - 3))
            else:
                valid_score_indices = list(range(n_score_cols))

        # Filtrar índices que quepan dentro de la fila
        valid_score_indices = [i for i in valid_score_indices if i < n_score_cols]

        if not valid_score_indices:
            # Último recurso: usar solo la primera columna de score
            valid_score_indices = [0]

        df = pd.DataFrame()
        df["position"] = pd.to_numeric([r[0] for r in rows], errors="coerce")
        df["residue"]  = [str(r[1]).upper().strip() if len(r) > 1 else "?" for r in rows]

        # Extraer y nombrar solo las columnas de propiedades reales
        score_col_names = []
        for seq_i, raw_i in enumerate(valid_score_indices):
            col_idx  = raw_i + 2
            prop_name = _PROP_NAMES[raw_i] if raw_i < len(_PROP_NAMES) else f"prop_{raw_i}"
            col_key  = f"_score_{prop_name}"
            df[col_key] = pd.to_numeric(
                [r[col_idx] if len(r) > col_idx else None for r in rows],
                errors="coerce",
            )
            score_col_names.append(col_key)

        df = df.dropna(subset=score_col_names, how="all")
        if df.empty:
            return None

        # ── PROMEDIO de las propiedades reales (excluyendo MIN/MAX/AVG) ──────
        df["raw_score_bcepred"] = df[score_col_names].mean(axis=1)

        # Asegurar posición 1-indexed
        if df["position"].min() == 0:
            df["position"] = df["position"] + 1
        df["position"] = df["position"].astype(int)

        # Normalización min-max [0, 1]
        raw = df["raw_score_bcepred"]
        if raw.max() - raw.min() > 0:
            df["score_bcepred"] = (raw - raw.min()) / (raw.max() - raw.min())
        else:
            df["score_bcepred"] = 0.5

        return df[["position", "residue", "score_bcepred", "raw_score_bcepred"]].reset_index(drop=True)

    except Exception:
        return None
