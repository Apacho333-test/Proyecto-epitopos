"""
Web scraping de ABCpred para obtener péptidos predichos con score.

URL: https://webs.iiitd.edu.in/cgibin/abcpred/test1_main.pl
Método: POST con BeautifulSoup/regex para parsear tabla HTML de resultados.

Columnas capturadas:
    - Rank
    - Sequence (péptido de ventana, ej. 16-mer)
    - Start Position
    - Score

CRÍTICO: ABCpred entrega ventanas de péptidos, NO scores por residuo.
La función `expand_abcpred` en harmonizer.py se encarga de la expansión
a nivel de residuo individual.
"""

import re
import time
import requests
import pandas as pd
from bs4 import BeautifulSoup
from typing import Optional


ABCPRED_URL = "https://webs.iiitd.edu.in/cgibin/abcpred/test1_main.pl"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "es-ES,es;q=0.8,en-US;q=0.5,en;q=0.3",
    "Referer": "https://webs.iiitd.edu.in/raghava/abcpred/",
}


def run_abcpred(
    sequence: str,
    window_size: int = 16,
    threshold: float = 0.10,
    timeout: int = 90,
    retries: int = 3,
) -> Optional[pd.DataFrame]:
    """
    Envía la secuencia a ABCpred por POST y retorna la tabla de péptidos.

    Parámetros
    ----------
    sequence : str
        Secuencia de aminoácidos limpia.
    window_size : int
        Tamaño de ventana de péptidos (ABCpred acepta 10, 12, 14, 16).
    threshold : float
        Umbral mínimo de score (0.10 por defecto para obtener todos los scores).
    timeout : int
        Segundos máximos de espera.
    retries : int
        Reintentos ante fallo de red.

    Retorna
    -------
    pd.DataFrame con columnas:
        - rank (int)
        - sequence (str): péptido de la ventana
        - start_position (int): 1-indexed
        - end_position (int): start + window_size - 1
        - score_abcpred (float)

    Retorna None si el scraping falla en todos los intentos.
    """
    if len(sequence) < window_size:
        return None

    payload = {
        "SEQ": sequence,
        "window": str(window_size),
        "Threshold": str(threshold),
        "filter": "off",
    }

    session = requests.Session()
    session.headers.update(HEADERS)

    for attempt in range(retries):
        try:
            response = session.post(
                ABCPRED_URL,
                data=payload,
                timeout=timeout,
                verify=False,
            )
            response.raise_for_status()

            df = _parse_abcpred_html(response.text, window_size)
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


def _parse_abcpred_html(html: str, window_size: int) -> Optional[pd.DataFrame]:
    """
    Parsea el HTML de respuesta de ABCpred y extrae la tabla de epítopos.

    Estrategia dual:
    1. Regex sobre bloques <TR> (ABCpred tiene HTML malformado).
    2. BeautifulSoup como fallback.
    """
    rows = _parse_via_regex(html)
    if not rows:
        rows = _parse_via_bs4(html)

    if not rows:
        return None

    headers = ["rank", "sequence", "start_position", "score_abcpred"]
    try:
        df = pd.DataFrame(rows, columns=headers)
        df["rank"] = pd.to_numeric(df["rank"], errors="coerce").fillna(0).astype(int)
        df["start_position"] = pd.to_numeric(df["start_position"], errors="coerce").fillna(1).astype(int)
        df["score_abcpred"] = pd.to_numeric(df["score_abcpred"], errors="coerce").fillna(0.0)
        df["end_position"] = df.apply(
            lambda row: row["start_position"] + len(str(row["sequence"])) - 1,
            axis=1,
        )
        return df[["rank", "sequence", "start_position", "end_position", "score_abcpred"]].reset_index(drop=True)
    except Exception:
        return None


def _parse_via_regex(html: str) -> list:
    """Extrae filas usando regex (más robusto con HTML malformado de ABCpred)."""
    tr_blocks = re.findall(r"<TR>(.*?)(?=<TR>|</table>)", html, re.IGNORECASE | re.DOTALL)
    rows = []
    for block in tr_blocks:
        # Extraer contenido de celdas TD
        cells = re.findall(r"<TD[^>]*>(.*?)</TD", block, re.IGNORECASE | re.DOTALL)
        if not cells:
            cells_raw = re.split(r"<TD[^>]*>", block, flags=re.IGNORECASE)
            cells = [re.sub(r"<[^>]+>", "", c).strip() for c in cells_raw[1:]]
        else:
            cells = [re.sub(r"<[^>]+>", "", c).strip() for c in cells]

        cells = [c for c in cells if c]
        if len(cells) >= 4 and cells[0].isdigit():
            rows.append(cells[:4])
    return rows


def _parse_via_bs4(html: str) -> list:
    """Fallback: parsear con BeautifulSoup."""
    soup = BeautifulSoup(html, "lxml")
    rows = []
    for table in soup.find_all("table"):
        for tr in table.find_all("tr")[1:]:
            cells = [td.get_text(strip=True) for td in tr.find_all("td")]
            if len(cells) >= 4 and cells[0].isdigit():
                rows.append(cells[:4])
        if rows:
            break
    return rows
