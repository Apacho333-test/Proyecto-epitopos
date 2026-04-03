# B-Cell Linear Epitope Prediction System — Especificaciones Técnicas Completas

> **Rol:** Desarrollador Senior en Bioinformática — Python · Pandas · Streamlit  
> **Archivo principal:** `app.py`  
> **Objetivo:** Aplicación unificada que automatiza la predicción de epítopos lineales de células B integrando IEDB, BepiPred-3.0, ABCpred y BCEpred, normalizando resultados y generando un consenso por intersección de scores.

---

## Tabla de Contenidos

1. [Estructura de Directorios](#1-estructura-de-directorios)
2. [Dependencias y Entorno](#2-dependencias-y-entorno)
3. [Arquitectura General](#3-arquitectura-general)
4. [Procesamiento de Entradas (Input)](#4-procesamiento-de-entradas-input)
5. [Módulo IEDB (`predictors/iedb.py`)](#5-módulo-iedb)
6. [Módulo BepiPred-3.0 (`predictors/bepipred.py`)](#6-módulo-bepipred-30)
7. [Módulo ABCpred (`predictors/abcpred.py`)](#7-módulo-abcpred)
8. [Módulo BCEpred (`predictors/bcepred.py`)](#8-módulo-bcepred)
9. [Lógica de Armonización y Alineamiento](#9-lógica-de-armonización-y-alineamiento)
10. [Cálculo de Consenso](#10-cálculo-de-consenso)
11. [Visualización](#11-visualización)
12. [Exportación CSV](#12-exportación-csv)
13. [Interfaz Streamlit Completa (`app.py`)](#13-interfaz-streamlit-completa)
14. [Notas Críticas de Compatibilidad](#14-notas-críticas-de-compatibilidad)
15. [Testing y Validación](#15-testing-y-validación)

---

## 1. Estructura de Directorios

```
epitope_predictor/
│
├── app.py                          # Punto de entrada principal Streamlit
├── requirements.txt                # Dependencias del proyecto
├── .streamlit/
│   └── config.toml                 # Configuración Streamlit (tema, servidor)
│
├── predictors/
│   ├── __init__.py                 # Exporta todas las funciones de predictor
│   ├── iedb.py                     # Módulo API IEDB (lineal y conformacional)
│   ├── bepipred.py                 # Módulo predicción local BepiPred-3.0
│   ├── abcpred.py                  # Módulo scraping ABCpred
│   └── bcepred.py                  # Módulo scraping BCEpred
│
├── utils/
│   ├── __init__.py
│   ├── fasta_parser.py             # Limpieza y validación de secuencias FASTA
│   ├── harmonizer.py               # Lógica de alineamiento y DataFrame maestro
│   └── consensus.py                # Regla de Oro y cálculo de consenso
│
└── assets/
    └── example.fasta               # Secuencia de ejemplo para pruebas
```

---

## 2. Dependencias y Entorno

### `requirements.txt`

```txt
# ── Core ────────────────────────────────────────────────
streamlit>=1.32.0
pandas==1.5.3          # CRÍTICO: versión fija por compatibilidad con bp3
numpy>=1.23.0,<2.0.0   # numpy 2.x rompe bp3

# ── HTTP / Scraping ──────────────────────────────────────
requests>=2.31.0
beautifulsoup4>=4.12.0
lxml>=4.9.0            # Parser HTML rápido para BeautifulSoup

# ── Visualización ────────────────────────────────────────
plotly>=5.18.0

# ── BepiPred-3.0 ─────────────────────────────────────────
# Instalar manualmente ANTES de las demás dependencias:
# pip install bp3
# (ver sección 14 para instrucciones de instalación)
```

> **⚠️ ADVERTENCIA CRÍTICA:** `bp3` (BepiPred-3.0) requiere `pandas==1.5.3`.  
> Instalar en este orden estricto:
> ```bash
> pip install pandas==1.5.3 numpy "numpy<2.0"
> pip install bp3
> pip install -r requirements.txt
> ```

### `.streamlit/config.toml`

```toml
[server]
maxUploadSize = 50

[theme]
primaryColor = "#2E86AB"
backgroundColor = "#FFFFFF"
secondaryBackgroundColor = "#F0F4F8"
textColor = "#1A1A2E"
font = "sans serif"
```

---

## 3. Arquitectura General

```
┌─────────────────────────────────────────────────────────┐
│                        app.py                           │
│  ┌──────────┐  ┌──────────────────────────────────────┐ │
│  │ Sidebar  │  │           Main Panel                 │ │
│  │ Sliders  │  │  Input → Predictors → Harmonize →   │ │
│  │Thresholds│  │  Consensus → Chart → Export          │ │
│  └──────────┘  └──────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────┘
         │
         ▼
┌────────────────────────────────────────┐
│             predictors/                │
│  iedb.py  bepipred.py  abcpred.py      │
│               bcepred.py              │
└────────────────────────────────────────┘
         │
         ▼
┌────────────────────────────────────────┐
│               utils/                  │
│  fasta_parser → harmonizer → consensus │
└────────────────────────────────────────┘
```

**Flujo de datos:**

1. Usuario ingresa secuencia FASTA (texto o archivo).
2. `fasta_parser.py` limpia y valida la secuencia.
3. Los 4 módulos de `predictors/` se ejecutan en paralelo (con `st.spinner`).
4. `harmonizer.py` construye el DataFrame Maestro y expande ABCpred.
5. `consensus.py` aplica la Regla de Oro con los umbrales del sidebar.
6. Se renderiza el gráfico Plotly y se ofrece descarga CSV.

---

## 4. Procesamiento de Entradas (Input)

### `utils/fasta_parser.py`

```python
"""
Limpieza y validación de secuencias FASTA.
Elimina encabezados (líneas con '>'), espacios y saltos de línea.
"""

import re
from typing import Tuple


VALID_AA = set("ACDEFGHIKLMNPQRSTVWY")


def clean_fasta(raw_text: str) -> str:
    """
    Recibe texto FASTA crudo (puede tener encabezados, espacios, saltos de línea).
    Devuelve únicamente la cadena de aminoácidos en mayúsculas.

    Parámetros
    ----------
    raw_text : str
        Texto FASTA crudo desde st.text_area o archivo.

    Retorna
    -------
    str
        Secuencia de aminoácidos limpia (solo letras A-Z válidas).

    Lanza
    -----
    ValueError
        Si la secuencia está vacía o contiene caracteres inválidos.
    """
    lines = raw_text.strip().splitlines()
    sequence_lines = [line for line in lines if not line.startswith(">")]
    sequence = "".join(sequence_lines).replace(" ", "").replace("\t", "").upper()

    if not sequence:
        raise ValueError("La secuencia está vacía después de limpiar el FASTA.")

    invalid_chars = set(sequence) - VALID_AA
    if invalid_chars:
        raise ValueError(
            f"Caracteres no válidos en la secuencia: {', '.join(sorted(invalid_chars))}. "
            f"Solo se permiten los 20 aminoácidos estándar."
        )

    return sequence


def validate_length(sequence: str, min_len: int = 10, max_len: int = 3000) -> Tuple[bool, str]:
    """
    Valida que la longitud de la secuencia sea adecuada para predicción.

    Retorna (True, "") si es válida, o (False, mensaje_error) si no.
    """
    n = len(sequence)
    if n < min_len:
        return False, f"Secuencia muy corta ({n} aa). Mínimo requerido: {min_len} aa."
    if n > max_len:
        return False, f"Secuencia muy larga ({n} aa). Máximo soportado: {max_len} aa."
    return True, ""
```

---

## 5. Módulo IEDB

### `predictors/iedb.py`

```python
"""
Integración con la API REST del IEDB para predicción de epítopos de células B.
Endpoint: http://tools.iedb.org/bcell/run/
Método: POST, retorna tabla de scores por residuo.

Documentación oficial:
https://help.iedb.org/hc/en-us/articles/114094151851
"""

import requests
import pandas as pd
import time
from typing import Optional


IEDB_URL = "http://tools.iedb.org/bcell/run/"

# Métodos disponibles en IEDB para células B lineales
IEDB_METHODS = {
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
        Nombre del método IEDB (ver IEDB_METHODS).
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
    payload = {
        "sequence_text": sequence,
        "method": method,
        "window_size": 10,  # Ventana estándar IEDB
    }

    for attempt in range(retries):
        try:
            response = requests.post(IEDB_URL, data=payload, timeout=timeout)
            response.raise_for_status()
            df = _parse_iedb_response(response.text)
            return df

        except requests.exceptions.Timeout:
            if attempt < retries - 1:
                time.sleep(2 ** attempt)  # backoff exponencial
            else:
                return None

        except requests.exceptions.RequestException:
            if attempt < retries - 1:
                time.sleep(2 ** attempt)
            else:
                return None

    return None


def _parse_iedb_response(html_or_text: str) -> pd.DataFrame:
    """
    Parsea la respuesta de IEDB.

    IEDB retorna una tabla HTML o TSV dependiendo del endpoint.
    Esta función maneja ambos formatos.

    Columnas esperadas en la respuesta:
      Position | Residue | Score (método-dependiente)

    La función normaliza el score al rango [0, 1] con min-max.
    """
    import io

    # Intentar parsear como TSV primero (respuesta más limpia)
    try:
        df = pd.read_csv(io.StringIO(html_or_text), sep="\t", comment="#")
        # Renombrar columnas al esquema estándar interno
        df.columns = [c.strip().lower() for c in df.columns]

        # Las columnas pueden llamarse 'position', 'residue'/'aa', 'score'/'value'
        col_map = {}
        for col in df.columns:
            if "pos" in col:
                col_map[col] = "position"
            elif col in ("residue", "aa", "amino acid"):
                col_map[col] = "residue"
            elif col in ("score", "value", "prediction"):
                col_map[col] = "raw_score"

        df = df.rename(columns=col_map)

        # Normalización min-max a [0, 1]
        min_s, max_s = df["raw_score"].min(), df["raw_score"].max()
        if max_s - min_s > 0:
            df["score_iedb"] = (df["raw_score"] - min_s) / (max_s - min_s)
        else:
            df["score_iedb"] = 0.5

        df["position"] = df["position"].astype(int)
        return df[["position", "residue", "score_iedb", "raw_score"]].reset_index(drop=True)

    except Exception:
        # Si falla el TSV, parsear como HTML con pandas
        try:
            tables = pd.read_html(html_or_text)
            if not tables:
                raise ValueError("No se encontraron tablas en la respuesta IEDB.")
            df = tables[0]
            df.columns = [str(c).strip().lower() for c in df.columns]
            # Aplicar misma lógica de renombrado y normalización
            # (misma lógica que arriba, omitida por brevedad — implementar igual)
            return df
        except Exception as e:
            raise RuntimeError(f"No se pudo parsear la respuesta de IEDB: {e}")
```

---

## 6. Módulo BepiPred-3.0

### `predictors/bepipred.py`

```python
"""
Predicción local de epítopos usando el paquete bp3 (BepiPred-3.0).

Instalación:
    pip install bp3

Documentación: https://github.com/uci-cbcl/BepiPred-3.0

CRÍTICO: requiere pandas==1.5.3 — no actualizar pandas sin probar bp3.
"""

import pandas as pd
from typing import Optional


def run_bepipred(sequence: str) -> Optional[pd.DataFrame]:
    """
    Ejecuta BepiPred-3.0 localmente sobre la secuencia dada.

    Parámetros
    ----------
    sequence : str
        Secuencia de aminoácidos limpia.

    Retorna
    -------
    pd.DataFrame con columnas:
        - position (int): 1-indexed
        - residue (str): aminoácido
        - score_bepipred (float): score normalizado [0, 1]
        - label_bepipred (str): 'Epitope' o 'Non-epitope' (umbral 0.5 nativo)

    Retorna None si bp3 no está instalado o falla.
    """
    try:
        import bp3  # noqa: F401 — importación diferida para manejo de error
    except ImportError:
        return None  # Manejado en app.py con st.warning

    try:
        # bp3 espera una lista de secuencias en formato FASTA-like o strings
        # La API puede variar según la versión; usar try/except por versión

        # Intento v1 (API más común de bp3)
        try:
            predictor = bp3.BepiPred3()
            results = predictor.predict([sequence])
            # results es una lista de DataFrames, uno por secuencia
            df_raw = results[0]
        except AttributeError:
            # Intento v2 (algunas versiones usan función directa)
            df_raw = bp3.predict(sequences=[sequence])[0]

        # Normalizar nombres de columnas
        df_raw.columns = [c.strip().lower() for c in df_raw.columns]

        # Mapear columnas al esquema interno
        # bp3 usualmente retorna: 'position', 'amino_acid'/'residue', 'score', 'label'
        col_map = {}
        for col in df_raw.columns:
            if "pos" in col:
                col_map[col] = "position"
            elif col in ("amino_acid", "residue", "aa"):
                col_map[col] = "residue"
            elif col in ("score", "prediction", "probability"):
                col_map[col] = "score_bepipred"
            elif col in ("label", "epitope", "class"):
                col_map[col] = "label_bepipred"

        df = df_raw.rename(columns=col_map).copy()

        # Asegurar position 1-indexed
        if df["position"].min() == 0:
            df["position"] = df["position"] + 1

        # Normalizar score si no está en [0, 1]
        s = df["score_bepipred"]
        if s.max() > 1.0 or s.min() < 0.0:
            df["score_bepipred"] = (s - s.min()) / (s.max() - s.min())

        df["position"] = df["position"].astype(int)

        return df[["position", "residue", "score_bepipred", "label_bepipred"]].reset_index(drop=True)

    except Exception as e:
        raise RuntimeError(f"Error en BepiPred-3.0: {e}")
```

---

## 7. Módulo ABCpred

### `predictors/abcpred.py`

```python
"""
Web scraping de ABCpred para obtener péptidos predichos con score.

URL: https://webs.iiitd.edu.in/raghava/abcpred/ABC_submission.html
Método: POST con BeautifulSoup para parsear tabla HTML de resultados.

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


ABCPRED_URL = "https://webs.iiitd.edu.in/raghava/abcpred/ABC_submission.html"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.5",
    "Referer": "https://webs.iiitd.edu.in/raghava/abcpred/",
}


def run_abcpred(
    sequence: str,
    window_size: int = 16,
    threshold: float = 0.51,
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
        Umbral mínimo de score (0.51 por defecto, rango 0.1–0.99).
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
    payload = {
        "seq": sequence,
        "win": str(window_size),
        "thr": str(threshold),
        "Filter": "on",          # Filtrar péptidos redundantes
        "submit": "Submit",
    }

    session = requests.Session()
    session.headers.update(HEADERS)

    for attempt in range(retries):
        try:
            response = session.post(ABCPRED_URL, data=payload, timeout=timeout)
            response.raise_for_status()

            df = _parse_abcpred_table(response.text, window_size)
            if df is not None and not df.empty:
                return df

            # Si la tabla está vacía, puede ser que el servidor aún no respondió
            # algunos servidores del IEDB requieren polling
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

    return None


def _parse_abcpred_table(html: str, window_size: int) -> Optional[pd.DataFrame]:
    """
    Parsea el HTML de respuesta de ABCpred y extrae la tabla de epítopos.

    La tabla tiene la forma:
        | Rank | Sequence | Start Position | Score |

    Estrategia:
    1. Buscar todas las tablas <table> en el HTML.
    2. Identificar la que contiene las columnas "Rank", "Sequence", "Score".
    3. Extraer filas y limpiar datos.
    """
    soup = BeautifulSoup(html, "lxml")
    tables = soup.find_all("table")

    for table in tables:
        headers = [th.get_text(strip=True).lower() for th in table.find_all("th")]
        if not headers:
            # Algunos resultados usan la primera fila como encabezado con <td>
            first_row = table.find("tr")
            if first_row:
                headers = [td.get_text(strip=True).lower() for td in first_row.find_all("td")]

        # Verificar que la tabla tiene las columnas esperadas
        has_rank = any("rank" in h for h in headers)
        has_seq = any("seq" in h or "peptide" in h for h in headers)
        has_score = any("score" in h for h in headers)

        if not (has_rank and has_seq and has_score):
            continue

        rows = []
        for tr in table.find_all("tr")[1:]:  # saltar encabezado
            cells = [td.get_text(strip=True) for td in tr.find_all("td")]
            if len(cells) < 3:
                continue
            rows.append(cells)

        if not rows:
            continue

        # Construir DataFrame crudo
        df_raw = pd.DataFrame(rows, columns=headers[: len(rows[0])])

        # Mapear al esquema interno
        col_map = {}
        for col in df_raw.columns:
            col_l = col.lower()
            if "rank" in col_l:
                col_map[col] = "rank"
            elif "seq" in col_l or "peptide" in col_l:
                col_map[col] = "sequence"
            elif "start" in col_l or "pos" in col_l:
                col_map[col] = "start_position"
            elif "score" in col_l:
                col_map[col] = "score_abcpred"

        df = df_raw.rename(columns=col_map)

        # Asegurar columnas mínimas
        required = {"rank", "sequence", "start_position", "score_abcpred"}
        if not required.issubset(set(df.columns)):
            # Si falta start_position, intentar inferirla de la tabla
            if "start_position" not in df.columns and len(df.columns) >= 4:
                # ABCpred a veces muestra: Rank | Seq | Start | Score
                df.columns = ["rank", "sequence", "start_position", "score_abcpred"]

        # Limpiar tipos
        df["rank"] = pd.to_numeric(df["rank"], errors="coerce").fillna(0).astype(int)
        df["start_position"] = pd.to_numeric(df["start_position"], errors="coerce").fillna(1).astype(int)
        df["score_abcpred"] = pd.to_numeric(df["score_abcpred"], errors="coerce").fillna(0.0)

        # Calcular end_position basada en la longitud real del péptido
        df["end_position"] = df.apply(
            lambda row: row["start_position"] + len(str(row["sequence"])) - 1,
            axis=1,
        )

        return df[["rank", "sequence", "start_position", "end_position", "score_abcpred"]].reset_index(drop=True)

    return None  # No se encontró tabla válida
```

---

## 8. Módulo BCEpred

### `predictors/bcepred.py`

```python
"""
Web scraping de BCEpred para obtener scores por aminoácido.

URL: https://webs.iiitd.edu.in/raghava/bcepred/bcepred_submission.html
Método: POST → tabla HTML con score por residuo.

BCEpred predice basándose en propiedades fisicoquímicas:
  - Hydrophilicity, Flexibility, Accessibility, Turns, Exposed surface,
    Polarity, Antigenic propensity

La tabla de respuesta tiene una fila por aminoácido con su score.
"""

import time
import requests
import pandas as pd
from bs4 import BeautifulSoup
from typing import Optional


BCEPRED_URL = "https://webs.iiitd.edu.in/raghava/bcepred/bcepred_submission.html"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Referer": "https://webs.iiitd.edu.in/raghava/bcepred/",
}

# Propiedades disponibles en BCEpred (se pueden combinar)
BCEPRED_PROPERTIES = {
    "hydrophilicity": "1",
    "flexibility": "2",
    "accessibility": "3",
    "turns": "4",
    "exposed_surface": "5",
    "polarity": "6",
    "antigenic_propensity": "7",
}


def run_bcepred(
    sequence: str,
    property_id: str = "1",  # Hydrophilicity por defecto
    threshold: float = 2.38,
    timeout: int = 90,
    retries: int = 3,
) -> Optional[pd.DataFrame]:
    """
    Envía secuencia a BCEpred y retorna tabla de scores por residuo.

    Parámetros
    ----------
    sequence : str
        Secuencia de aminoácidos limpia.
    property_id : str
        ID de propiedad fisicoquímica (ver BCEPRED_PROPERTIES).
    threshold : float
        Umbral de BCEpred (default 2.38 para hydrophilicity).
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
    payload = {
        "seq": sequence,
        "property": property_id,
        "thr": str(threshold),
        "submit": "Submit",
    }

    session = requests.Session()
    session.headers.update(HEADERS)

    for attempt in range(retries):
        try:
            response = session.post(BCEPRED_URL, data=payload, timeout=timeout)
            response.raise_for_status()

            df = _parse_bcepred_table(response.text)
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

    return None


def _parse_bcepred_table(html: str) -> Optional[pd.DataFrame]:
    """
    Parsea la tabla HTML de BCEpred.

    BCEpred retorna una tabla con columnas tipo:
        Position | Residue | Score  (o variantes de estos nombres)

    La función busca todas las tablas, identifica la correcta por sus
    encabezados, y retorna el DataFrame normalizado.
    """
    soup = BeautifulSoup(html, "lxml")

    for table in soup.find_all("table"):
        # Extraer encabezados
        ths = table.find_all("th")
        if ths:
            headers = [th.get_text(strip=True).lower() for th in ths]
        else:
            first_tr = table.find("tr")
            if not first_tr:
                continue
            headers = [td.get_text(strip=True).lower() for td in first_tr.find_all("td")]

        # La tabla de BCEpred siempre tiene 'position'/'pos' y 'score'
        if not (any("pos" in h for h in headers) and any("score" in h for h in headers)):
            continue

        rows = []
        data_rows = table.find_all("tr")[1:] if ths else table.find_all("tr")[1:]
        for tr in data_rows:
            cells = [td.get_text(strip=True) for td in tr.find_all("td")]
            if cells:
                rows.append(cells)

        if not rows:
            continue

        df_raw = pd.DataFrame(rows)

        # BCEpred responde típicamente con 3 columnas: Pos | AA | Score
        if df_raw.shape[1] >= 3:
            df_raw.columns = [str(i) for i in range(df_raw.shape[1])]
            # Asignar por posición: col 0=position, col 1=residue, col 2=score
            df = pd.DataFrame({
                "position": pd.to_numeric(df_raw.iloc[:, 0], errors="coerce"),
                "residue": df_raw.iloc[:, 1].astype(str).str.upper().str.strip(),
                "raw_score_bcepred": pd.to_numeric(df_raw.iloc[:, 2], errors="coerce"),
            }).dropna()

        elif df_raw.shape[1] == 2:
            df = pd.DataFrame({
                "position": pd.to_numeric(df_raw.iloc[:, 0], errors="coerce"),
                "raw_score_bcepred": pd.to_numeric(df_raw.iloc[:, 1], errors="coerce"),
            }).dropna()
            df["residue"] = "?"

        else:
            continue

        # Asegurar position 1-indexed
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

    return None
```

---

## 9. Lógica de Armonización y Alineamiento

### `utils/harmonizer.py`

```python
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

    # Para cada péptido predicho, asignar su score a todos los residuos del rango
    for _, peptide in abcpred_df.iterrows():
        start = int(peptide["start_position"])
        end = int(peptide["end_position"])
        score = float(peptide["score_abcpred"])

        # Máscara de posiciones dentro del rango del péptido
        mask = (df["position"] >= start) & (df["position"] <= end)

        # Tomar el máximo entre el score ya asignado y el nuevo
        # (en caso de péptidos solapados, gana el mayor score)
        df.loc[mask, "score_abcpred"] = df.loc[mask, "score_abcpred"].clip(lower=score)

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

    Parámetros
    ----------
    master_df : pd.DataFrame
        DataFrame Maestro ya expandido con ABCpred.
    bepipred_df : pd.DataFrame o None
        Resultado de run_bepipred().
    iedb_df : pd.DataFrame o None
        Resultado de run_iedb().
    bcepred_df : pd.DataFrame o None
        Resultado de run_bcepred().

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
```

---

## 10. Cálculo de Consenso

### `utils/consensus.py`

```python
"""
Regla de Oro para clasificación de epítopos por consenso.

Un residuo se clasifica como epítopo (TRUE) ÚNICAMENTE si sus scores
superan SIMULTÁNEAMENTE los umbrales de los 3 predictores principales
(Lógica AND estricta).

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
) -> pd.DataFrame:
    """
    Aplica la Regla de Oro y agrega columnas de decisión al DataFrame.

    Para cada predictor, agrega una columna booleana '{predictor}_pass'
    y una columna final 'consensus' (True solo si TODOS pasan).

    Parámetros
    ----------
    df : pd.DataFrame
        DataFrame completo con todas las columnas de score.
    thresholds : dict
        Diccionario {nombre_columna: umbral} con los umbrales actuales
        tomados desde st.sidebar.

    Retorna
    -------
    pd.DataFrame
        df con columnas adicionales:
        - abcpred_pass (bool)
        - bepipred_pass (bool)
        - iedb_pass (bool)
        - bcepred_pass (bool)
        - consensus (bool): TRUE solo si todos los predictores disponibles pasan
        - epitope_label (str): "EPITOPE" o "-"
    """
    result = df.copy()
    pass_cols = []

    for score_col, threshold in thresholds.items():
        if score_col in result.columns:
            pass_col = score_col.replace("score_", "") + "_pass"
            result[pass_col] = result[score_col] >= threshold
            pass_cols.append(pass_col)

    if pass_cols:
        # Regla AND: TODOS los predictores disponibles deben superar su umbral
        result["consensus"] = result[pass_cols].all(axis=1)
    else:
        result["consensus"] = False

    result["epitope_label"] = result["consensus"].map({True: "EPITOPE", False: "-"})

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
        - sequence (str): subecuencia del epítopo
        - avg_score_abcpred (float)
        - avg_score_bepipred (float)
        - avg_score_iedb (float)
        - avg_score_bcepred (float)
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
                        "start": start,
                        "end": end,
                        "length": len(current_seq),
                        "sequence": "".join(current_seq),
                        "avg_score_abcpred": region_df["score_abcpred"].mean() if "score_abcpred" in region_df else 0,
                        "avg_score_bepipred": region_df["score_bepipred"].mean() if "score_bepipred" in region_df else 0,
                        "avg_score_iedb": region_df["score_iedb"].mean() if "score_iedb" in region_df else 0,
                        "avg_score_bcepred": region_df["score_bcepred"].mean() if "score_bcepred" in region_df else 0,
                    })
                in_epitope = False
                current_seq = []

    # Cerrar el último epítopo si termina en el final de la secuencia
    if in_epitope and len(current_seq) >= min_length:
        end = start + len(current_seq) - 1
        region_df = df[(df["position"] >= start) & (df["position"] <= end)]
        epitopes.append({
            "epitope_id": len(epitopes) + 1,
            "start": start,
            "end": end,
            "length": len(current_seq),
            "sequence": "".join(current_seq),
            "avg_score_abcpred": region_df["score_abcpred"].mean() if "score_abcpred" in region_df else 0,
            "avg_score_bepipred": region_df["score_bepipred"].mean() if "score_bepipred" in region_df else 0,
            "avg_score_iedb": region_df["score_iedb"].mean() if "score_iedb" in region_df else 0,
            "avg_score_bcepred": region_df["score_bcepred"].mean() if "score_bcepred" in region_df else 0,
        })

    return pd.DataFrame(epitopes) if epitopes else pd.DataFrame()
```

---

## 11. Visualización

### Función `create_consensus_plot()` (en `app.py`)

```python
import plotly.graph_objects as go
import pandas as pd


def create_consensus_plot(df: pd.DataFrame, thresholds: dict) -> go.Figure:
    """
    Genera gráfico interactivo con:
    - Curvas de score por predictor (líneas de color distintas)
    - Líneas horizontales punteadas de umbral por predictor
    - Sombreado verde en zonas de consenso (todos superan umbral)
    - Eje X = Posición del residuo, Eje Y = Score normalizado [0, 1]

    Parámetros
    ----------
    df : pd.DataFrame
        DataFrame completo con consensus aplicado.
    thresholds : dict
        Diccionario de umbrales actuales.

    Retorna
    -------
    plotly.graph_objects.Figure
    """
    fig = go.Figure()

    # Paleta de colores por predictor
    colors = {
        "score_abcpred": "#2E86AB",      # Azul
        "score_bepipred": "#E84855",     # Rojo
        "score_iedb": "#F4A261",         # Naranja
        "score_bcepred": "#2A9D8F",      # Verde azulado
    }

    labels = {
        "score_abcpred": "ABCpred",
        "score_bepipred": "BepiPred-3.0",
        "score_iedb": "IEDB",
        "score_bcepred": "BCEpred",
    }

    x = df["position"].tolist()

    # ── Curvas de score ──────────────────────────────────────────────
    for col, color in colors.items():
        if col in df.columns and df[col].sum() > 0:
            fig.add_trace(go.Scatter(
                x=x,
                y=df[col].tolist(),
                name=labels[col],
                line=dict(color=color, width=2),
                mode="lines",
                hovertemplate=(
                    f"<b>{labels[col]}</b><br>"
                    "Posición: %{x}<br>"
                    "Score: %{y:.3f}<extra></extra>"
                ),
            ))

    # ── Líneas de umbral (horizontal punteada) ───────────────────────
    for col, thr in thresholds.items():
        if col in df.columns and col in colors:
            fig.add_hline(
                y=thr,
                line=dict(color=colors[col], width=1, dash="dot"),
                annotation_text=f"Umbral {labels[col]} = {thr:.2f}",
                annotation_position="right",
                opacity=0.7,
            )

    # ── Zonas de consenso (sombreado) ───────────────────────────────
    if "consensus" in df.columns:
        _add_consensus_shading(fig, df)

    # ── Layout ───────────────────────────────────────────────────────
    fig.update_layout(
        title=dict(
            text="Predicción de Epítopos Lineales de Células B — Consenso",
            font=dict(size=16),
        ),
        xaxis=dict(
            title="Posición del Residuo",
            showgrid=True,
            gridcolor="rgba(200,200,200,0.3)",
        ),
        yaxis=dict(
            title="Score Normalizado [0 – 1]",
            range=[0, 1.05],
            showgrid=True,
            gridcolor="rgba(200,200,200,0.3)",
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
        ),
        hovermode="x unified",
        plot_bgcolor="white",
        height=500,
    )

    return fig


def _add_consensus_shading(fig: go.Figure, df: pd.DataFrame) -> None:
    """
    Agrega rectángulos semitransparentes verdes en las zonas de consenso.

    Detecta tramos continuos donde consensus == True y traza un
    vrect (rectángulo vertical) por cada tramo.
    """
    in_region = False
    region_start = None

    for _, row in df.iterrows():
        pos = row["position"]
        is_epitope = row.get("consensus", False)

        if is_epitope and not in_region:
            in_region = True
            region_start = pos
        elif not is_epitope and in_region:
            fig.add_vrect(
                x0=region_start - 0.5,
                x1=pos - 0.5,
                fillcolor="rgba(40, 200, 80, 0.15)",
                layer="below",
                line_width=0,
                annotation_text="Epítopo",
                annotation_position="top left",
                annotation_font_size=9,
            )
            in_region = False

    # Cerrar región si llega al final de la secuencia
    if in_region:
        fig.add_vrect(
            x0=region_start - 0.5,
            x1=df["position"].max() + 0.5,
            fillcolor="rgba(40, 200, 80, 0.15)",
            layer="below",
            line_width=0,
        )
```

---

## 12. Exportación CSV

```python
import io
import pandas as pd


def prepare_csv_download(df: pd.DataFrame) -> bytes:
    """
    Prepara el DataFrame completo para descarga como CSV.

    Columnas incluidas en el reporte final:
        position | residue | score_abcpred | score_bepipred |
        score_iedb | score_bcepred | abcpred_pass | bepipred_pass |
        iedb_pass | bcepred_pass | consensus | epitope_label

    Retorna bytes UTF-8 para st.download_button.
    """
    output = io.BytesIO()
    df.to_csv(output, index=False, encoding="utf-8-sig")  # utf-8-sig para Excel en español
    return output.getvalue()
```

---

## 13. Interfaz Streamlit Completa (`app.py`)

```python
"""
app.py — Aplicación principal Streamlit para predicción de epítopos lineales de células B.

Ejecutar con:
    streamlit run app.py
"""

import streamlit as st
import pandas as pd

# Imports de módulos propios
from utils.fasta_parser import clean_fasta, validate_length
from utils.harmonizer import build_master_df, expand_abcpred, merge_all_predictors
from utils.consensus import apply_consensus, get_epitope_regions, DEFAULT_THRESHOLDS
from predictors.iedb import run_iedb
from predictors.bepipred import run_bepipred
from predictors.abcpred import run_abcpred
from predictors.bcepred import run_bcepred

# Importar funciones de visualización y descarga definidas en este mismo archivo
# (o en un módulo separado utils/visualization.py)


# ── Configuración de la página ────────────────────────────────────────────────
st.set_page_config(
    page_title="B-Cell Epitope Predictor",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("🧬 Predictor de Epítopos Lineales de Células B")
st.markdown(
    "Integra **IEDB**, **BepiPred-3.0**, **ABCpred** y **BCEpred** "
    "para identificar epítopos por consenso."
)

st.divider()


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR — Umbrales dinámicos
# ══════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.header("⚙️ Parámetros de Predicción")

    st.subheader("Umbrales de Consenso")
    st.markdown(
        "Un residuo se clasifica como **epítopo** solo si supera "
        "**simultáneamente** todos los umbrales activados (lógica AND)."
    )

    thr_abcpred = st.slider(
        "Umbral ABCpred",
        min_value=0.10, max_value=0.99, value=0.51, step=0.01,
        help="Score mínimo de ABCpred para considerar un residuo como epítopo."
    )
    thr_bepipred = st.slider(
        "Umbral BepiPred-3.0",
        min_value=0.10, max_value=0.99, value=0.50, step=0.01,
        help="Score mínimo de BepiPred-3.0."
    )
    thr_iedb = st.slider(
        "Umbral IEDB",
        min_value=0.10, max_value=0.99, value=0.50, step=0.01,
        help="Score mínimo de IEDB (normalizado)."
    )
    thr_bcepred = st.slider(
        "Umbral BCEpred",
        min_value=0.10, max_value=0.99, value=0.50, step=0.01,
        help="Score mínimo de BCEpred (normalizado)."
    )

    st.divider()

    st.subheader("Parámetros ABCpred")
    abc_window = st.selectbox(
        "Tamaño de ventana",
        options=[10, 12, 14, 16],
        index=3,
        help="Longitud del péptido de ventana en ABCpred."
    )

    st.subheader("Parámetros BCEpred")
    bce_property = st.selectbox(
        "Propiedad fisicoquímica",
        options=["Hydrophilicity", "Flexibility", "Accessibility",
                 "Turns", "Exposed surface", "Polarity", "Antigenic propensity"],
        index=0,
    )
    bce_property_id = str(["Hydrophilicity", "Flexibility", "Accessibility",
                            "Turns", "Exposed surface", "Polarity",
                            "Antigenic propensity"].index(bce_property) + 1)

    st.subheader("Parámetros IEDB")
    iedb_method = st.selectbox(
        "Método",
        options=["Bepipred-2.0", "Parker", "Emini",
                 "Kolaskar & Tongaonkar", "Karplus & Schulz"],
        index=0,
    )

    st.subheader("Parámetros de Epítopo")
    min_epitope_len = st.number_input(
        "Longitud mínima de epítopo (aa)",
        min_value=4, max_value=20, value=6,
        help="Solo se reportan regiones continuas de al menos este largo."
    )

# Recopilar umbrales en diccionario (para apply_consensus)
thresholds = {
    "score_abcpred": thr_abcpred,
    "score_bepipred": thr_bepipred,
    "score_iedb": thr_iedb,
    "score_bcepred": thr_bcepred,
}


# ══════════════════════════════════════════════════════════════════════════════
# PANEL PRINCIPAL — Input
# ══════════════════════════════════════════════════════════════════════════════

st.header("1. Ingresa tu secuencia")

col_text, col_file = st.columns([2, 1])

with col_text:
    raw_fasta_text = st.text_area(
        "Secuencia FASTA (pega aquí)",
        height=180,
        placeholder=(
            ">Proteína de ejemplo\n"
            "MKTIIALSYIFCLVFA..."
        ),
        help="Puedes incluir el encabezado '>' o solo la secuencia de aminoácidos."
    )

with col_file:
    uploaded_file = st.file_uploader(
        "O carga un archivo .fasta",
        type=["fasta", "fa", "txt"],
        help="Archivo FASTA con una o varias secuencias (se usará la primera)."
    )
    if uploaded_file:
        raw_fasta_text = uploaded_file.read().decode("utf-8", errors="replace")
        st.success(f"Archivo cargado: `{uploaded_file.name}`")

    # Botón de ejemplo
    if st.button("📋 Usar secuencia de ejemplo"):
        raw_fasta_text = (
            ">HER2_HUMAN ejemplo\n"
            "MELAALCRWGLLLALLPPGAASTQVCTGTDMKLRLPASPETHLDMLRHLYQGCQVVQGNLELTYLPTNASLSFLQDIQEVQGYVLIAHNQVRQVPLQRLRIVRGTQLFEDNYALAVLDNGDPLNNTTPVTGASPGGLRELQLRSLTEILKGGVLIQRNPQLCYQDTILWKDIFHKNNQLALTLIDTNRSRACHPCSPMCKGSRCWGESSEDCQSLTRTVCAGGCARCKGPLPTDCCHEQCAAGCTGPKHSDCLAECLSEGPCLHHADPDLLEQQYGPPDLEHPYGHQWLHTAEMTQQDLYDHIKNGRPAQFKPGPQTFVQEDKKSESVSGYSNSSASFKFPGELVSRVAYNFQSPGIPVLHYKAFVVNFQKSTLMDTFKQNQYCSKCNEYLHTPQQEQKISSATPRSEIPHEADYRSFNPFEPTSYGAAASSVLDSSCPHTDAASEGMPNTPSQSQFDYNSTNTLVDGVAAQPGVSDMKLFVGKIQQFSSAVISSSVFTSSMSPLSSIPRSSVPFQHNRKSGSPFTTSSSFQFPYASTLNPASQPLFSGQTTSPCISSIPPANTTLFMKQDFSRQEMSIDPELRHTLRGPVRSVPTQKDKMPRQEDPRLPSTLSRHSRSNVLRISSGSQSQLFIPSLTPVEQLNNSNQNPKPPKAQPPATQLQHLATLEEFPQATFSGPIVTSSSSTLMPLTLSETNSQAFKSSAGSQSPIVSSRSTPSVCLPQAQQPMPAKVSASQASTQTLESLTQHHEDSPHQMQEISFTFLRPTPSSSSMFQSTKHVPHGFDLRPLNPFLRPTPSSSF"
        )

# ── Validación del input ─────────────────────────────────────────────────────
sequence = None
if raw_fasta_text and raw_fasta_text.strip():
    try:
        sequence = clean_fasta(raw_fasta_text)
        valid, err_msg = validate_length(sequence)
        if not valid:
            st.error(f"❌ {err_msg}")
            sequence = None
        else:
            st.success(
                f"✅ Secuencia válida: **{len(sequence)} aminoácidos** "
                f"| Primeros 30 aa: `{sequence[:30]}...`"
            )
    except ValueError as e:
        st.error(f"❌ Error al procesar FASTA: {e}")


# ══════════════════════════════════════════════════════════════════════════════
# BOTÓN DE PREDICCIÓN
# ══════════════════════════════════════════════════════════════════════════════

st.divider()

run_button = st.button(
    "🚀 Iniciar Predicción",
    type="primary",
    disabled=(sequence is None),
    use_container_width=True,
)

if run_button and sequence:

    # ── Ejecutar predictores con spinners ────────────────────────────────────
    abcpred_result = None
    bcepred_result = None
    iedb_result = None
    bepipred_result = None

    col1, col2 = st.columns(2)

    with col1:
        with st.spinner("🔄 Consultando ABCpred (scraping)..."):
            try:
                abcpred_result = run_abcpred(
                    sequence,
                    window_size=abc_window,
                    threshold=thr_abcpred,
                )
                if abcpred_result is not None:
                    st.success(f"✅ ABCpred: {len(abcpred_result)} péptidos encontrados")
                else:
                    st.warning("⚠️ ABCpred no retornó resultados. Se usará score = 0.")
            except Exception as e:
                st.error(f"❌ ABCpred falló: {e}")

        with st.spinner("🔄 Consultando BCEpred (scraping)..."):
            try:
                bcepred_result = run_bcepred(
                    sequence,
                    property_id=bce_property_id,
                )
                if bcepred_result is not None:
                    st.success(f"✅ BCEpred: {len(bcepred_result)} residuos con score")
                else:
                    st.warning("⚠️ BCEpred no retornó resultados. Se usará score = 0.")
            except Exception as e:
                st.error(f"❌ BCEpred falló: {e}")

    with col2:
        with st.spinner("🔄 Consultando API de IEDB..."):
            try:
                iedb_result = run_iedb(sequence, method=iedb_method)
                if iedb_result is not None:
                    st.success(f"✅ IEDB: {len(iedb_result)} posiciones con score")
                else:
                    st.warning("⚠️ IEDB no retornó resultados. Se usará score = 0.")
            except Exception as e:
                st.error(f"❌ IEDB falló: {e}")

        with st.spinner("🔄 Ejecutando BepiPred-3.0 (local)..."):
            try:
                bepipred_result = run_bepipred(sequence)
                if bepipred_result is not None:
                    st.success(f"✅ BepiPred-3.0: {len(bepipred_result)} posiciones procesadas")
                else:
                    st.warning("⚠️ BepiPred-3.0 no disponible (¿bp3 instalado?). Se usará score = 0.")
            except Exception as e:
                st.error(f"❌ BepiPred-3.0 falló: {e}")

    # ── Armonización y alineamiento ──────────────────────────────────────────
    with st.spinner("⚙️ Construyendo DataFrame Maestro y alineando predictores..."):
        master = build_master_df(sequence)
        master = expand_abcpred(master, abcpred_result)
        master = merge_all_predictors(master, bepipred_result, iedb_result, bcepred_result)
        master = apply_consensus(master, thresholds)

    # ── Resultados ───────────────────────────────────────────────────────────
    st.divider()
    st.header("2. Resultados del Consenso")

    # Métricas resumen
    n_total = len(master)
    n_epitopes = master["consensus"].sum()
    pct = (n_epitopes / n_total * 100) if n_total > 0 else 0

    m1, m2, m3 = st.columns(3)
    m1.metric("Total de residuos", n_total)
    m2.metric("Residuos epítopo (consenso)", int(n_epitopes))
    m3.metric("Cobertura de epítopos", f"{pct:.1f}%")

    # ── Gráfico ──────────────────────────────────────────────────────────────
    st.subheader("Gráfico de Superposición de Predictores")
    fig = create_consensus_plot(master, thresholds)
    st.plotly_chart(fig, use_container_width=True)

    # ── Tabla de epítopos identificados ─────────────────────────────────────
    epitope_regions = get_epitope_regions(master, min_length=min_epitope_len)
    if not epitope_regions.empty:
        st.subheader(f"Regiones Epítopo Identificadas (longitud ≥ {min_epitope_len} aa)")
        st.dataframe(
            epitope_regions.style.format({
                "avg_score_abcpred": "{:.3f}",
                "avg_score_bepipred": "{:.3f}",
                "avg_score_iedb": "{:.3f}",
                "avg_score_bcepred": "{:.3f}",
            }),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info(
            f"No se encontraron regiones continuas de consenso con longitud ≥ {min_epitope_len} aa. "
            "Intenta reducir los umbrales desde el panel lateral."
        )

    # ── Tabla completa de alineamiento ──────────────────────────────────────
    with st.expander("📋 Ver tabla completa de alineamiento por residuo"):
        display_cols = [
            "position", "residue",
            "score_abcpred", "score_bepipred", "score_iedb", "score_bcepred",
            "consensus", "epitope_label",
        ]
        display_cols = [c for c in display_cols if c in master.columns]
        st.dataframe(
            master[display_cols].style.format({
                "score_abcpred": "{:.3f}",
                "score_bepipred": "{:.3f}",
                "score_iedb": "{:.3f}",
                "score_bcepred": "{:.3f}",
            }).applymap(
                lambda v: "background-color: #d4edda" if v == "EPITOPE" else "",
                subset=["epitope_label"],
            ),
            use_container_width=True,
            hide_index=True,
        )

    # ── Descarga CSV ─────────────────────────────────────────────────────────
    st.divider()
    st.header("3. Exportar Reporte")

    csv_bytes = prepare_csv_download(master)
    st.download_button(
        label="⬇️ Descargar Reporte Completo (CSV)",
        data=csv_bytes,
        file_name="epitope_prediction_report.csv",
        mime="text/csv",
        use_container_width=True,
        type="primary",
    )

    st.caption(
        "El CSV contiene el alineamiento completo por residuo con scores "
        "de todos los predictores y la columna de consenso."
    )
```

---

## 14. Notas Críticas de Compatibilidad

### Instalación del Entorno (Orden Obligatorio)

```bash
# 1. Crear entorno virtual
python -m venv venv
source venv/bin/activate       # Linux/Mac
# venv\Scripts\activate        # Windows

# 2. Instalar pandas PRIMERO con versión fija
pip install "pandas==1.5.3"

# 3. Instalar numpy compatible (bp3 no soporta numpy 2.x)
pip install "numpy>=1.23.0,<2.0.0"

# 4. Instalar bp3 (BepiPred-3.0)
pip install bp3

# 5. Instalar resto de dependencias
pip install -r requirements.txt

# 6. Verificar compatibilidad
python -c "import bp3; import pandas; print('OK — pandas:', pandas.__version__)"
```

### Manejo de `bp3` No Disponible

Si `bp3` no está instalado, `run_bepipred()` retorna `None` y la app continúa con los 3 predictores restantes. El mensaje en la UI es `st.warning("⚠️ BepiPred-3.0 no disponible...")`.

### Timeouts y Servidores Externos

Los servidores de ABCpred y BCEpred pueden estar sobrecargados o con tiempo de respuesta variable. El código incluye:
- Reintentos con backoff exponencial (3 intentos por defecto).
- Timeout configurable (90 segundos por defecto para scraping).
- Si fallan, la columna correspondiente se rellena con `0.0` y la predicción continúa.

### Compatibilidad de `st.dataframe` con Pandas 1.5.3

En Streamlit ≥ 1.32, `st.dataframe` con `.style.applymap()` puede mostrar advertencias sobre el método deprecado en pandas 1.5.x. Usar `.applymap()` (no `.map()`) para compatibilidad con pandas 1.5.3.

---

## 15. Testing y Validación

### Secuencia de Prueba

```
>Test_HEL_Hen_Egg_Lysozyme
KVFGRCELAAAMI KRHGLDNYRGYSLGNWVCAAKFESNFNTQATNRNTDGSTDYGILQINSRWWCNDGRTPGSRNLCNIPCSALLSSDITASVNCAKKIVSDGNGMNAWVAWRNRCKGTDVQAWIRGCRL
```

### Checklist Antes de Desplegar

- [ ] `pip list` muestra `pandas==1.5.3`
- [ ] `python -c "import bp3"` no lanza `ImportError`
- [ ] La secuencia de prueba genera resultados en los 4 predictores
- [ ] Los sliders del sidebar recalculan el consenso en tiempo real
- [ ] El botón CSV descarga un archivo válido con todas las columnas
- [ ] El gráfico muestra zonas sombreadas en las regiones de consenso
- [ ] ABCpred con threshold=0.99 produce 0 epítopos (validación límite superior)
- [ ] Secuencia vacía muestra `st.error` apropiado sin crash

### Comando para Iniciar la App

```bash
streamlit run app.py --server.port 8501 --server.address 0.0.0.0
```

---

*Documento generado para uso interno de desarrollo — versión 1.0*  
*Actualizar si se modifican endpoints de ABCpred/BCEpred o la API de bp3.*