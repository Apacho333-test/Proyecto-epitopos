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
            f"Solo se permiten los 20 aminoácidos estándar (ACDEFGHIKLMNPQRSTVWY)."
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
