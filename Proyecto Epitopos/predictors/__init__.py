"""
Módulo predictors — Exporta todas las funciones de predicción.
"""
from .iedb import run_iedb
from .bepipred import run_bepipred
from .abcpred import run_abcpred
from .bcepred import run_bcepred

__all__ = ["run_iedb", "run_bepipred", "run_abcpred", "run_bcepred"]
