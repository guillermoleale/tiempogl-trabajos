"""Datos y tareas del relevamiento: pares de la etapa A y del día 0, y cada corrida por variable.

Las tareas viven acá, y no en `__main__`, para poder repartirlas entre procesos.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from trabajos import propio

from .. import evaluar, local
from . import candidatos, medicion, revision

RESULTADOS = Path(__file__).resolve().parents[2] / 'resultados' / 'relevamiento'
MODELOS = list(propio.MODELOS)  # los 9 del modelo propio: UKMO no entra por su licencia
HASTA = revision.HASTA  # meses cerrados: el último mes de prueba es 2026-11
DIAS = range(1, 8)


def carpeta_pares0() -> Path:
    return local.carpeta() / 'pares-dia0'


def solo_modelos(tabla: pd.DataFrame, modelos: list[str]) -> pd.DataFrame:
    """La tabla de pares con las columnas fijas y las de `modelos`."""
    return tabla[[c for c in tabla.columns if c in evaluar.FIJAS or c.split(':')[0] in modelos]]


def tabla(variable: str) -> pd.DataFrame:
    """Pares de la etapa A (días 1 a 7) y del día 0 de Rosario Aero, con los modelos del relevamiento."""
    a = pd.read_parquet(local.carpeta() / 'pares' / f'{variable}.parquet')
    cero = pd.read_parquet(carpeta_pares0() / f'{variable}.parquet')
    return solo_modelos(pd.concat([a, cero], ignore_index=True), MODELOS)


def medir_etapa_a(variable: str) -> pd.DataFrame:
    """Los métodos de la etapa A, con la medición corregida."""
    return medicion.medir(tabla(variable), variable, DIAS, medicion.CORREGIDA, hasta=HASTA)


def probar(tarea: tuple[str, int, str]) -> pd.DataFrame:
    """Los candidatos de la lista corta en una variable y un día, con la medición corregida.

    `base` elige con qué entrenamiento se elige el mejor modelo solo (ver `medicion.Medicion`).
    """
    variable, dia, base = tarea
    continua = variable in evaluar.CONTINUAS
    m = medicion.Medicion('publicada', 'solas', 'entreno', base)
    return medicion.medir(tabla(variable), variable, [dia], m, predictor=candidatos.predictor, hasta=HASTA,
                          historia_dias=candidatos.HISTORIA_BOOSTING if continua else None, conjunto=not continua)


def sensibilidad(variable: str) -> pd.DataFrame:
    """Eventos: los métodos de la etapa A con el mejor modelo solo calibrado con el día N, no con el probado."""
    m = medicion.Medicion('publicada', 'solas', 'entreno', 'dia')
    return medicion.medir(tabla(variable), variable, DIAS, m, hasta=HASTA)


def control_etapa_a(variable: str) -> pd.DataFrame:
    """La medición con sus tres parámetros por defecto, con los 10 modelos de la etapa A y sin el día 0."""
    a = pd.read_parquet(local.carpeta() / 'pares' / f'{variable}.parquet')
    return medicion.medir(a, variable, DIAS, medicion.ETAPA_A)


CLAVE_PLIEGUE = ['variable', 'dia', 'borde', 'entreno', 'mes']


def guardar(nombre: str, resultados: pd.DataFrame, orden: list[str]) -> pd.DataFrame:
    """Guarda el error de cada método por mes, los modelos de cada mes, la compuerta y la del día publicado.

    Las filas de cada modelo suelto (`modelo:*`) no se guardan.
    """
    RESULTADOS.mkdir(parents=True, exist_ok=True)
    errores = resultados[~resultados['metodo'].str.startswith('modelo:')]
    errores.drop(columns=['modelos', 'mejor_modelo']).to_csv(
        RESULTADOS / f'{nombre}-pliegues.csv', index=False, float_format='%.6g')
    base = resultados[(resultados['metodo'] == medicion.BASE) & (resultados['estacion'] == resultados['entreno'])]
    base[CLAVE_PLIEGUE + ['horizonte_prueba', 'n', 'sin_valor', 'mejor_modelo', 'modelos']].to_csv(
        RESULTADOS / f'{nombre}-modelos.csv', index=False)
    comp = medicion.compuerta(resultados, orden)
    comp.to_csv(RESULTADOS / f'{nombre}-compuerta.csv', index=False, float_format='%.4g')
    publicada = medicion.compuerta_publicada(comp)
    publicada.to_csv(RESULTADOS / f'{nombre}-dia-publicado.csv', index=False, float_format='%.4g')
    return publicada
