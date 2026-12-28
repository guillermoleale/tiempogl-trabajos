"""Pares del día 0 en Rosario Aero, con el mismo armado que los de la etapa A (`estudio.pares`).

Cada archivo de `open-meteo/dia0/` trae dos modelos; Open-Meteo nombra cada serie `{variable}_{modelo}`.
Acá cada serie pasa a llamarse `{variable}_previous_day0`, para usar `pares.columnas_modelo` tal cual.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .. import local, pares
from . import dia0

HORIZONTE = 0


def pronosticos(oaci: str) -> dict[str, pd.DataFrame]:
    """Por modelo, una tabla con una fila por hora UTC y las series del día 0."""
    partes: dict[str, list[pd.DataFrame]] = {}
    for ruta in local.archivos(f'{dia0.PREFIJO}{oaci}/'):
        modelos = ruta.parent.name.split('+')
        datos = json.loads(local.leer(ruta))
        h = datos['hourly']
        indice = pd.to_datetime(h['time'])
        for m in modelos:
            columnas = {f'{v}_previous_day{HORIZONTE}': np.asarray(h[f'{v}_{m}'], dtype='float32')
                        for v in dia0.VARIABLES if f'{v}_{m}' in h}
            partes.setdefault(m, []).append(pd.DataFrame(columnas, index=indice))
    salida = {}
    for m, lista in partes.items():
        tabla = pd.concat(lista).sort_index(kind='stable')
        tabla = tabla[~tabla.index.duplicated(keep='last')]
        salida[m] = tabla.reindex(pd.date_range(tabla.index[0], tabla.index[-1], freq='h'))
    return salida


def armar(variable: str, observado: pd.DataFrame, modelos: list[str], oaci: str = dia0.ESTACION.oaci) -> pd.DataFrame:
    """Tabla ancha del día 0 de una estación, con las columnas de `pares.armar`."""
    propio = observado[observado['oaci'] == oaci].dropna(subset=['obs']).set_index('hora')
    bloque = pd.DataFrame({'obs': propio['obs']})
    if 'origen' in propio:
        bloque['origen'] = propio['origen']
    tablas = pronosticos(oaci)
    for modelo in modelos:
        tabla = tablas.get(modelo)
        if tabla is None or tabla.empty:
            continue
        for sufijo, s in pares.columnas_modelo(variable, tabla, HORIZONTE).items():
            bloque[f'{modelo}{sufijo}'] = s.reindex(bloque.index).astype('float32')
    bloque.insert(0, 'horizonte', np.int8(HORIZONTE))
    bloque.insert(0, 'oaci', oaci)
    tabla = bloque.rename_axis('hora').reset_index()
    columnas = [c for c in tabla.columns if c not in ('oaci', 'hora', 'horizonte', 'obs', 'origen')]
    tabla = tabla.dropna(subset=columnas, how='all')
    if variable == 'tormenta6':
        # Como en `pares.armar`: un modelo que no trae CAPE entra solo con su lluvia.
        tabla = tabla.drop(columns=[c for c in columnas if ':' not in c and tabla[c].isna().all()])
    return tabla


def armar_todo(destino: Path, modelos: list[str]) -> dict[str, int]:
    destino.mkdir(parents=True, exist_ok=True)
    filas = {}
    for variable in pares.VARIABLES:
        tabla = armar(variable, pares.observado(variable), modelos)
        tabla.to_parquet(destino / f'{variable}.parquet', index=False)
        filas[variable] = len(tabla)
    return filas
