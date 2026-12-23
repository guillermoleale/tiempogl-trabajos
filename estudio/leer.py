"""Lectura de lo crudo: cada fuente, tal como vino, a una tabla con horas UTC.

- SMN, dato horario: texto de ancho fijo, en hora oficial argentina (UTC-3 todo el año).
- OGIMET: un parte SYNOP por línea. Se lee la lluvia de 6 h (grupo 6RRRtR).
- IEM: CSV con un parte METAR por fila. Se leen ráfagas y tormentas.
- Open-Meteo, pronósticos pasados: JSON con series `{variable}_previous_day{N}`.
"""

from __future__ import annotations

import csv
import io
import re
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from trabajos.estaciones import ESTACIONES, POR_NOMBRE_SMN

HORA_OFICIAL = timedelta(hours=3)
NUDO_KMH = 1.852
MPS_KMH = 3.6
POR_OMM = {e.omm: e for e in ESTACIONES}


def _numero(texto: str) -> float:
    texto = texto.strip()
    return float(texto) if texto else np.nan


def leer_smn(texto: str) -> pd.DataFrame:
    """Dato horario del SMN de las estaciones de la región: temperatura (°C) y viento (km/h).

    Columnas de ancho fijo: FECHA (DDMMAAAA), HORA (hora oficial), TEMP, HUM, PNM, DD, FF
    y NOMBRE. Un dato faltante viene en blanco.
    """
    filas = []
    for linea in texto.splitlines():
        if len(linea) < 44 or not linea[:8].isdigit():
            continue
        estacion = POR_NOMBRE_SMN.get(linea[43:].strip())
        if estacion is None:
            continue
        fecha = datetime.strptime(linea[0:8], '%d%m%Y')
        hora = fecha + timedelta(hours=int(linea[8:14])) + HORA_OFICIAL
        filas.append((estacion.oaci, hora, _numero(linea[14:20]), _numero(linea[38:43])))
    return pd.DataFrame(filas, columns=['oaci', 'hora', 'temperatura', 'viento'])


PERIODO_TR = {'1': 6, '2': 12, '3': 18, '4': 24, '5': 1, '6': 2, '7': 3, '8': 9, '9': 15}


def lluvia_rrr(rrr: str) -> float:
    """Código RRR de la OMM (tabla 3590) a mm. 990 es inapreciable: cuenta como 0."""
    n = int(rrr)
    if n <= 988:
        return float(n)
    if n == 989:
        return 989.0
    if n == 990:
        return 0.0
    return (n - 990) / 10


def _grupo_6(grupos: list[str]) -> tuple[float, int] | None:
    for g in grupos:
        if len(g) == 5 and g[0] == '6' and g[1:4].isdigit() and g[4] in PERIODO_TR:
            return lluvia_rrr(g[1:4]), PERIODO_TR[g[4]]
    return None


def lluvia_de_parte(parte: str, hora: datetime) -> tuple[float, int] | None:
    """Lluvia (mm) y período (h) de un parte SYNOP, o None si no informa lluvia.

    Indicador iR (primer dígito del grupo iRiXhVV): 0 o 1, grupo 6 en la sección 1;
    2, en la sección 3; 3, no llovió (se toma el período de 6 h de las horas sinópticas
    principales); 4, no se observó.
    """
    g = parte.rstrip('=').split()
    if len(g) < 5 or g[0] != 'AAXX' or g[3] == 'NIL' or not g[3][0].isdigit():
        return None
    ir = g[3][0]
    resto = g[5:]
    if resto and resto[0].startswith('00'):
        resto = resto[1:]  # viento de 99 unidades o más
    fin1 = next((i for i, x in enumerate(resto) if x in ('333', '444', '555')), len(resto))
    seccion1 = resto[:fin1]
    seccion3: list[str] = []
    if '333' in resto:
        i3 = resto.index('333')
        fin3 = next((i for i, x in enumerate(resto[i3 + 1:], i3 + 1) if x in ('444', '555')), len(resto))
        seccion3 = resto[i3 + 1:fin3]
    if ir in ('0', '1'):
        return _grupo_6(seccion1)
    if ir == '2':
        return _grupo_6(seccion3)
    if ir == '3' and hora.hour % 6 == 0:
        return 0.0, 6
    return None


def leer_synop(texto: str) -> pd.DataFrame:
    """Lluvia de 6 h de los partes SYNOP de las 00, 06, 12 y 18 UTC."""
    filas = []
    for linea in texto.splitlines():
        partes = linea.split(',', 6)
        if len(partes) < 7 or not partes[0].isdigit():
            continue
        estacion = POR_OMM.get(int(partes[0]))
        if estacion is None:
            continue
        hora = datetime(*(int(x) for x in partes[1:6]))
        lluvia = lluvia_de_parte(partes[6], hora)
        if lluvia is not None and lluvia[1] == 6 and hora.hour % 6 == 0 and hora.minute == 0:
            filas.append((estacion.oaci, hora, lluvia[0]))
    df = pd.DataFrame(filas, columns=['oaci', 'hora', 'lluvia'])
    return df.drop_duplicates(['oaci', 'hora'], keep='last')


VIENTO = re.compile(r'^(\d{3}|VRB)(\d{2,3})(?:G(\d{2,3}))?(KT|MPS)$')
TORMENTA = re.compile(r'^(?:\+|-)?(?:VC)?TS[A-Z]*$|^RE(?:\+|-)?TS[A-Z]*$')


def datos_metar(metar: str) -> tuple[float, bool]:
    """Ráfaga (km/h, NaN si no informa) y si hay tormenta (TS, VCTS o RETS) en un METAR."""
    cuerpo = metar.split(' RMK')[0].split()
    racha = np.nan
    tormenta = False
    for token in cuerpo[2:]:
        m = VIENTO.match(token)
        if m and m.group(3):
            racha = int(m.group(3)) * (NUDO_KMH if m.group(4) == 'KT' else MPS_KMH)
        if TORMENTA.match(token):
            tormenta = True
    return racha, tormenta


def leer_metar(texto: str) -> pd.DataFrame:
    filas = []
    for fila in csv.DictReader(io.StringIO(texto)):
        if not fila.get('metar') or fila['metar'] == 'M':
            continue
        racha, tormenta = datos_metar(fila['metar'])
        filas.append((fila['station'], datetime.strptime(fila['valid'], '%Y-%m-%d %H:%M'), racha, tormenta))
    df = pd.DataFrame(filas, columns=['oaci', 'hora', 'racha', 'tormenta'])
    return df.drop_duplicates(['oaci', 'hora'], keep='last')


SERIE = re.compile(r'^(.+)_previous_day(\d)$')


def leer_anteriores(datos: dict, modelo: str, oaci: str) -> pd.DataFrame:
    """Pronósticos pasados de un modelo en una estación, en formato largo."""
    horas = pd.to_datetime(datos['hourly']['time'])
    partes = []
    for nombre, valores in datos['hourly'].items():
        m = SERIE.match(nombre)
        if not m:
            continue
        serie = pd.Series(np.asarray(valores, dtype=float), index=horas)
        serie = serie.dropna()
        if serie.empty:
            continue
        partes.append(pd.DataFrame({
            'modelo': modelo, 'oaci': oaci, 'hora': serie.index, 'variable': m.group(1),
            'horizonte': int(m.group(2)), 'valor': serie.to_numpy(),
        }))
    if not partes:
        return pd.DataFrame(columns=['modelo', 'oaci', 'hora', 'variable', 'horizonte', 'valor'])
    return pd.concat(partes, ignore_index=True)
