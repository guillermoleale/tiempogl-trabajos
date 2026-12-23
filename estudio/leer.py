"""Lectura de lo crudo: cada fuente, tal como vino, a una tabla con horas UTC.

- SMN, dato horario: texto de ancho fijo, en hora oficial argentina (UTC-3 todo el año).
- OGIMET: un parte SYNOP por línea. Se lee la lluvia de 6 y de 24 h (grupos 6RRRtR).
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


def _grupos_6(grupos: list[str]) -> dict[int, float]:
    """Lluvia (mm) por período (h) de los grupos 6RRRtR de una sección."""
    lluvia: dict[int, float] = {}
    for g in grupos:
        if len(g) == 5 and g[0] == '6' and g[1:4].isdigit() and g[4] in PERIODO_TR:
            lluvia.setdefault(PERIODO_TR[g[4]], lluvia_rrr(g[1:4]))
    return lluvia


def lluvia_de_parte(parte: str) -> tuple[str, dict[int, float]] | None:
    """Indicador iR y lluvia (mm) por período (h) de un parte SYNOP. None si no hay parte.

    iR es el primer dígito del grupo iRiXhVV: 0, grupos 6 en las secciones 1 y 3; 1, solo
    en la 1; 2, solo en la 3; 3, no llovió en el período; 4, no se observó. En la región,
    a las 12 UTC la sección 1 trae la lluvia de 24 h y la sección 3, la de 6 h (o la de
    12 h en las estaciones que cierran de noche).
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
        # Algunos partes traen el comienzo de la sección 5 mal escrito (55, 5555): también corta.
        fin3 = next((i for i, x in enumerate(resto[i3 + 1:], i3 + 1) if x in ('444', '555', '55', '5555', '55555')),
                    len(resto))
        seccion3 = resto[i3 + 1:fin3]
    lluvia: dict[int, float] = {}
    if ir in ('0', '2'):
        lluvia.update(_grupos_6(seccion3))
    if ir in ('0', '1'):
        for periodo, mm in _grupos_6(seccion1).items():
            lluvia.setdefault(periodo, mm)
    return ir, lluvia


def leer_synop(texto: str) -> pd.DataFrame:
    """Lluvia de 6 h y de 24 h de los partes SYNOP de las 00, 06, 12 y 18 UTC, como vino.

    `lluvia6` y `lluvia24` quedan en NaN si el parte no las trae; `ir` es el indicador.
    """
    filas = []
    for linea in texto.splitlines():
        partes = linea.split(',', 6)
        if len(partes) < 7 or not partes[0].isdigit():
            continue
        estacion = POR_OMM.get(int(partes[0]))
        if estacion is None:
            continue
        hora = datetime(*(int(x) for x in partes[1:6]))
        if hora.hour % 6 or hora.minute:
            continue
        leido = lluvia_de_parte(partes[6])
        if leido is None:
            continue
        ir, lluvia = leido
        filas.append((estacion.oaci, hora, ir, lluvia.get(6, np.nan), lluvia.get(24, np.nan)))
    df = pd.DataFrame(filas, columns=['oaci', 'hora', 'ir', 'lluvia6', 'lluvia24'])
    return df.drop_duplicates(['oaci', 'hora'], keep='last')


def _resolucion(mm: float) -> float:
    """Media unidad de lo que el código RRR puede expresar: décimas bajo 1 mm, mm enteros desde 1 mm."""
    return 0.05 if mm < 1 else 0.5


def lluvia_6_horas(synop: pd.DataFrame) -> pd.DataFrame:
    """Lluvia de 6 h por estación y fin de ventana (00, 06, 12 y 18 UTC), con su origen.

    - `grupo`: el parte trae el grupo de 6 h.
    - `ir3`: iR es 3, no llovió en el período (de 6 h o más): vale 0.
    - `sin_grupo`: a las 12 UTC, el parte trae la lluvia de 24 h y no la de 6 h. En la
      región eso quiere decir que no llovió en esas 6 h: vale 0. Si están las de 6 h de las
      18, 00 y 06 UTC anteriores, se controla: si la de 24 h y su suma difieren por más que
      el redondeo del código RRR, los partes no cierran y la ventana queda sin dato.

    La ventana de las 12 UTC cuenta solo si la estación dio la de 6 h de las 06 UTC de ese
    día. Las que cierran de noche dan a las 12 UTC la de 12 h, y en los días con lluvia no
    se puede saber la de 6 h: sin esta regla quedarían solo sus días secos.
    """
    t = synop.sort_values(['oaci', 'hora']).reset_index(drop=True)
    directa = t['lluvia6'].notna()
    ir3 = (t['ir'] == '3') & ~directa
    t = t.assign(lluvia=np.where(directa, t['lluvia6'], np.where(ir3, 0.0, np.nan)),
                 origen=np.where(directa, 'grupo', np.where(ir3, 'ir3', '')))
    doce = t['hora'].dt.hour == 12
    seis = t[~doce].set_index(['oaci', 'hora'])['lluvia']
    for i in t.index[doce]:
        oaci, hora = t.at[i, 'oaci'], t.at[i, 'hora']
        antes = [seis.get((oaci, hora - pd.Timedelta(hours=h)), np.nan) for h in (18, 12, 6)]
        if np.isnan(antes[2]):
            t.at[i, 'lluvia'] = np.nan
            continue
        completas = not any(np.isnan(antes))
        if t.at[i, 'origen'] == 'ir3' and completas and sum(antes) > 0:
            t.at[i, 'lluvia'] = np.nan  # iR 3 dice que no llovió en 24 h y los partes anteriores, que sí
        elif t.at[i, 'origen'] == '' and not np.isnan(t.at[i, 'lluvia24']):
            total = t.at[i, 'lluvia24']
            if completas:
                redondeo = sum(_resolucion(x) for x in (total, *antes))
                if abs(total - sum(antes)) > redondeo:
                    continue  # los partes no cierran: sin dato
            t.at[i, 'lluvia'] = 0.0
            t.at[i, 'origen'] = 'sin_grupo'
    return t.loc[t['lluvia'].notna(), ['oaci', 'hora', 'lluvia', 'origen']].reset_index(drop=True)


VIENTO = re.compile(r'^(\d{3}|VRB)(\d{2,3})(?:G(\d{2,3}))?(KT|MPS)$')
TORMENTA = re.compile(r'^(?:\+|-)?(?:VC)?TS[A-Z]*$|^RE(?:\+|-)?TS[A-Z]*$')


def datos_metar(metar: str) -> tuple[float, bool]:
    """Ráfaga (km/h, NaN si no informa) y si hay tormenta (TS, VCTS o RETS) en un METAR.

    Se lee solo lo observado: se corta en RMK y en el pronóstico de tendencia (TEMPO, BECMG, NOSIG).
    """
    cuerpo = []
    for token in metar.split():
        if token in ('RMK', 'TEMPO', 'BECMG', 'NOSIG'):
            break
        cuerpo.append(token)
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
