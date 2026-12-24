"""Pares de pronóstico y observación, alineados en UTC.

Una tabla por variable, en formato ancho: una fila por estación, hora y horizonte,
con lo observado en `obs` y el pronóstico de cada modelo en una columna con su
nombre. Las horas son las de la observación; en las variables de 6 h, la hora es
el fin de la ventana (t-6 h, t].

| Variable | Observado | Pronóstico de cada modelo |
|---|---|---|
| temperatura | SMN, dato horario (°C) | `temperature_2m` de esa hora |
| viento | SMN, dato horario (km/h) | `wind_speed_10m` de esa hora |
| lluvia6 | SYNOP, lluvia de 6 h a las 00, 06, 12 y 18 UTC (mm); a las 12 UTC, 0 si el parte trae la de 24 h y no la de 6 h (ver `leer.lluvia_6_horas`) | suma de `precipitation` de las 6 horas (cada valor es la lluvia de la hora previa) |
| racha6 | METAR, la ráfaga más fuerte informada en la ventana, 0 si ninguno informa (km/h) | máximo de `wind_gusts_10m` de las 6 horas |
| tormenta6 | METAR, 1 si algún parte de la ventana informa tormenta (TS, VCTS o RETS) | máximo de `cape` de las 6 horas, si el modelo la trae; suma de lluvia en `{modelo}:lluvia` |

En lluvia6, `origen` dice de dónde sale lo observado (ver `leer.lluvia_6_horas`).
Las ventanas METAR cuentan solo si tienen partes en al menos METAR_MINIMOS horas distintas. Todas las
horas de una ventana tienen que tener pronóstico; si falta una, ese modelo queda vacío.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from trabajos.estaciones import ESTACIONES

from . import leer, local

VARIABLES = ('temperatura', 'viento', 'lluvia6', 'racha6', 'tormenta6')
VENTANA = 6
METAR_MINIMOS = 5
ESTACIONES_METAR = tuple(e.oaci for e in ESTACIONES if e.metar_completo)


def observaciones_smn() -> pd.DataFrame:
    partes = [leer.leer_smn(local.leer(r).decode('latin-1')) for r in local.archivos('smn/datohorario/')]
    # Un archivo sin las estaciones de la región da una tabla vacía, que deja las columnas como objeto.
    tabla = pd.concat(partes, ignore_index=True).astype({'temperatura': float, 'viento': float})
    return tabla.drop_duplicates(['oaci', 'hora'], keep='last')


def partes_synop() -> pd.DataFrame:
    partes = [leer.leer_synop(local.leer(r).decode('latin-1')) for r in local.archivos('ogimet/synop/')]
    return pd.concat(partes, ignore_index=True).drop_duplicates(['oaci', 'hora'], keep='last')


def observaciones_synop() -> pd.DataFrame:
    return leer.lluvia_6_horas(partes_synop())


def observaciones_metar() -> pd.DataFrame:
    partes = [leer.leer_metar(local.leer(r).decode('utf-8', 'replace')) for r in local.archivos('iem/metar/')]
    return pd.concat(partes, ignore_index=True).drop_duplicates(['oaci', 'hora'], keep='last')


def ventanas_metar(metar: pd.DataFrame) -> pd.DataFrame:
    """Por estación y fin de ventana de 6 h: ráfaga máxima (0 si no hay) y tormenta (0/1)."""
    m = metar[metar['oaci'].isin(ESTACIONES_METAR)].copy()
    # Un parte de las HH:MM cae en la ventana que termina en el próximo múltiplo de 6 h
    # (uno de las 06:00 justo cae en la que termina a las 06:00).
    fin = m['hora'].dt.ceil(f'{VENTANA}h')
    m['fin'] = fin
    m['hora_entera'] = m['hora'].dt.floor('h')
    g = m.groupby(['oaci', 'fin'])
    tabla = pd.DataFrame({
        'partes': g['hora_entera'].nunique(),  # horas con parte: los SPECI de una misma hora cuentan una vez
        'racha': g['racha'].max().fillna(0.0),
        'tormenta': g['tormenta'].any().astype(float),
    }).reset_index().rename(columns={'fin': 'hora'})
    return tabla[tabla['partes'] >= METAR_MINIMOS].drop(columns='partes')


def pronosticos(modelo: str, oaci: str, prefijos: tuple[str, ...] = ('open-meteo/anteriores/',)) -> pd.DataFrame:
    """Todas las series de un modelo en una estación, con una fila por hora UTC.

    Lee los archivos de cada prefijo, en ese orden. Si dos traen la misma hora, queda el último.
    """
    partes = []
    for ruta in [r for p in prefijos for r in local.archivos(f'{p}{modelo}/{oaci}/')]:
        datos = json.loads(local.leer(ruta))
        h = datos['hourly']
        partes.append(pd.DataFrame({k: np.asarray(v, dtype='float32') for k, v in h.items() if k != 'time'},
                                   index=pd.to_datetime(h['time'])))
    if not partes:
        return pd.DataFrame()
    tabla = pd.concat(partes).sort_index(kind='stable')
    tabla = tabla[~tabla.index.duplicated(keep='last')]
    completo = pd.date_range(tabla.index[0], tabla.index[-1], freq='h')
    return tabla.reindex(completo)


def serie(tabla: pd.DataFrame, variable: str, horizonte: int) -> pd.Series:
    nombre = f'{variable}_previous_day{horizonte}'
    return tabla[nombre] if nombre in tabla else pd.Series(np.nan, index=tabla.index, dtype='float32')


def de_6_horas(s: pd.Series, como: str) -> pd.Series:
    """Agrega las 6 horas que terminan en cada hora; NaN si falta alguna. Deja solo 00, 06, 12 y 18 UTC."""
    ventana = s.rolling(VENTANA, min_periods=VENTANA)
    agregado = ventana.sum() if como == 'suma' else ventana.max()
    return agregado[agregado.index.hour % VENTANA == 0]


def columnas_modelo(variable: str, tabla: pd.DataFrame, horizonte: int) -> dict[str, pd.Series]:
    """Pronóstico de un modelo para la variable y el horizonte, en las horas de la observación."""
    if variable == 'temperatura':
        return {'': serie(tabla, 'temperature_2m', horizonte)}
    if variable == 'viento':
        return {'': serie(tabla, 'wind_speed_10m', horizonte)}
    if variable == 'lluvia6':
        return {'': de_6_horas(serie(tabla, 'precipitation', horizonte), 'suma')}
    if variable == 'racha6':
        return {'': de_6_horas(serie(tabla, 'wind_gusts_10m', horizonte), 'max')}
    if variable == 'tormenta6':
        return {'': de_6_horas(serie(tabla, 'cape', horizonte), 'max'),
                ':lluvia': de_6_horas(serie(tabla, 'precipitation', horizonte), 'suma')}
    raise ValueError(variable)


def armar(variable: str, observado: pd.DataFrame, modelos: list[str],
          leer_pronosticos=pronosticos) -> pd.DataFrame:
    """Tabla ancha de pares. `observado` tiene columnas oaci, hora y obs."""
    estaciones = ESTACIONES_METAR if variable in ('racha6', 'tormenta6') else tuple(e.oaci for e in ESTACIONES)
    filas = []
    for oaci in estaciones:
        propio = observado[observado['oaci'] == oaci].dropna(subset=['obs']).set_index('hora')
        if propio.empty:
            continue
        obs = propio['obs']
        tablas = {m: leer_pronosticos(m, oaci) for m in modelos}
        for horizonte in range(1, 8):
            bloque = pd.DataFrame({'obs': obs})
            if 'origen' in propio:
                bloque['origen'] = propio['origen']
            for modelo, tabla in tablas.items():
                if tabla.empty:
                    continue
                for sufijo, s in columnas_modelo(variable, tabla, horizonte).items():
                    bloque[f'{modelo}{sufijo}'] = s.reindex(bloque.index).astype('float32')
            bloque.insert(0, 'horizonte', np.int8(horizonte))
            bloque.insert(0, 'oaci', oaci)
            filas.append(bloque.rename_axis('hora').reset_index())
    tabla = pd.concat(filas, ignore_index=True)
    columnas_pronostico = [c for c in tabla.columns if c not in ('oaci', 'hora', 'horizonte', 'obs', 'origen')]
    tabla = tabla.dropna(subset=columnas_pronostico, how='all')
    if variable == 'tormenta6':
        # Un modelo que no trae CAPE entra solo con su lluvia.
        sin_cape = [c for c in columnas_pronostico if ':' not in c and tabla[c].isna().all()]
        tabla = tabla.drop(columns=sin_cape)
    return tabla


def observado(variable: str) -> pd.DataFrame:
    if variable in ('temperatura', 'viento'):
        smn = observaciones_smn()
        return smn.rename(columns={variable: 'obs'})[['oaci', 'hora', 'obs']]
    if variable == 'lluvia6':
        return observaciones_synop().rename(columns={'lluvia': 'obs'})
    ventanas = ventanas_metar(observaciones_metar())
    columna = 'racha' if variable == 'racha6' else 'tormenta'
    return ventanas.rename(columns={columna: 'obs'})[['oaci', 'hora', 'obs']]


def modelos_bajados() -> list[str]:
    raiz = local.carpeta() / 'open-meteo' / 'anteriores'
    return sorted(p.name for p in raiz.iterdir() if p.is_dir()) if raiz.exists() else []


def armar_todo(destino) -> dict[str, int]:
    """Arma y guarda en Parquet los pares de cada variable. Devuelve las filas de cada una."""
    destino.mkdir(parents=True, exist_ok=True)
    modelos = modelos_bajados()
    filas = {}
    for variable in VARIABLES:
        tabla = armar(variable, observado(variable), modelos)
        tabla.to_parquet(destino / f'{variable}.parquet', index=False)
        filas[variable] = len(tabla)
    return filas

