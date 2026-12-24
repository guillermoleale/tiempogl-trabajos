"""Controles de los datos que cita el informe de la etapa A.

    python -m estudio controles    # escribe resultados/etapa-a/controles.md

- Lluvia de las 12 UTC: los partes con solo la lluvia de 24 h, contra la suma de las
  tres de 6 h anteriores (ver `leer.lluvia_6_horas`).
- Ventanas de lluvia por estación y hora de fin, y ventanas METAR por estación.
- Qué trae cada modelo: porcentaje de horas con dato en el período pedido.
- Lluvia negativa en los pronósticos: por hora y en las sumas de 6 h.

Lee la copia local de lo crudo y los pares (`python -m estudio pares` antes).
"""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from trabajos import pasado
from trabajos.estaciones import ESTACIONES

from . import leer, local, pares
from .informe import NOMBRE_MODELO, numero, tabla

VARIABLES_PRONOSTICO = {
    'temperature_2m': 'temperatura',
    'wind_speed_10m': 'viento',
    'precipitation': 'lluvia',
    'wind_gusts_10m': 'ráfagas',
    'cape': 'CAPE',
}


# Rango posible en la región para cada variable pronosticada. Un valor afuera no puede ser real.
# Solo se cuenta: el estudio usa los valores como vienen. La lluvia negativa tiene su propia tabla.
RANGOS = {
    'temperature_2m': (-20.0, 50.0),
    'wind_speed_10m': (0.0, 150.0),
    'wind_gusts_10m': (0.0, 250.0),
    'cape': (0.0, 10000.0),
}


def control_12_utc(synop: pd.DataFrame) -> dict[str, int]:
    """Partes de las 12 UTC con la lluvia de 24 h y sin la de 6 h, contra las tres de 6 h previas.

    `completos`: tienen las de 6 h de las 18, 00 y 06 UTC anteriores (grupo, o 0 si iR es 3).
    `iguales`: la de 24 h es igual a su suma. `dentro_del_redondeo`: difiere a lo sumo por el
    redondeo del código RRR. `no_cierran`: difiere por más.
    """
    t = synop.sort_values(['oaci', 'hora'])
    seis = t[t['hora'].dt.hour != 12]
    valor = np.where(seis['lluvia6'].notna(), seis['lluvia6'], np.where(seis['ir'] == '3', 0.0, np.nan))
    seis = pd.Series(valor, index=pd.MultiIndex.from_frame(seis[['oaci', 'hora']]))
    candidatos = t[(t['hora'].dt.hour == 12) & t['lluvia6'].isna() & (t['ir'] != '3') & t['lluvia24'].notna()]
    n = {'candidatos': len(candidatos), 'completos': 0, 'iguales': 0, 'dentro_del_redondeo': 0, 'no_cierran': 0}
    for oaci, hora, total in candidatos[['oaci', 'hora', 'lluvia24']].itertuples(index=False):
        antes = [seis.get((oaci, hora - pd.Timedelta(hours=h)), np.nan) for h in (18, 12, 6)]
        if any(np.isnan(antes)):
            continue
        n['completos'] += 1
        diferencia = abs(total - sum(antes))
        n['iguales'] += bool(diferencia < 1e-9)
        if diferencia <= sum(leer._resolucion(x) for x in (total, *antes)):
            n['dentro_del_redondeo'] += 1
        else:
            n['no_cierran'] += 1
    return n


def ventanas_lluvia(lluvia: pd.DataFrame) -> pd.DataFrame:
    """Ventanas de lluvia de 6 h por estación y hora UTC de fin."""
    return lluvia.assign(fin=lluvia['hora'].dt.hour).pivot_table(
        index='oaci', columns='fin', values='lluvia', aggfunc='count', fill_value=0)


def cobertura() -> pd.DataFrame:
    """Por modelo, estación, variable y día: fracción de horas con dato en el período pedido."""
    filas = []
    for modelo in pares.modelos_bajados():
        desde = pd.Timestamp(max(pasado.MODELOS[modelo], pasado.INICIO))
        horas = pd.date_range(desde, pd.Timestamp(pasado.FIN + timedelta(days=1)), freq='h', inclusive='left')
        for estacion in ESTACIONES:
            t = pares.pronosticos(modelo, estacion.oaci)
            t = t.reindex(horas) if len(t) else pd.DataFrame(index=horas)
            for nombre in pasado.variables(estacion):
                variable, _, dia = nombre.rpartition('_previous_day')
                serie = t[nombre] if nombre in t else pd.Series(np.nan, index=horas)
                con_dato = serie.dropna()
                filas.append((modelo, estacion.oaci, variable, int(dia), serie.notna().mean(),
                              con_dato.index.min() if len(con_dato) else pd.NaT))
    return pd.DataFrame(filas, columns=['modelo', 'oaci', 'variable', 'dia', 'cobertura', 'primera'])


def lluvia_negativa(carpeta_pares: Path) -> pd.DataFrame:
    """Por modelo: horas con lluvia negativa y sumas de 6 h negativas en los pares de lluvia6."""
    filas = []
    seis = pd.read_parquet(carpeta_pares / 'lluvia6.parquet')
    for modelo in pares.modelos_bajados():
        horarias = pd.concat([pares.pronosticos(modelo, e.oaci).filter(like='precipitation_previous_day')
                              for e in ESTACIONES], ignore_index=True)
        valores = horarias.to_numpy(dtype=float).ravel()
        valores = valores[~np.isnan(valores)]
        sumas = seis[modelo].dropna() if modelo in seis else pd.Series(dtype=float)
        filas.append((modelo, int((valores < 0).sum()), len(valores), valores.min() if len(valores) else np.nan,
                      int((sumas < 0).sum()), len(sumas), sumas.min() if len(sumas) else np.nan))
    return pd.DataFrame(filas, columns=['modelo', 'horas_negativas', 'horas', 'minimo_hora',
                                        'sumas_negativas', 'sumas', 'minimo_suma'])


def fuera_de_rango() -> pd.DataFrame:
    """Por modelo, variable y día: horas pronosticadas fuera de RANGOS, en todas las estaciones."""
    filas = []
    for modelo in pares.modelos_bajados():
        for estacion in ESTACIONES:
            datos = pares.pronosticos(modelo, estacion.oaci)
            for columna in datos.columns:
                base, _, dia = columna.partition('_previous_day')
                if base not in RANGOS or not dia:
                    continue
                bajo, alto = RANGOS[base]
                serie = datos[columna]
                mal = serie[(serie < bajo) | (serie > alto)]
                if len(mal):
                    filas.append((modelo, base, int(dia), estacion.oaci, len(mal), float(mal.min()),
                                  float(mal.max()), mal.index.min(), mal.index.max()))
    columnas = ['modelo', 'variable', 'dia', 'oaci', 'horas', 'minimo', 'maximo', 'desde', 'hasta']
    tabla = pd.DataFrame(filas, columns=columnas)
    return (tabla.groupby(['modelo', 'variable', 'dia'])
            .agg(estaciones=('oaci', 'nunique'), horas=('horas', 'sum'), minimo=('minimo', 'min'),
                 maximo=('maximo', 'max'), desde=('desde', 'min'), hasta=('hasta', 'max'))
            .reset_index())


def temperatura_sin_fuera_de_rango(carpeta_pares: Path, modelo: str) -> pd.DataFrame:
    """EMA de temperatura de un modelo por día: con todos sus pares y sin los que están fuera de rango."""
    t = pd.read_parquet(carpeta_pares / 'temperatura.parquet', columns=['horizonte', 'obs', modelo]).dropna()
    bajo, alto = RANGOS['temperature_2m']
    dentro = t[modelo].between(bajo, alto)
    error = (t[modelo] - t['obs']).abs()
    return pd.DataFrame({
        'todos': error.groupby(t['horizonte']).mean(),
        'sin_fuera': error[dentro].groupby(t.loc[dentro, 'horizonte']).mean(),
        'pares_fuera': (~dentro).groupby(t['horizonte']).sum(),
    })


def _en_orden(modelos) -> list[str]:
    # Con una Series, `in` miraría el índice y no los valores: se pasa a conjunto.
    modelos = set(modelos)
    return [m for m in NOMBRE_MODELO if m in modelos] + sorted(m for m in modelos if m not in NOMBRE_MODELO)


def _por_ciento(x: float) -> str:
    return '—' if pd.isna(x) else f'{100 * x:.0f}'


def escribir(carpeta: Path) -> Path:
    carpeta.mkdir(parents=True, exist_ok=True)
    partes = ['# Controles de los datos', '']

    synop = pares.partes_synop()
    c = control_12_utc(synop)
    partes += ['## Lluvia de las 12 UTC', '',
               'Partes de las 12 UTC con la lluvia de 24 h y sin la de 6 h, contra la suma de las de 6 h '
               'de las 18, 00 y 06 UTC anteriores (grupo, o 0 si iR es 3).', '',
               tabla(['Partes', 'Con las tres de 6 h', 'Iguales', 'Dentro del redondeo', 'No cierran'],
                     [[str(c['candidatos']), str(c['completos']), str(c['iguales']),
                       str(c['dentro_del_redondeo']), str(c['no_cierran'])]]), '']

    lluvia = leer.lluvia_6_horas(synop)
    v = ventanas_lluvia(lluvia)
    origen = lluvia['origen'].value_counts()
    partes += ['## Ventanas de lluvia de 6 h', '',
               f'{len(lluvia)} ventanas: {origen.get("grupo", 0)} con grupo de 6 h, '
               f'{origen.get("ir3", 0)} con iR 3 y {origen.get("sin_grupo", 0)} de las 12 UTC sin grupo de 6 h. '
               f'Del {lluvia["hora"].min():%d/%m/%Y} al {lluvia["hora"].max():%d/%m/%Y}.', '',
               tabla(['Estación'] + [f'{h:02d} UTC' for h in v.columns],
                     [[o] + [str(int(x)) for x in v.loc[o]] for o in v.index]), '']

    metar = pares.ventanas_metar(pares.observaciones_metar())
    partes += ['## Ventanas METAR', '',
               f'Ventanas de 6 h con partes en al menos {pares.METAR_MINIMOS} horas distintas.', '',
               tabla(['Estación', 'Desde', 'Ventanas', 'Con tormenta', 'Con ráfaga ≥ 50 km/h'],
                     [[o, f'{g["hora"].min():%d/%m/%Y}', str(len(g)), str(int(g['tormenta'].sum())),
                       str(int((g['racha'] >= 50).sum()))] for o, g in metar.groupby('oaci')]), '']

    cob = cobertura()
    partes += ['## Qué trae cada modelo', '',
               'Porcentaje de horas con dato en el período pedido de cada modelo, promedio de las estaciones '
               'donde se pidió la variable (ráfagas y CAPE, solo en SAAR y SAAV). «Desde»: primera hora con '
               'dato del día 1 en alguna estación.', '']
    for variable, nombre in VARIABLES_PRONOSTICO.items():
        x = cob[cob['variable'] == variable]
        media = x.groupby(['modelo', 'dia'])['cobertura'].mean().unstack()
        primera = x[x['dia'] == 1].groupby('modelo')['primera'].min()
        filas = [[NOMBRE_MODELO.get(m, m)] + [_por_ciento(media.at[m, d]) for d in range(1, 8)]
                 + ['—' if pd.isna(primera.get(m)) else f'{primera[m]:%d/%m/%Y}'] for m in _en_orden(media.index)]
        partes += [f'### {nombre.capitalize()}', '',
                   tabla(['Modelo'] + [f'Día {d}' for d in range(1, 8)] + ['Desde'], filas), '']

    fuera = fuera_de_rango()
    hora = '%d/%m/%Y %H UTC'
    partes += ['## Pronósticos fuera de rango', '',
               'Horas pronosticadas fuera de un rango posible en la región: temperatura de −20 a 50 °C, viento '
               'de 0 a 150 km/h, ráfagas de 0 a 250 km/h y CAPE de 0 a 10.000 J/kg. La lluvia negativa va '
               'en la sección siguiente. El estudio usa estos valores como vienen.', '',
               tabla(['Modelo', 'Variable', 'Día', 'Estaciones', 'Horas', 'Mínimo', 'Máximo', 'Desde', 'Hasta'],
                     [[NOMBRE_MODELO.get(f.modelo, f.modelo), VARIABLES_PRONOSTICO[f.variable], str(f.dia),
                       str(f.estaciones), str(f.horas), numero(f.minimo, 1), numero(f.maximo, 1),
                       f'{f.desde:{hora}}', f'{f.hasta:{hora}}']
                      for f in fuera.sort_values(['modelo', 'variable', 'dia']).itertuples()]), '']
    for modelo in _en_orden(fuera.loc[fuera['variable'] == 'temperature_2m', 'modelo']):
        t = temperatura_sin_fuera_de_rango(local.carpeta() / 'pares', modelo)
        partes += [f'EMA de temperatura de {NOMBRE_MODELO.get(modelo, modelo)}, con todos sus pares y sin los '
                   'que están fuera de rango, en °C.', '',
                   tabla(['Día', 'Con todos', 'Sin los de fuera de rango', 'Pares fuera de rango'],
                         [[str(d), numero(f.todos), numero(f.sin_fuera), str(int(f.pares_fuera))]
                          for d, f in t.iterrows()]), '']

    neg = lluvia_negativa(local.carpeta() / 'pares')
    partes += ['## Lluvia negativa en los pronósticos', '',
               'Horas con lluvia negativa en todo lo bajado, y sumas de 6 h negativas en los pares de lluvia6.', '',
               tabla(['Modelo', 'Horas negativas', '% de las horas', 'Mínimo por hora (mm)',
                      'Sumas de 6 h negativas', 'Mínimo de 6 h (mm)'],
                     [[NOMBRE_MODELO.get(f.modelo, f.modelo), str(f.horas_negativas),
                       numero(100 * f.horas_negativas / f.horas if f.horas else np.nan, 3),
                       numero(f.minimo_hora), str(f.sumas_negativas), numero(f.minimo_suma)]
                      for f in neg.set_index('modelo').loc[_en_orden(neg['modelo'])].reset_index().itertuples()]), '']

    destino = carpeta / 'controles.md'
    destino.write_text('\n'.join(partes), encoding='utf-8')
    return destino
