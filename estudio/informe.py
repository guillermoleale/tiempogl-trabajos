"""Tablas en Markdown para el informe de la etapa A, a partir de los CSV de `evaluar`.

    python -m estudio informe    # escribe resultados/etapa-a/tablas.md

Las mejoras son la reducción del error del método contra el mejor modelo solo, en el
mismo mes y sobre las mismas filas: 1 - error del método / error del mejor modelo solo.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import evaluar, metodos

NOMBRE_METODO = {
    'mejor_solo': 'mejor modelo solo',
    'promedio': 'promedio simple',
    'promedio_corregido': 'promedio con sesgo corregido',
    'pesos_error': 'pesos según el error',
    'regresion': 'regresión con pesos no negativos',
}
NOMBRE_MODELO = {
    'ecmwf_ifs025': 'ECMWF IFS 0,25°',
    'ecmwf_ifs': 'ECMWF IFS 9 km',
    'ecmwf_aifs025_single': 'ECMWF AIFS',
    'gfs_global': 'GFS',
    'icon_global': 'ICON',
    'gem_global': 'GEM',
    'jma_gsm': 'JMA',
    'meteofrance_arpege_world': 'ARPEGE',
    'ukmo_global_deterministic_10km': 'UKMO 10 km',
    'cma_grapes_global': 'CMA',
}
NOMBRE_VARIABLE = {
    'temperatura': 'Temperatura (EMA, °C)',
    'viento': 'Viento (EMA, km/h)',
    'lluvia6': 'Lluvia ≥ 1 mm en 6 h (Brier)',
    'lluvia6_directa': 'Lluvia ≥ 1 mm en 6 h, sin las ventanas de las 12 UTC sin grupo de 6 h (Brier)',
    'racha6': 'Ráfaga ≥ 50 km/h en 6 h (Brier)',
    'tormenta6': 'Tormenta en 6 h (Brier)',
}
ORDEN_VARIABLES = list(NOMBRE_VARIABLE)


def numero(x: float, decimales: int = 2) -> str:
    return '—' if pd.isna(x) else f'{x:.{decimales}f}'.replace('.', ',').replace('-', '−')


def porcentaje(x: float) -> str:
    return '—' if pd.isna(x) else f'{100 * x:+.1f} %'.replace('.', ',').replace('-', '−')


def tabla(encabezado: list[str], filas: list[list[str]]) -> str:
    lineas = ['| ' + ' | '.join(encabezado) + ' |', '|' + '---|' * len(encabezado)]
    lineas += ['| ' + ' | '.join(f) + ' |' for f in filas]
    return '\n'.join(lineas)


def resumen_compuerta(puerta: pd.DataFrame) -> str:
    """Por variable y día: qué método pasa, o cuál estuvo más cerca."""
    filas = []
    for variable in [v for v in ORDEN_VARIABLES if v in set(puerta['variable'])]:
        for dia in range(1, 8):
            g = puerta[(puerta['variable'] == variable) & (puerta['horizonte'] == dia)]
            if g.empty:
                filas.append([NOMBRE_VARIABLE[variable], str(dia), '0', 'sin dato', '—', '—', ''])
                continue
            n = int(g['pliegues'].max())
            periodo = f"{g['desde'].min()} a {g['hasta'].max()}"
            elegido = g[g['elegido']]
            if len(elegido):
                f = elegido.iloc[0]
                otros = ', '.join(NOMBRE_METODO[m] for m in g[g['pasa'] & ~g['elegido']]['metodo'])
                nota = f'también pasan: {otros}' if otros else ''
                filas.append([NOMBRE_VARIABLE[variable], str(dia), str(n), f"**{NOMBRE_METODO[f['metodo']]}**",
                              porcentaje(f['mejora_media']), porcentaje(f['mejora_minima']),
                              f'{periodo}; {nota}'.rstrip('; ')])
            else:
                f = g.sort_values(['pliegues_ganados', 'mejora_media'], ascending=False).iloc[0]
                sin = int(f.get('sin_resultado', 0) or 0)
                filas.append([NOMBRE_VARIABLE[variable], str(dia), str(n), 'ninguno',
                              porcentaje(f['mejora_media']), porcentaje(f['mejora_minima']),
                              f"{periodo}; el más cerca: {NOMBRE_METODO[f['metodo']]}, "
                              f"ganó {int(f['pliegues_ganados'])} de {n}"
                              + (f', sin resultado en {sin}' if sin else '')])
    return tabla(['Variable', 'Día', 'Meses de prueba', 'Método que pasa', 'Mejora media', 'Mejora mínima',
                  'Período y notas'], filas)


def errores_modelos(modelos: pd.DataFrame, variable: str) -> str:
    """EMA y sesgo de cada modelo por día, sobre todos sus pares."""
    g = modelos[modelos['variable'] == variable]
    filas = []
    for modelo in [m for m in NOMBRE_MODELO if m in set(g['modelo'])]:
        h = g[g['modelo'] == modelo].set_index('horizonte')
        celdas = [f"{numero(h.at[d, 'ema'])} ({numero(h.at[d, 'sesgo'])})" if d in h.index else '—'
                  for d in range(1, 8)]
        n = int(h['n'].max())
        filas.append([NOMBRE_MODELO[modelo], *celdas, f'{n:,}'.replace(',', '.'),
                      f"{h['desde'].min()} a {h['hasta'].max()}"])
    return tabla(['Modelo', *[f'Día {d}' for d in range(1, 8)], 'Pares (máx.)', 'Período'], filas)


def brier_eventos(pliegues: pd.DataFrame, variable: str) -> str:
    """Brier medio de climatología, de cada modelo calibrado y de los métodos, por día."""
    g = pliegues[pliegues['variable'] == variable]
    if g.empty:
        return ''
    nombres = ['climatologia', *metodos.METODOS_EVENTO]
    nombres += sorted({m for m in g['metodo'] if m.startswith('modelo:')},
                      key=lambda m: list(NOMBRE_MODELO).index(m.split(':')[1]))
    filas = []
    for nombre in nombres:
        h = g[g['metodo'] == nombre].groupby('horizonte')['error'].mean()
        if h.empty:
            continue
        etiqueta = ('climatología' if nombre == 'climatologia' else
                    NOMBRE_MODELO[nombre.split(':')[1]] + ' calibrado' if nombre.startswith('modelo:') else
                    NOMBRE_METODO[nombre])
        filas.append([etiqueta, *[numero(h.get(d, np.nan), 4) for d in range(1, 8)]])
    casos = g[g['metodo'] == 'mejor_solo'].groupby('horizonte').agg(n=('n', 'sum'), eventos=('eventos', 'sum'))
    filas.append(['casos (eventos)', *[f"{int(casos.at[d, 'n'])} ({int(casos.at[d, 'eventos'])})"
                                       if d in casos.index else '—' for d in range(1, 8)]])
    return tabla(['', *[f'Día {d}' for d in range(1, 8)]], filas)


def por_hora(horas: pd.DataFrame, variable: str, dia: int = 1) -> str:
    """Sesgo de cada modelo cada 3 horas UTC, el día indicado. El CSV tiene todas las horas."""
    g = horas[(horas['variable'] == variable) & (horas['horizonte'] == dia)]
    columnas = sorted(h for h in set(g['hora_utc']) if h % 3 == 0)
    filas = []
    for modelo in [m for m in NOMBRE_MODELO if m in set(g['modelo'])]:
        h = g[g['modelo'] == modelo].set_index('hora_utc')
        filas.append([NOMBRE_MODELO[modelo], *[numero(h.at[c, 'sesgo'], 1) if c in h.index else '—'
                                               for c in columnas]])
    return tabla(['Modelo', *[f'{c:02d}' for c in columnas]], filas)


def escribir(carpeta: Path) -> Path:
    pliegues = pd.read_csv(carpeta / 'pliegues.csv')
    puerta = pd.read_csv(carpeta / 'compuerta.csv')
    modelos = pd.read_csv(carpeta / 'modelos.csv')
    horas = pd.read_csv(carpeta / 'modelos-por-hora.csv')
    partes = ['## Compuerta por variable y día', resumen_compuerta(puerta)]
    for variable in ('temperatura', 'viento', 'lluvia6'):
        partes += [f'## Error de cada modelo: {variable}', 'EMA (sesgo), pronóstico menos observado.',
                   errores_modelos(modelos, variable)]
    for variable in evaluar.EVENTOS:
        partes += [f'## Brier medio de los meses de prueba: {variable}',
                   'Promedio simple de los meses. Climatología y métodos, de todos los meses; cada modelo '
                   'calibrado, solo de los meses en que entró.', brier_eventos(pliegues, variable)]
    for variable in ('temperatura', 'viento'):
        for dia in (1, 5):
            partes += [f'## Sesgo por hora UTC: {variable}, día {dia}', por_hora(horas, variable, dia)]
    partes += ['## Sesgo por hora UTC: lluvia6, día 1 (mm en 6 h)', por_hora(horas, 'lluvia6', 1)]
    destino = carpeta / 'tablas.md'
    destino.write_text('\n\n'.join(partes) + '\n')
    return destino
