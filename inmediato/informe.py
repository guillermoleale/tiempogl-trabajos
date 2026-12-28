"""Fase 9, etapa A: tablas en Markdown para el informe, a partir de los CSV de la compuerta.

    python -m inmediato informe    # escribe resultados/fase9-etapa-a/tablas.md

La mejora de un mes es 1 − Brier del método / Brier de la referencia, en el mismo mes y sobre
las mismas filas, contra cada referencia por separado.
"""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from .compuerta import METODOS, NOMBRE
from .filas import HORIZONTES

VARIABLES = {'rayos': 'Rayos a menos de 20 km', 'lluvia': 'Lluvia en el METAR'}


def leer(ruta: Path) -> list[dict]:
    with ruta.open() as f:
        return list(csv.DictReader(f))


def pct(x: str | float) -> str:
    if x in ('', None):
        return '—'
    v = float(x) * 100
    return f'{v:+.0f} %'.replace('-', '−')


def num(x: float, decimales: int = 3) -> str:
    return f'{x:.{decimales}f}'.replace('.', ',')


def ventana(k: int) -> str:
    return f'{k}–{k + 1} h'


def tablas(resultados: Path) -> str:
    compuertas = leer(resultados / 'compuerta.csv')
    meses = leer(resultados / 'meses.csv')
    confiabilidad = leer(resultados / 'confiabilidad.csv')
    modelos = json.loads((resultados / 'modelos.json').read_text())
    salida = ['# Fase 9, etapa A: tablas', '']
    cabecera = '| Estación | ' + ' | '.join(ventana(int(k)) for k in HORIZONTES) + ' |'
    linea = '|---|' + '---|' * len(HORIZONTES)

    salida += ['## Qué pasa la compuerta', '',
               'Por estación y horizonte, el método más simple que les gana a las dos referencias en todos '
               'los meses de prueba; «—» si ninguno.', '']
    for variable, titulo in VARIABLES.items():
        filas_v = [c for c in compuertas if c['variable'] == variable]
        estaciones = list(dict.fromkeys(c['oaci'] for c in filas_v))
        salida += [f'### {titulo}', '', cabecera, linea]
        for e in estaciones:
            celdas = []
            for k in HORIZONTES:
                pasa = [c['metodo'] for c in filas_v if c['oaci'] == e and int(c['horizonte']) == k and c['pasa'] == 'True']
                celdas.append(NOMBRE[pasa[0]] if pasa else '—')
            salida.append(f'| {e} | ' + ' | '.join(celdas) + ' |')
        salida.append('')

    salida += ['## Por cuánto, frente a cada referencia', '',
               'Mejora media de los meses que cuentan y, entre paréntesis, la del peor mes. '
               '✓: ganó en todos los meses que cuentan contra esa referencia.', '']
    for variable, titulo in VARIABLES.items():
        for metodo in METODOS:
            for ref, nombre_ref in (('persistencia', 'a la persistencia'), ('modelo', 'al mejor modelo de las fuentes')):
                filas_v = [c for c in compuertas if c['variable'] == variable and c['metodo'] == metodo]
                estaciones = list(dict.fromkeys(c['oaci'] for c in filas_v))
                salida += [f'### {titulo}: {NOMBRE[metodo].lower()} frente {nombre_ref}', '', cabecera, linea]
                for e in estaciones:
                    celdas = []
                    for k in HORIZONTES:
                        c = next(c for c in filas_v if c['oaci'] == e and int(c['horizonte']) == k)
                        marca = ' ✓' if c[f'pasa:{ref}'] == 'True' else ''
                        celdas.append(f'{pct(c[f"mejoraMedia:{ref}"])} ({pct(c[f"peorMejora:{ref}"])}){marca}')
                    salida.append(f'| {e} | ' + ' | '.join(celdas) + ' |')
                salida.append('')

    salida += ['## Meses que no cuentan contra una referencia (decisión 2)', '',
               'Un mes en que la referencia da Brier 0 no cuenta contra esa referencia y sigue contando contra la otra.', '']
    hay = False
    for c in compuertas:
        if c['metodo'] != METODOS[0]:
            continue
        for ref in ('persistencia', 'modelo'):
            if c[f'mesesQueNoCuentan:{ref}']:
                hay = True
                salida.append(f'- {VARIABLES[c["variable"]]}, {c["oaci"]}, {ventana(int(c["horizonte"]))}, contra '
                              f'{"la persistencia" if ref == "persistencia" else "el modelo"}: '
                              f'{c[f"mesesQueNoCuentan:{ref}"]}')
    if not hay:
        salida.append('- Ninguno.')
    sin_medir = sorted({(c['variable'], c['oaci'], c['mesesSinMedir']) for c in compuertas if c['mesesSinMedir']})
    salida += ['', 'Meses de prueba sin medir (no pasan):', '']
    salida += [f'- {VARIABLES[v]}, {e}: {m}' for v, e, m in sin_medir] or ['- Ninguno.']
    primeros = Counter(c['primerMesDePrueba'] for c in compuertas)
    general = primeros.most_common(1)[0][0] if primeros else ''
    tardios = sorted({(c['variable'], c['oaci'], c['primerMesDePrueba'], c['mesesDePrueba']) for c in compuertas
                      if c['primerMesDePrueba'] != general})
    salida += ['', f'Primer mes de prueba: {general}, salvo donde la estación tiene menos de 180 días de datos:', '']
    salida += [f'- {VARIABLES[v]}, {e}: desde {m or "ninguno"}, {n} meses' for v, e, m, n in tardios] or ['- Ninguna.']
    salida.append('')

    salida += ['## Eventos por mes', '', 'Filas con evento sobre filas medidas, en la ventana de 0 a 1 h.', '']
    for variable, titulo in VARIABLES.items():
        filas_v = [m for m in meses if m['variable'] == variable and int(m['horizonte']) == 0]
        estaciones = list(dict.fromkeys(m['oaci'] for m in filas_v))
        lista_meses = list(dict.fromkeys(m['mes'] for m in filas_v))
        salida += [f'### {titulo}', '', '| Mes | ' + ' | '.join(estaciones) + ' |', '|---|' + '---|' * len(estaciones)]
        for mes in lista_meses:
            celdas = []
            for e in estaciones:
                m = next(m for m in filas_v if m['oaci'] == e and m['mes'] == mes)
                celdas.append(f'{m.get("eventos") or "—"} / {m.get("filas") or "—"}')
            salida.append(f'| {mes} | ' + ' | '.join(celdas) + ' |')
        salida.append('')

    salida += ['## Modelo de referencia elegido en el entrenamiento', '',
               f'Modelos con corridas en todos los meses de prueba: rayos, '
               f'{", ".join(NOMBRE[m] for m in modelos["modelosConCorridasEnTodosLosMeses"]["rayos"])}; lluvia, '
               f'{", ".join(NOMBRE[m] for m in modelos["modelosConCorridasEnTodosLosMeses"]["lluvia"])}.', '',
               '| Variable | Estación | Meses con cada modelo (todos los horizontes) | Filas con una corrida anterior a la esperada |',
               '|---|---|---|---|']
    conteo: dict[tuple, Counter] = defaultdict(Counter)
    anterior: Counter = Counter()
    for m in meses:
        if m.get('modelo'):
            conteo[(m['variable'], m['oaci'])][m['modelo']] += 1
            anterior[(m['variable'], m['oaci'])] += int(m.get('filasConCorridaAnterior') or 0)
    for (v, e), c in conteo.items():
        salida.append(f'| {VARIABLES[v]} | {e} | ' + ', '.join(f'{NOMBRE[k]} {n}' for k, n in c.most_common())
                      + f' | {anterior[(v, e)]} |')
    salida.append('')

    salida += ['## Confiabilidad', '',
               'Todas las estaciones juntas, en los meses de prueba. Cada celda: probabilidad media → '
               'frecuencia observada (filas). No entra en la compuerta.', '']
    for variable, titulo in VARIABLES.items():
        for metodo in METODOS:
            filas_v = [c for c in confiabilidad if c['variable'] == variable and c['metodo'] == metodo]
            bandas = sorted({(float(c['desde']), float(c['hasta'])) for c in filas_v})
            salida += [f'### {titulo}: {NOMBRE[metodo].lower()}', '',
                       '| Probabilidad | ' + ' | '.join(ventana(int(k)) for k in HORIZONTES) + ' |',
                       '|---|' + '---|' * len(HORIZONTES)]
            for a, b in bandas:
                celdas = []
                for k in HORIZONTES:
                    c = [c for c in filas_v if int(c['horizonte']) == k and float(c['desde']) == a]
                    celdas.append(f'{num(float(c[0]["probabilidadMedia"]), 2)} → {num(float(c[0]["frecuenciaObservada"]), 2)} '
                                  f'({c[0]["filas"]})' if c else '—')
                salida.append(f'| {num(a, 1)}–{num(b, 1)} | ' + ' | '.join(celdas) + ' |')
            salida.append('')

    salida += ['## Satélite por mes', '']
    por_satelite: dict[str, list[str]] = defaultdict(list)
    for mes, sats in modelos['satelitePorMes'].items():
        por_satelite[' y '.join(sats)].append(mes)
    for sat, lista in por_satelite.items():
        salida.append(f'- {sat}: {lista[0]} a {lista[-1]}')
    salida.append('')
    return '\n'.join(salida)


def escribir(resultados: Path) -> Path:
    destino = resultados / 'tablas.md'
    destino.write_text(tablas(resultados))
    return destino
