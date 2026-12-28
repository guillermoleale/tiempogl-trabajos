"""Ajuste semanal del modelo propio (Fase 8, etapa C): viento a 10 m en Rosario Aero.

Corre cada semana, después de `python -m trabajos.propio bajar`:

1. Copia local de lo crudo que hace falta: los pronósticos pasados de viento de los modelos de
   entrada (los de la bajada del pasado y los que suma cada semana `trabajos.propio`), el día 0 de
   Rosario Aero y el dato horario del SMN.
2. Pares de viento de las 7 estaciones (días 1 a 7), como en la etapa A, y los del día 0 de Rosario Aero.
3. Compuerta con los meses cerrados, medida como se publica (desde el 28/12/2026; ver
   `docs/relevamiento-modelos.md` del sitio). Se mide en Rosario Aero sola, con los modelos elegidos solo
   con su entrenamiento, y en los dos bordes de cada día publicado: el comienzo, con los pronósticos del
   día N−1, y el final, con los del día N (`estudio.relevamiento.medicion.CORREGIDA`). En cada día se
   prueban el método de la etapa A (regresión los días 1 a 3, promedio del 4 al 7) y los tres por hora
   del relevamiento (`sesgo_hora`, `ocf` y `regresion_hora`). Un método pasa si los dos bordes tienen los
   mismos meses y le gana al mejor modelo solo en todos, en los dos. Si pasan varios, queda el más simple
   (`candidatos.ORDEN`). Si no pasa ninguno, el día no se publica.
4. Compuerta de traslado (etapa D), con los mismos meses y la medición de antes: los coeficientes de
   Rosario Aero del método de cada día, aplicados en las otras 6 estaciones, tienen que ganarle al mejor
   modelo solo de esas estaciones en todos los meses. Solo decide qué días van al mapa: el panel de
   Rosario Aero sigue la compuerta del paso 3.
5. Ajuste del método de cada día con los últimos ENTRENO días de Rosario Aero: entran los modelos con
   dato en al menos el 90 % de esas filas, como en la compuerta.
6. Guarda el ajuste en `tiempogl-crudo`, en `propio/viento/AAAAMMDDTHHMMZ.json`. Cada ajuste es un
   archivo nuevo: los anteriores quedan.

Cada método se guarda como constante + Σ peso·modelo, con una constante y un peso por hora UTC
(`estudio.coeficientes`): es lo que aplican `trabajos.propio` y `trabajos.propio_mapa`, y lo que mide la
compuerta. En la compuerta de cada día, cada número es el del peor de los dos bordes; el detalle de cada
borde y de cada método probado va al lado.
"""

from __future__ import annotations

import json
import math
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd

from trabajos import fuentes, propio, r2
from trabajos.verificacion import ultimo_dia_cerrado

from . import coeficientes, evaluar, local, metodos, pares
from .relevamiento import candidatos, medicion, pares0

VERSION = 2
MODELOS = tuple(propio.MODELOS)
# El método de cada día en la etapa A: el que se publicó hasta el 28/12/2026.
METODO_ETAPA_A = {1: 'regresion', 2: 'regresion', 3: 'regresion', 4: 'promedio', 5: 'promedio', 6: 'promedio',
                  7: 'promedio'}
POR_HORA = ('sesgo_hora', 'ocf', 'regresion_hora')
DIAS = tuple(METODO_ETAPA_A)
ESTACION = propio.ESTACION.oaci
ENTRENO = evaluar.ENTRENO_CONTINUAS
MEDICION = medicion.CORREGIDA
BORDES = ('cercano', 'lejano')
PREFIJOS_PRONOSTICO = ('open-meteo/anteriores/', propio.PREFIJO_VIENTO)
NO_PASA = 'ningún método le gana al mejor modelo solo en todos los meses, al comienzo y al final del día'
SIN_DATOS = 'sin datos para ajustar'


def metodos_del_dia(dia: int) -> list[str]:
    """Los métodos que se prueban en un día, de más simple a más complejo."""
    return sorted({METODO_ETAPA_A[dia], *POR_HORA}, key=candidatos.ORDEN.index)


def prefijos_locales() -> tuple[str, ...]:
    """Lo que el ajuste necesita de lo crudo: sin UKMO ni las otras variables del estudio."""
    return (tuple(f'{p}{m}/' for p in PREFIJOS_PRONOSTICO for m in MODELOS)
            + (f'{propio.PREFIJO_DIA0}{ESTACION}/', 'smn/datohorario/'))


def pronosticos(modelo: str, oaci: str) -> pd.DataFrame:
    return pares.pronosticos(modelo, oaci, PREFIJOS_PRONOSTICO)


def pares_viento() -> pd.DataFrame:
    """Pares de viento de las 7 estaciones (días 1 a 7) y del día 0 de Rosario Aero."""
    observado = pares.observado('viento')
    tabla = pares.armar('viento', observado, list(MODELOS), leer_pronosticos=pronosticos)
    cero = pares0.armar('viento', observado, list(MODELOS), ESTACION)
    return pd.concat([tabla, cero], ignore_index=True)


def fin_meses_cerrados(hasta: date) -> pd.Timestamp:
    """Primer día después del último mes cerrado: el mes de `hasta` cuenta solo si `hasta` es su último día."""
    siguiente = hasta + timedelta(days=1)
    return pd.Timestamp(siguiente.year, siguiente.month, 1)


def _numero(x) -> float | None:
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), 4)


def _predictor(probados: list[str]):
    """Predicciones de cada método con los coeficientes que se publicarían, ajustados en el pliegue."""
    def predecir(p: medicion.Pliegue, variable: str) -> tuple[dict[str, np.ndarray], None]:
        return {m: coeficientes.ajustar(m, p.entreno, p.modelos, p.mes).aplicar(p.prueba) for m in probados}, None
    return predecir


def _peor_borde(bordes: dict[str, dict]) -> dict:
    """En cada número, el peor de los bordes medidos."""
    if not bordes:
        return {'meses': 0, 'ganados': 0, 'mejoraMedia': None, 'mejoraMinima': None, 'desde': None, 'hasta': None}
    b = list(bordes.values())

    def peor(clave: str) -> float | None:
        valores = [x[clave] for x in b if x[clave] is not None]
        return min(valores) if valores else None

    return {'meses': max(x['meses'] for x in b), 'ganados': min(x['ganados'] for x in b),
            'mejoraMedia': peor('mejoraMedia'), 'mejoraMinima': peor('mejoraMinima'),
            'desde': min(x['desde'] for x in b), 'hasta': max(x['hasta'] for x in b)}


def compuerta_dia(tabla: pd.DataFrame, dia: int, hasta: pd.Timestamp) -> tuple[dict, list[dict]]:
    """La compuerta de un día en Rosario Aero: el método elegido y el resultado de cada método probado.

    `tabla` tiene solo filas de Rosario Aero, con los días 0 a 7. `hasta` es el primer mes que no se prueba.
    """
    probados = metodos_del_dia(dia)
    resultados = medicion.medir(tabla, 'viento', [dia], MEDICION, predictor=_predictor(probados), hasta=hasta)
    comp = medicion.compuerta(resultados, probados) if len(resultados) else pd.DataFrame(columns=['metodo'])
    meses = {}
    if len(resultados):
        base = resultados[resultados['metodo'] == medicion.BASE]
        meses = {b: set(base.loc[base['borde'] == b, 'mes']) for b in BORDES}
    lista = []
    for metodo in probados:
        filas = comp[comp['metodo'] == metodo]
        bordes = {f['borde']: {'pasa': bool(f['pasa']), 'meses': int(f['meses']), 'ganados': int(f['ganados']),
                               'mejoraMedia': _numero(f['mejora_media']), 'mejoraMinima': _numero(f['mejora_minima']),
                               'desde': str(f['desde']), 'hasta': str(f['hasta'])}
                  for _, f in filas.iterrows()}
        completos = set(bordes) == set(BORDES) and meses.get('cercano') == meses.get('lejano')
        pasa = completos and all(b['pasa'] for b in bordes.values())
        lista.append({'metodo': metodo, 'pasa': bool(pasa), **_peor_borde(bordes), 'bordes': bordes})
    elegido = next((r for r in lista if r['pasa']), None)
    if elegido is None:
        elegido = next(r for r in lista if r['metodo'] == METODO_ETAPA_A[dia])
    return elegido, lista


def traslado(tabla: pd.DataFrame, metodo_de: dict[int, str]) -> dict[int, dict]:
    """Compuerta de traslado de cada día, con el método de ese día y los meses de `tabla`.

    En cada mes, los coeficientes de Rosario Aero (los de su entrenamiento, como en la compuerta) se
    aplican en las otras estaciones. Se compara el error de todas sus filas del mes con el del mejor
    modelo solo, elegido con el entrenamiento de esas mismas estaciones. Un mes sin coeficientes de
    Rosario Aero cuenta como perdido. Pasa el día que gana todos los meses.
    """
    resultado = {}
    for dia, metodo in metodo_de.items():
        mejoras: dict[str, float | None] = {}
        for p in evaluar.pliegues(tabla[tabla['horizonte'] == dia], 'viento'):
            otras = p.prueba[p.prueba['oaci'] != ESTACION]
            ent_otras = p.entreno[p.entreno['oaci'] != ESTACION]
            if not len(otras) or not len(ent_otras):
                continue
            mes = p.mes.strftime('%Y-%m')
            propias = p.entreno[p.entreno['oaci'] == ESTACION].reset_index(drop=True)
            if metodo != 'promedio' and len(propias) < metodos.filas_minimas_regresion(len(p.modelos)):
                mejoras[mes] = None
                continue
            propio_mes = coeficientes.ajustar(metodo, propias, p.modelos, p.mes).aplicar(otras)
            obs = otras['obs'].to_numpy(dtype=float)
            obs_ent = ent_otras['obs'].to_numpy(dtype=float)
            mejor = min(p.modelos, key=lambda m: metodos.ema(ent_otras[m].to_numpy(dtype=float), obs_ent))
            mejoras[mes] = 1 - metodos.ema(propio_mes, obs) / metodos.ema(otras[mejor].to_numpy(dtype=float), obs)
        validas = [m for m in mejoras.values() if m is not None]
        resultado[dia] = {
            'pasa': bool(mejoras) and all(m is not None and m > 0 for m in mejoras.values()),
            'meses': len(mejoras), 'ganados': sum(m > 0 for m in validas),
            'mejoraMedia': round(float(np.mean(validas)), 4) if validas else None,
            'mejoraMinima': round(float(np.min(validas)), 4) if validas else None,
            'desde': min(mejoras) if mejoras else None, 'hasta': max(mejoras) if mejoras else None,
            'estaciones': sorted(set(tabla['oaci']) - {ESTACION}),
        }
    return resultado


def ajustar_dia(tabla: pd.DataFrame, dia: int, metodo: str, hasta: date) -> dict:
    """Modelos y coeficientes de un día, con los ENTRENO días de Rosario Aero que terminan en `hasta`."""
    fin = pd.Timestamp(hasta) + pd.Timedelta(days=1)
    parte = tabla[(tabla['horizonte'] == dia) & (tabla['oaci'] == ESTACION)].dropna(subset=['obs'])
    ent = parte[(parte['hora'] >= fin - pd.Timedelta(days=ENTRENO)) & (parte['hora'] < fin)]
    modelos, _ = evaluar.elegir_modelos(ent, ent, list(MODELOS), 'viento')
    ent = ent.dropna(subset=modelos).reset_index(drop=True)
    if len(modelos) < 2 or len(ent) < metodos.filas_minimas_regresion(len(modelos)):
        return {'dia': dia, 'metodo': metodo, 'modelos': modelos, 'constante': None, 'pesos': None,
                'mejorModelo': None, 'filas': len(ent)}
    constante, pesos = coeficientes.ajustar(metodo, ent, modelos, fin).para_publicar()
    obs = ent['obs'].to_numpy(dtype=float)
    mejor = min(modelos, key=lambda m: metodos.ema(ent[m].to_numpy(dtype=float), obs))
    return {'dia': dia, 'metodo': metodo, 'modelos': modelos, 'constante': constante, 'pesos': pesos,
            'mejorModelo': mejor, 'filas': len(ent)}


def ajustar(tabla: pd.DataFrame, ahora: datetime) -> dict:
    """El ajuste de la semana: compuerta con los meses cerrados y coeficientes con los últimos ENTRENO días.

    `tabla` tiene los pares de las 7 estaciones (días 1 a 7) y los del día 0 de Rosario Aero.
    """
    tabla = tabla.dropna(subset=['obs'])
    hasta = min(tabla['hora'].max().date(), ultimo_dia_cerrado(ahora))
    tabla = tabla[tabla['hora'] < pd.Timestamp(hasta) + pd.Timedelta(days=1)]
    fin_meses = fin_meses_cerrados(hasta)
    cerrados = tabla[tabla['hora'] < fin_meses]
    saar = cerrados[cerrados['oaci'] == ESTACION]
    compuertas = {dia: compuerta_dia(saar, dia, fin_meses) for dia in DIAS}
    metodo_de = {dia: compuertas[dia][0]['metodo'] for dia in DIAS}
    resultado_traslado = traslado(cerrados[cerrados['horizonte'] >= 1], metodo_de)
    dias = []
    for dia in DIAS:
        elegido, probados = compuertas[dia]
        ajuste = ajustar_dia(tabla, dia, elegido['metodo'], hasta)
        sin_ajuste = ajuste['pesos'] is None
        pasa = elegido['pasa'] and not sin_ajuste
        if not pasa:
            ajuste = {**ajuste, 'constante': None, 'pesos': None}
        motivo = None if pasa else (SIN_DATOS if sin_ajuste and elegido['pasa'] else NO_PASA)
        dias.append({**ajuste, 'pasa': pasa, 'motivo': motivo,
                     'compuerta': {k: v for k, v in elegido.items() if k != 'metodo'},
                     'probados': probados, 'traslado': resultado_traslado[dia]})
    return {
        'version': VERSION,
        'calculado': propio.iso(ahora),
        'estacion': ESTACION,
        'variable': propio.VARIABLE,
        'entrenamiento': {'desde': (hasta - timedelta(days=ENTRENO - 1)).isoformat(), 'hasta': hasta.isoformat(),
                          'dias': ENTRENO, 'estaciones': 1, 'cobertura': evaluar.COBERTURA},
        'dias': dias,
    }


def guardar(cred: r2.Credenciales, datos: dict, ahora: datetime) -> str:
    clave = f'{propio.PREFIJO_AJUSTE}{ahora.astimezone(timezone.utc):%Y%m%dT%H%MZ}.json'
    r2.subir(cred, clave, json.dumps(datos, ensure_ascii=False, indent=1).encode(), 'application/json',
             'private, no-store', bucket=fuentes.R2_BUCKET_CRUDO)
    return clave


def _texto_compuerta(c: dict) -> str:
    bordes = ', '.join(f'{b} {x["ganados"]} de {x["meses"]}' for b, x in c['bordes'].items()) or 'sin meses'
    peor = '' if c['mejoraMinima'] is None else f', peor mes {c["mejoraMinima"]:.1%}'
    return f'{bordes}{peor}'


def correr(ahora: datetime | None = None) -> None:
    ahora = ahora or datetime.now(timezone.utc)
    cred = r2.Credenciales.del_entorno()
    print(f'{local.sincronizar(prefijos_locales())} archivos bajados a {local.carpeta()}', flush=True)
    tabla = pares_viento()
    print(f'pares de viento: {len(tabla)} filas, hasta {tabla["hora"].max()}; día 0 de {ESTACION}: '
          f'{int((tabla["horizonte"] == 0).sum())} filas', flush=True)
    datos = ajustar(tabla, ahora)
    clave = guardar(cred, datos, ahora)
    print(f'guardado {clave}: entrenamiento {datos["entrenamiento"]["desde"]} a {datos["entrenamiento"]["hasta"]}',
          flush=True)
    for d in datos['dias']:
        t = d['traslado']
        print(f'día {d["dia"]}: {d["metodo"]}, {"pasa" if d["pasa"] else "NO pasa"} '
              f'({_texto_compuerta(d["compuerta"])}), {len(d["modelos"])} modelos; traslado: '
              f'{"pasa" if t["pasa"] else "NO pasa"} ({t["ganados"]} de {t["meses"]} meses)', flush=True)
        for r in d['probados']:
            print(f'    {r["metodo"]}: {"pasa" if r["pasa"] else "no pasa"} ({_texto_compuerta(r)})', flush=True)
