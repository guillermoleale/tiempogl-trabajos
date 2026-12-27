"""Ajuste semanal del modelo propio (Fase 8, etapa C): viento a 10 m en Rosario Aero.

Corre cada semana, después de `python -m trabajos.propio bajar`:

1. Copia local de lo crudo que hace falta: los pronósticos pasados de viento de los modelos de
   entrada (los de la bajada del pasado y los que suma cada semana `trabajos.propio`) y el dato
   horario del SMN.
2. Pares de viento de las 7 estaciones, como en la etapa A.
3. Compuerta de la etapa A con los meses cerrados: en cada día de anticipación, el método de ese día
   (regresión los días 1 a 3, promedio del 4 al 7, los que eligió el estudio) tiene que ganarle al
   mejor modelo solo en todos los meses. Si un día deja de pasar, la publicación no lo muestra.
4. Compuerta de traslado (etapa D), con los mismos meses: los pesos de Rosario Aero de cada mes,
   aplicados en las otras 6 estaciones, tienen que ganarle al mejor modelo solo de esas estaciones en
   todos los meses. Solo decide qué días van al mapa: el panel de Rosario Aero sigue la compuerta del
   paso 3.
5. Ajuste con los últimos ENTRENO días: entran los modelos con dato en al menos el 90 % de las filas
   de entrenamiento de las 7 estaciones, como en la compuerta. Los pesos son los de Rosario Aero.
6. Guarda el ajuste en `tiempogl-crudo`, en `propio/viento/AAAAMMDDTHHMMZ.json`. Cada ajuste es un
   archivo nuevo: los anteriores quedan.

Cada método se guarda como constante + Σ peso·modelo, que es lo que aplica `trabajos.propio`.
"""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd

from trabajos import fuentes, propio, r2
from trabajos.verificacion import ultimo_dia_cerrado

from . import evaluar, local, metodos, pares

MODELOS = tuple(propio.MODELOS)
# El método de cada día, el que pasó la compuerta en el estudio de la etapa A.
METODO = {1: 'regresion', 2: 'regresion', 3: 'regresion', 4: 'promedio', 5: 'promedio', 6: 'promedio',
          7: 'promedio'}
ESTACION = propio.ESTACION.oaci
ENTRENO = evaluar.ENTRENO_CONTINUAS
PREFIJOS_PRONOSTICO = ('open-meteo/anteriores/', propio.PREFIJO_VIENTO)


def prefijos_locales() -> tuple[str, ...]:
    """Lo que el ajuste necesita de lo crudo: sin UKMO ni las otras variables del estudio."""
    return tuple(f'{p}{m}/' for p in PREFIJOS_PRONOSTICO for m in MODELOS) + ('smn/datohorario/',)


def pronosticos(modelo: str, oaci: str) -> pd.DataFrame:
    return pares.pronosticos(modelo, oaci, PREFIJOS_PRONOSTICO)


def pares_viento() -> pd.DataFrame:
    return pares.armar('viento', pares.observado('viento'), list(MODELOS), leer_pronosticos=pronosticos)


def fin_meses_cerrados(hasta: date) -> pd.Timestamp:
    """Primer día después del último mes cerrado: el mes de `hasta` cuenta solo si `hasta` es su último día."""
    siguiente = hasta + timedelta(days=1)
    return pd.Timestamp(siguiente.year, siguiente.month, 1)


def compuerta(tabla: pd.DataFrame) -> dict[int, dict]:
    """Resultado de la compuerta del método de cada día, con los meses de `tabla`."""
    resultado = {}
    for dia, metodo in METODO.items():
        parte = tabla[tabla['horizonte'] == dia]
        evaluados = evaluar.evaluar(parte, 'viento', dia)
        filas = evaluar.compuerta(evaluados) if len(evaluados) else pd.DataFrame()
        fila = filas[filas['metodo'] == metodo] if len(filas) else filas
        if not len(fila):
            resultado[dia] = {'pasa': False, 'meses': 0, 'ganados': 0, 'mejoraMedia': None, 'mejoraMinima': None,
                              'desde': None, 'hasta': None}
            continue
        f = fila.iloc[0]
        resultado[dia] = {
            'pasa': bool(f['pasa']), 'meses': int(f['pliegues']), 'ganados': int(f['pliegues_ganados']),
            'mejoraMedia': round(float(f['mejora_media']), 4), 'mejoraMinima': round(float(f['mejora_minima']), 4),
            'desde': str(f['desde']), 'hasta': str(f['hasta']),
        }
    return resultado


def traslado(tabla: pd.DataFrame) -> dict[int, dict]:
    """Compuerta de traslado de cada día, con los meses de `tabla`.

    En cada mes, la constante y los pesos de Rosario Aero (los de su entrenamiento, como en la compuerta)
    se aplican en las otras estaciones. Se compara el error de todas sus filas del mes con el del mejor
    modelo solo, elegido con el entrenamiento de esas mismas estaciones. Un mes sin pesos de Rosario Aero
    cuenta como perdido. Pasa el día que gana todos los meses.
    """
    resultado = {}
    for dia, metodo in METODO.items():
        mejoras: dict[str, float | None] = {}
        for p in evaluar.pliegues(tabla[tabla['horizonte'] == dia], 'viento'):
            otras = p.prueba[p.prueba['oaci'] != ESTACION]
            ent_otras = p.entreno[p.entreno['oaci'] != ESTACION]
            if not len(otras) or not len(ent_otras):
                continue
            mes = p.mes.strftime('%Y-%m')
            propias = int((p.entreno['oaci'] == ESTACION).sum())
            if metodo == 'regresion' and propias < metodos.filas_minimas_regresion(len(p.modelos)):
                mejoras[mes] = None
                continue
            constante, pesos = coeficientes(p.entreno, p.modelos, metodo, ESTACION)
            obs = otras['obs'].to_numpy(dtype=float)
            propio_mes = constante + otras[p.modelos].to_numpy(dtype=float) @ np.array([pesos[m] for m in p.modelos])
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


def coeficientes(ent: pd.DataFrame, modelos: list[str], metodo: str, oaci: str) -> tuple[float, dict[str, float]]:
    """Constante y pesos del método para una estación, con lo mismo que usa `metodos.predecir_continua`."""
    if metodo == 'promedio':
        return 0.0, {m: 1 / len(modelos) for m in modelos}
    if metodo == 'regresion':
        constante, pesos = metodos.ajustar_regresion(ent[ent['oaci'] == oaci], modelos)
        return constante, dict(zip(modelos, (float(w) for w in pesos)))
    raise ValueError(metodo)


def ajustar_dia(tabla: pd.DataFrame, dia: int, hasta: date) -> dict:
    """Modelos, constante y pesos de un día, con los ENTRENO días que terminan en `hasta`."""
    metodo = METODO[dia]
    fin = pd.Timestamp(hasta) + pd.Timedelta(days=1)
    parte = tabla[tabla['horizonte'] == dia].dropna(subset=['obs'])
    ent = parte[(parte['hora'] >= fin - pd.Timedelta(days=ENTRENO)) & (parte['hora'] < fin)]
    modelos, _ = evaluar.elegir_modelos(ent, ent, list(MODELOS), 'viento')
    ent = ent.dropna(subset=modelos)
    propias = int((ent['oaci'] == ESTACION).sum())
    if len(modelos) < 2 or propias < metodos.filas_minimas_regresion(len(modelos)):
        return {'dia': dia, 'metodo': metodo, 'modelos': modelos, 'constante': None, 'pesos': None,
                'mejorModelo': None, 'filas': propias}
    constante, pesos = coeficientes(ent, modelos, metodo, ESTACION)
    obs = ent['obs'].to_numpy(dtype=float)
    mejor = min(modelos, key=lambda m: metodos.ema(ent[m].to_numpy(dtype=float), obs))
    return {'dia': dia, 'metodo': metodo, 'modelos': modelos, 'constante': round(constante, 4),
            'pesos': {m: round(w, 6) for m, w in pesos.items()}, 'mejorModelo': mejor, 'filas': propias}


def ajustar(tabla: pd.DataFrame, ahora: datetime) -> dict:
    """El ajuste de la semana: compuerta con los meses cerrados y pesos con los últimos ENTRENO días."""
    tabla = tabla.dropna(subset=['obs'])
    hasta = min(tabla['hora'].max().date(), ultimo_dia_cerrado(ahora))
    tabla = tabla[tabla['hora'] < pd.Timestamp(hasta) + pd.Timedelta(days=1)]
    cerrados = tabla[tabla['hora'] < fin_meses_cerrados(hasta)]
    resultado = compuerta(cerrados)
    resultado_traslado = traslado(cerrados)
    dias = []
    for dia in METODO:
        ajuste = ajustar_dia(tabla, dia, hasta)
        sin_ajuste = ajuste['pesos'] is None
        pasa = resultado[dia]['pasa'] and not sin_ajuste
        if not pasa:
            ajuste = {**ajuste, 'constante': None, 'pesos': None}
        motivo = None if pasa else ('sin datos para ajustar' if sin_ajuste and resultado[dia]['pasa']
                                    else 'no le gana al mejor modelo solo en todos los meses')
        dias.append({**ajuste, 'pasa': pasa, 'motivo': motivo, 'compuerta': resultado[dia],
                     'traslado': resultado_traslado[dia]})
    return {
        'version': 1,
        'calculado': propio.iso(ahora),
        'estacion': ESTACION,
        'variable': propio.VARIABLE,
        'entrenamiento': {'desde': (hasta - timedelta(days=ENTRENO - 1)).isoformat(), 'hasta': hasta.isoformat(),
                          'dias': ENTRENO, 'estaciones': int(tabla['oaci'].nunique()),
                          'cobertura': evaluar.COBERTURA},
        'dias': dias,
    }


def guardar(cred: r2.Credenciales, datos: dict, ahora: datetime) -> str:
    clave = f'{propio.PREFIJO_AJUSTE}{ahora.astimezone(timezone.utc):%Y%m%dT%H%MZ}.json'
    r2.subir(cred, clave, json.dumps(datos, ensure_ascii=False, indent=1).encode(), 'application/json',
             'private, no-store', bucket=fuentes.R2_BUCKET_CRUDO)
    return clave


def correr(ahora: datetime | None = None) -> None:
    ahora = ahora or datetime.now(timezone.utc)
    cred = r2.Credenciales.del_entorno()
    print(f'{local.sincronizar(prefijos_locales())} archivos bajados a {local.carpeta()}', flush=True)
    tabla = pares_viento()
    print(f'pares de viento: {len(tabla)} filas, hasta {tabla["hora"].max()}', flush=True)
    datos = ajustar(tabla, ahora)
    clave = guardar(cred, datos, ahora)
    print(f'guardado {clave}: entrenamiento {datos["entrenamiento"]["desde"]} a {datos["entrenamiento"]["hasta"]}',
          flush=True)
    for d in datos['dias']:
        c = d['compuerta']
        mejora = '' if c['mejoraMedia'] is None else f', mejora media {c["mejoraMedia"]:.1%}, peor mes {c["mejoraMinima"]:.1%}'
        t = d['traslado']
        print(f'día {d["dia"]}: {d["metodo"]}, {"pasa" if d["pasa"] else "NO pasa"} '
              f'({c["ganados"]} de {c["meses"]} meses{mejora}), {len(d["modelos"])} modelos; traslado: '
              f'{"pasa" if t["pasa"] else "NO pasa"} ({t["ganados"]} de {t["meses"]} meses)', flush=True)

