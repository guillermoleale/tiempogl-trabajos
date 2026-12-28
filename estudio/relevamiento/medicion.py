"""Medición corregida: que la compuerta mida lo que se publicaría (punto 4.1 de la revisión del 28/12/2026).

Tres correcciones, cada una tras un parámetro de `Medicion`. Con los tres valores por defecto, los
pliegues son los mismos de la etapa A (`estudio.evaluar.pliegues`):

- `anticipacion`: 'estudio' prueba el día N con los pronósticos de `*_previous_dayN`, como la etapa A.
  'publicada' prueba el día N tal como lo cuenta la publicación: de 24·(N−1) a 24·N horas desde la
  corrida más vieja de las entradas. Open-Meteo guarda solo anticipaciones fijas de 24 h en 24 h, así que
  el día publicado se mide en sus dos bordes, siempre con el ajuste del día N, como publica
  `trabajos.propio`: el borde cercano con los pronósticos del día N−1 y el lejano con los del día N.
  El medio del día no se mide y no se interpola. El borde cercano del día 1 usa el día 0, que hay solo
  en Rosario Aero (`estudio.relevamiento.dia0`). El mejor modelo solo, que es contra quien se compara,
  se elige y se calibra con el entrenamiento de la anticipación que se prueba: es el mejor modelo a esa
  anticipación. Los modelos del método y sus pesos salen del día N.
- `estaciones`: 'juntas' entrena y mide con todas las estaciones a la vez, como la etapa A. 'solas'
  entrena, elige el mejor modelo solo y mide con cada estación por separado.
- `base`: con qué entrenamiento se elige (y en eventos se calibra) el mejor modelo solo. 'probada', el de
  la anticipación que se prueba (en el borde cercano, el día N−1); 'dia', el del día N, como los métodos.
  En la anticipación del estudio las dos son lo mismo.
- `eleccion`: 'entreno_y_prueba' elige los modelos de cada mes con su cobertura en el entrenamiento y en
  el mes de prueba, como la etapa A. 'entreno' los elige solo con el entrenamiento, como el ajuste
  semanal: una fila del mes de prueba sin un modelo elegido queda sin valor, como en la publicación, y
  sale de la comparación de todos los métodos. Un mes con observaciones que queda sin ninguna fila con
  valor cuenta como mes sin resultado, que en la compuerta es un mes perdido.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from .. import evaluar, metodos

ANTICIPACIONES = ('estudio', 'publicada')
MODOS_ESTACIONES = ('juntas', 'solas')
ELECCIONES = ('entreno_y_prueba', 'entreno')
BASES = ('probada', 'dia')
TODAS = 'todas'
BASE = 'mejor_solo'


@dataclass(frozen=True)
class Medicion:
    anticipacion: str = 'estudio'
    estaciones: str = 'juntas'
    eleccion: str = 'entreno_y_prueba'
    base: str = 'probada'

    def __post_init__(self) -> None:
        if (self.anticipacion not in ANTICIPACIONES or self.estaciones not in MODOS_ESTACIONES
                or self.eleccion not in ELECCIONES or self.base not in BASES):
            raise ValueError(self)


ETAPA_A = Medicion()
CORREGIDA = Medicion('publicada', 'solas', 'entreno')


@dataclass(frozen=True)
class Pliegue:
    mes: pd.Timestamp
    entreno: pd.DataFrame
    prueba: pd.DataFrame
    modelos: list[str]
    sin_valor: int  # filas del mes con observación que quedaron sin valor
    entreno_base: pd.DataFrame  # entrenamiento del mejor modelo solo: el de la anticipación que se prueba
    # Entrenamiento largo, para los métodos que declaran una ventana mayor: las filas del día N de los
    # `historia_dias` días antes del mes, con los mismos modelos. None si no se pidió.
    historia: pd.DataFrame | None = None
    # Entrenamiento de todas las estaciones, para los métodos que declaran un ajuste conjunto: las filas
    # del día N de la misma ventana, con los mismos modelos. None si no se pidió.
    entreno_conjunto: pd.DataFrame | None = None


# Predicciones de cada método sobre `pliegue.prueba` y el nombre del mejor modelo solo.
Predictor = Callable[[Pliegue, str], tuple[dict[str, np.ndarray], str]]


def bordes(dia: int, anticipacion: str) -> list[tuple[str, int]]:
    """De qué día de anticipación de la tabla salen los pronósticos de prueba del día `dia`."""
    if anticipacion == 'estudio':
        return [('estudio', dia)]
    return [('cercano', dia - 1), ('lejano', dia)]


def pliegues(entreno_tabla: pd.DataFrame, prueba_tabla: pd.DataFrame, variable: str,
             eleccion: str = 'entreno_y_prueba', hasta: pd.Timestamp | None = None,
             historia_dias: int | None = None, conjunto_tabla: pd.DataFrame | None = None,
             base_mejor: str = 'probada') -> list[Pliegue]:
    """Pliegues mensuales: se entrena con `entreno_tabla` y se prueba con `prueba_tabla`.

    Sigue paso a paso a `evaluar.pliegues`; con las dos tablas iguales y `eleccion` por defecto da lo
    mismo. El entrenamiento del mejor modelo solo sale de `prueba_tabla`, en la misma ventana.
    `hasta` es el primer mes que no se prueba.
    """
    entreno_tabla = entreno_tabla.dropna(subset=['obs'])
    prueba_tabla = prueba_tabla.dropna(subset=['obs'])
    misma = base_mejor == 'dia' or entreno_tabla is prueba_tabla or entreno_tabla.equals(prueba_tabla)
    if not len(entreno_tabla) or not len(prueba_tabla):
        return []
    candidatos = evaluar.modelos_de(entreno_tabla)
    continua = variable in evaluar.CONTINUAS
    inicio_datos = entreno_tabla['hora'].min()
    primero = min(inicio_datos, prueba_tabla['hora'].min())
    lista = []
    for mes in pd.date_range(primero.to_period('M').to_timestamp(), prueba_tabla['hora'].max(), freq='MS'):
        if hasta is not None and mes >= hasta:
            break
        dias = evaluar.ENTRENO_CONTINUAS if continua else evaluar.ENTRENO_EVENTOS
        desde = mes - pd.Timedelta(days=dias)
        if continua and desde < inicio_datos:
            continue
        if not continua and mes - max(desde, inicio_datos) < pd.Timedelta(days=evaluar.ENTRENO_MINIMO):
            continue
        entreno = entreno_tabla[(entreno_tabla['hora'] >= desde) & (entreno_tabla['hora'] < mes)]
        base = prueba_tabla[(prueba_tabla['hora'] >= desde) & (prueba_tabla['hora'] < mes)]
        prueba = prueba_tabla[(prueba_tabla['hora'] >= mes) & (prueba_tabla['hora'] < mes + pd.offsets.MonthBegin(1))]
        if not len(prueba):
            continue
        referencia = prueba if eleccion == 'entreno_y_prueba' else entreno
        modelos, sin_cape = evaluar.elegir_modelos(entreno, referencia, candidatos, variable)
        if len(modelos) < 2:
            continue
        entreno = entreno.drop(columns=sin_cape)
        prueba = prueba.drop(columns=[c for c in sin_cape if c in prueba])
        cols = evaluar.columnas(modelos, variable, entreno.columns)
        faltan = [c for c in cols if c not in prueba]
        if faltan:
            prueba = prueba.assign(**{c: np.nan for c in faltan})
            base = base.assign(**{c: np.nan for c in faltan})
        entreno = entreno.dropna(subset=cols).reset_index(drop=True)
        base = entreno if misma else base.drop(columns=[c for c in sin_cape if c in base]).dropna(subset=cols)
        base = base.reset_index(drop=True)
        con_obs = len(prueba)
        prueba = prueba.dropna(subset=cols)
        if continua:
            # Como en la etapa A: una estación entra al mes de prueba solo si tiene entrenamiento.
            filas = entreno['oaci'].value_counts()
            con_entreno = filas.index[filas >= metodos.filas_minimas_regresion(len(modelos))]
            prueba = prueba[prueba['oaci'].isin(con_entreno)]
        prueba = prueba.reset_index(drop=True)
        if not len(entreno) or not len(base):
            continue
        if not continua and min((t['obs'] >= evaluar.EVENTOS[variable]).sum() for t in (entreno, base)) \
                < evaluar.EVENTOS_MINIMOS:
            continue
        if not len(prueba) and eleccion != 'entreno':
            continue
        historia = None
        if historia_dias:
            historia = entreno_tabla[(entreno_tabla['hora'] >= mes - pd.Timedelta(days=historia_dias))
                                     & (entreno_tabla['hora'] < mes)]
            historia = historia.drop(columns=sin_cape).dropna(subset=cols).reset_index(drop=True)
        conjunto = None
        if conjunto_tabla is not None:
            conjunto = conjunto_tabla[(conjunto_tabla['hora'] >= desde) & (conjunto_tabla['hora'] < mes)]
            conjunto = conjunto.dropna(subset=['obs']).drop(columns=[c for c in sin_cape if c in conjunto_tabla])
            conjunto = conjunto.dropna(subset=cols).reset_index(drop=True)
        lista.append(Pliegue(mes, entreno, prueba, modelos, con_obs - len(prueba), base, historia, conjunto))
    return lista


def objetivo(tabla: pd.DataFrame, variable: str) -> np.ndarray:
    """Lo observado: el valor en temperatura y viento, 1 o 0 en eventos."""
    obs = tabla['obs'].to_numpy(dtype=float)
    return obs if variable in evaluar.CONTINUAS else (obs >= evaluar.EVENTOS[variable]).astype(float)


def mejor_solo(p: Pliegue, variable: str) -> tuple[np.ndarray, str]:
    """El mejor modelo solo, elegido (y en eventos calibrado) con `p.entreno_base`, como en `estudio.metodos`."""
    ent = p.entreno_base
    if variable in evaluar.CONTINUAS:
        errores = {m: metodos.ema(ent[m].to_numpy(), ent['obs'].to_numpy()) for m in p.modelos}
        mejor = min(errores, key=errores.get)
        return p.prueba[mejor].to_numpy(dtype=float), mejor
    y = objetivo(ent, variable)
    puntajes, prob = {}, {}
    for m in p.modelos:
        c = metodos.ajustar_logistica(metodos.rasgos(ent, m, variable), y)
        puntajes[m] = metodos.brier(metodos.sigmoide(c[0] + metodos.rasgos(ent, m, variable) @ c[1:]), y)
        prob[m] = metodos.sigmoide(c[0] + metodos.rasgos(p.prueba, m, variable) @ c[1:])
    mejor = min(puntajes, key=puntajes.get)
    return prob[mejor], mejor


def etapa_a(p: Pliegue, variable: str) -> tuple[dict[str, np.ndarray], str]:
    """Los métodos de la etapa A (`estudio.metodos`), sin cambios, y cada modelo por separado."""
    if variable in evaluar.CONTINUAS:
        pred, mejor = metodos.predecir_continua(p.entreno, p.prueba, p.modelos)
        pred.update({f'modelo:{m}': p.prueba[m].to_numpy(dtype=float) for m in p.modelos})
        return pred, mejor
    y_ent = objetivo(p.entreno, variable)
    pred, mejor = metodos.predecir_evento(p.entreno, p.prueba, p.modelos, variable, y_ent)
    pred['climatologia'] = np.full(len(p.prueba), y_ent.mean())
    return pred, mejor


def puntuar(p: Pliegue, variable: str, pred: dict[str, np.ndarray], por_estacion: bool) -> list[dict]:
    """Error de cada método en el mes: EMA en temperatura y viento, Brier en eventos.

    Con `por_estacion`, además, el de cada estación por separado. Un método con algún valor faltante en
    las filas que se miden no tiene error ese mes, como en la etapa A.
    """
    obs = objetivo(p.prueba, variable)
    continua = variable in evaluar.CONTINUAS
    grupos = [(TODAS, np.arange(len(p.prueba)))]
    if por_estacion:
        grupos += sorted(p.prueba.groupby('oaci').indices.items())
    filas = []
    for estacion, idx in grupos:
        o = obs[idx]
        for metodo, v in pred.items():
            if not len(idx):
                error = np.nan
            else:
                valores = np.asarray(v, dtype=float)[idx]
                if np.isnan(valores).any():
                    continue
                error = metodos.ema(valores, o) if continua else metodos.brier(valores, o)
            filas.append({'estacion': estacion, 'metodo': metodo, 'error': error, 'n': len(idx),
                          'eventos': None if continua else int(o.sum())})
    return filas


def medir(tabla: pd.DataFrame, variable: str, dias, medicion: Medicion, predictor: Predictor = etapa_a,
          hasta: pd.Timestamp | None = None, por_estacion: bool = False,
          historia_dias: int | None = None, conjunto: bool = False) -> pd.DataFrame:
    """Error de cada método, por día, borde, estación de entrenamiento y mes."""
    filas = []
    for dia in dias:
        entreno_tabla = tabla[tabla['horizonte'] == dia]
        for borde, horizonte in bordes(dia, medicion.anticipacion):
            prueba_tabla = tabla[tabla['horizonte'] == horizonte]
            if medicion.estaciones == 'juntas':
                grupos = [(TODAS, entreno_tabla, prueba_tabla)]
            else:
                grupos = [(o, entreno_tabla[entreno_tabla['oaci'] == o], prueba_tabla[prueba_tabla['oaci'] == o])
                          for o in sorted(prueba_tabla['oaci'].unique())]
            for entreno, ent_t, pru_t in grupos:
                for p in pliegues(ent_t, pru_t, variable, medicion.eleccion, hasta, historia_dias,
                                  entreno_tabla if conjunto else None, medicion.base):
                    if len(p.prueba):
                        pred, _ = predictor(p, variable)
                        pred[BASE], mejor = mejor_solo(p, variable)
                    else:
                        pred, mejor = {BASE: np.array([])}, None
                    for fila in puntuar(p, variable, pred, por_estacion and entreno == TODAS):
                        if entreno != TODAS:
                            fila['estacion'] = entreno  # una estación sola: todas sus filas son de ella
                        filas.append({'variable': variable, 'dia': dia, 'borde': borde, 'horizonte_prueba': horizonte,
                                      'entreno': entreno, **fila, 'mes': p.mes.strftime('%Y-%m'),
                                      'sin_valor': p.sin_valor, 'mejor_modelo': mejor,
                                      'modelos': ' '.join(p.modelos)})
    return pd.DataFrame(filas)


CLAVE = ['variable', 'dia', 'borde', 'entreno', 'estacion']


def compuerta(resultados: pd.DataFrame, metodos_orden: list[str]) -> pd.DataFrame:
    """Por día, borde, estación y método: si le gana al mejor modelo solo en todos los meses y por cuánto.

    La misma regla que `evaluar.compuerta`: un mes sin resultado del método cuenta como perdido, y uno
    en que el mejor modelo solo no tiene resultado también. La mejora media y la mínima son de los meses
    con resultado.
    """
    filas = []
    for clave, grupo in resultados.groupby(CLAVE, sort=True):
        base = grupo[grupo['metodo'] == BASE].set_index('mes')['error']
        if not len(base):
            continue
        if base.index.has_duplicates:
            raise ValueError(f'mejor modelo solo repetido en un mes: {clave}')
        for metodo in metodos_orden:
            if metodo == BASE:
                continue
            serie = grupo[grupo['metodo'] == metodo].set_index('mes')['error']
            if not serie.notna().any():
                continue  # como `evaluar.compuerta`: un método sin resultado no figura
            mejora = 1 - serie.reindex(base.index) / base
            ganados = int((mejora > 0).sum())
            filas.append({
                **dict(zip(CLAVE, clave)), 'metodo': metodo, 'meses': len(base), 'ganados': ganados,
                'pasa': ganados == len(base), 'sin_resultado': int(mejora.isna().sum()),
                'mejora_media': float(mejora.mean()) if mejora.notna().any() else np.nan,
                'mejora_minima': float(mejora.min()) if mejora.notna().any() else np.nan,
                'desde': base.index.min(), 'hasta': base.index.max(),
                'sin_valor': int(grupo[grupo['metodo'] == BASE]['sin_valor'].sum()),
                'n': int(grupo[grupo['metodo'] == BASE]['n'].sum()),
            })
    return pd.DataFrame(filas)


def compuerta_publicada(tabla: pd.DataFrame) -> pd.DataFrame:
    """Un día publicado pasa solo si pasa en todos sus bordes medidos. Una fila por día, estación y método."""
    clave = ['variable', 'dia', 'entreno', 'estacion', 'metodo']
    filas = []
    for k, grupo in tabla.groupby(clave, sort=True):
        fila = dict(zip(clave, k))
        fila['bordes'] = ' '.join(grupo['borde'])
        fila['pasa'] = bool(grupo['pasa'].all())
        fila['mejora_minima'] = float(grupo['mejora_minima'].min())
        for _, g in grupo.iterrows():
            b = g['borde']
            fila[f'meses_{b}'] = g['meses']
            fila[f'ganados_{b}'] = g['ganados']
            fila[f'mejora_media_{b}'] = g['mejora_media']
            fila[f'mejora_minima_{b}'] = g['mejora_minima']
        filas.append(fila)
    return pd.DataFrame(filas)
