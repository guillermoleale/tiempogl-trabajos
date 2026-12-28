"""Lista corta del relevamiento: los candidatos, fijados el 28/12/2026 antes de la primera prueba.

Salen del relevamiento de métodos de combinación y posproceso (`docs/relevamiento-modelos.md` del sitio).
Cada uno se compara contra el mejor modelo solo con la medición corregida (`medicion.CORREGIDA`), sobre
las mismas filas. Los parámetros quedan fijos acá: no se ajustan mirando los meses de prueba.

Temperatura y viento (error medio absoluto). Entrenamiento de 90 días, por estación, salvo que se diga:

- `sesgo_hora`: a cada modelo se le resta su sesgo del entrenamiento por estación y hora UTC; después se
  promedian con pesos iguales. Es el MOS más simple, estratificado por hora: el sesgo del viento y de la
  temperatura tiene un ciclo diario distinto por modelo (etapa A; ECMWF, memorándum técnico 928).
- `ocf`: consenso operativo al estilo OCF (Australia) y National Blend of Models (EE. UU.): el sesgo y el
  error medio absoluto de cada modelo, por estación y hora, son promedios con decaimiento exponencial
  (peso de cada día: (1 − DECAIMIENTO)^antigüedad en días); los modelos corregidos se combinan con pesos
  1/EMA², como la versión 4 del NBM.
- `regresion_hora`: la regresión con pesos no negativos de la etapa A, con una constante por hora UTC en
  lugar de una sola (EMOS+ / superensamble con el ciclo diario). Una hora sin entrenamiento toma el
  promedio de las constantes de las otras.
- `boosting`: árboles con gradiente (HistGradientBoostingRegressor de scikit-learn, pérdida de error
  absoluto), con los pronósticos de cada modelo, su promedio y la hora y el día del año en seno y coseno.
  Entrenamiento de hasta HISTORIA_BOOSTING días, por estación. Representa al aprendizaje automático, que
  en la bibliografía necesita años de datos: se prueba para medirlo, no porque se espere que pase.

Eventos (puntaje de Brier). Entrenamiento de hasta 365 días, como la etapa A:

- `promedio_recalibrado`: el promedio de las probabilidades calibradas de cada modelo, recalibrado con
  una logística sobre su logit (dos parámetros), por estación. Un promedio de probabilidades calibradas
  queda descalibrado (Ranjan y Gneiting 2010).
- `logistica_media`: una logística con pocas entradas (Hamill et al. 2004; Ebert 2001; Schmeits et al.
  2005): el promedio de los modelos (lluvia y CAPE en log(1 + x), ráfaga en km/h / 10), la fracción de
  modelos que pasan el umbral del evento (en tormenta, la de lluvia de 1 mm) y la ventana de 6 h (tres
  indicadores). Ajuste conjunto con las filas de entrenamiento de todas las estaciones, con los modelos
  de la estación medida.

Orden de más simple a más complejo, para cuando pasan varios: el de `ORDEN`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from .. import evaluar, metodos
from .medicion import Pliegue, objetivo

DECAIMIENTO = 0.05
HISTORIA_BOOSTING = 365
BOOSTING = dict(loss='absolute_error', learning_rate=0.05, max_iter=300, max_leaf_nodes=15, min_samples_leaf=50,
                l2_regularization=1.0, early_stopping=False, random_state=0)
CONTINUOS = ('sesgo_hora', 'ocf', 'regresion_hora', 'boosting')
EVENTOS = ('promedio_recalibrado', 'logistica_media')
ORDEN = ('promedio', 'promedio_corregido', 'pesos_error', 'sesgo_hora', 'ocf', 'promedio_recalibrado',
         'regresion', 'regresion_hora', 'logistica_media', 'boosting')
UMBRAL_LLUVIA = 1.0


# --- Temperatura y viento -------------------------------------------------------------

def _por_estacion_y_hora(valores: pd.Series, tabla: pd.DataFrame, pesos: np.ndarray | None,
                         destino: pd.DataFrame) -> np.ndarray:
    """Promedio (con pesos, si hay) de `valores` por estación y hora UTC, llevado a las filas de `destino`.

    Si a una estación le falta una hora, va el promedio de la estación en todas las horas.
    """
    w = np.ones(len(valores)) if pesos is None else pesos
    df = pd.DataFrame({'oaci': tabla['oaci'].to_numpy(), 'h': tabla['hora'].dt.hour.to_numpy(),
                       'wx': w * valores.to_numpy(dtype=float), 'w': w})
    por_hora = df.groupby(['oaci', 'h'])[['wx', 'w']].sum()
    por_est = df.groupby('oaci')[['wx', 'w']].sum()
    clave = pd.MultiIndex.from_arrays([destino['oaci'].to_numpy(), destino['hora'].dt.hour.to_numpy()])
    a = por_hora.reindex(clave)
    resultado = (a['wx'] / a['w']).to_numpy()
    b = por_est.reindex(destino['oaci'].to_numpy())
    respaldo = (b['wx'] / b['w']).to_numpy()
    resultado = np.where(np.isnan(resultado), respaldo, resultado)
    return np.where(np.isnan(resultado), 0.0, resultado)


def sesgo_hora(p: Pliegue) -> np.ndarray:
    ent, pru = p.entreno, p.prueba
    corregidos = [pru[m].to_numpy(dtype=float) - _por_estacion_y_hora(ent[m] - ent['obs'], ent, None, pru)
                  for m in p.modelos]
    return np.mean(corregidos, axis=0)


def _pesos_decaimiento(tabla: pd.DataFrame, mes: pd.Timestamp) -> np.ndarray:
    antiguedad = (mes - tabla['hora']).dt.total_seconds().to_numpy() / 86400
    return (1 - DECAIMIENTO) ** np.floor(antiguedad)


def ocf(p: Pliegue) -> np.ndarray:
    ent, pru = p.entreno, p.prueba
    w = _pesos_decaimiento(ent, p.mes)
    corregidos, inversos = [], []
    for m in p.modelos:
        dif = ent[m] - ent['obs']
        sesgo_ent = _por_estacion_y_hora(dif, ent, w, ent)
        sesgo_pru = _por_estacion_y_hora(dif, ent, w, pru)
        ema = _por_estacion_y_hora((dif - sesgo_ent).abs(), ent, w, pru)
        corregidos.append(pru[m].to_numpy(dtype=float) - sesgo_pru)
        inversos.append(1 / np.maximum(ema, 1e-3) ** 2)
    corregidos, inversos = np.array(corregidos), np.array(inversos)
    return (corregidos * inversos).sum(axis=0) / inversos.sum(axis=0)


def regresion_hora(p: Pliegue) -> np.ndarray:
    ent, pru = p.entreno, p.prueba
    salida = np.full(len(pru), np.nan)
    for oaci, filas in pru.groupby('oaci').indices.items():
        e = ent[ent['oaci'] == oaci]
        if len(e) < metodos.filas_minimas_regresion(len(p.modelos)):
            continue
        horas = e['hora'].dt.hour.to_numpy()
        indicadores = (horas[:, None] == np.arange(24)).astype(float)
        a = np.column_stack([indicadores, -indicadores, e[p.modelos].to_numpy(dtype=float)])
        w, _ = nnls(a, e['obs'].to_numpy(dtype=float))
        constantes = w[:24] - w[24:48]
        presentes = np.isin(np.arange(24), horas)
        constantes[~presentes] = constantes[presentes].mean()
        h_pru = pru['hora'].iloc[filas].dt.hour.to_numpy()
        salida[filas] = constantes[h_pru] + pru[p.modelos].iloc[filas].to_numpy(dtype=float) @ w[48:]
    return salida


def _rasgos_boosting(t: pd.DataFrame, modelos: list[str]) -> np.ndarray:
    x = t[modelos].to_numpy(dtype=float)
    h = t['hora'].dt.hour.to_numpy() * 2 * np.pi / 24
    d = t['hora'].dt.dayofyear.to_numpy() * 2 * np.pi / 365.25
    return np.column_stack([x, x.mean(axis=1), np.sin(h), np.cos(h), np.sin(d), np.cos(d)])


def boosting(p: Pliegue) -> np.ndarray:
    from sklearn.ensemble import HistGradientBoostingRegressor

    if p.historia is None:
        raise ValueError('boosting necesita el entrenamiento largo: medir con historia_dias=HISTORIA_BOOSTING')
    h = p.historia
    salida = np.full(len(p.prueba), np.nan)
    for oaci, filas in p.prueba.groupby('oaci').indices.items():
        e = h[h['oaci'] == oaci]
        if len(e) < 10 * BOOSTING['min_samples_leaf']:
            continue
        modelo = HistGradientBoostingRegressor(**BOOSTING).fit(_rasgos_boosting(e, p.modelos), e['obs'].to_numpy())
        salida[filas] = modelo.predict(_rasgos_boosting(p.prueba.iloc[filas], p.modelos))
    return salida


# --- Eventos ---------------------------------------------------------------------------

def _logit(prob: np.ndarray) -> np.ndarray:
    q = np.clip(prob, 1e-4, 1 - 1e-4)
    return np.log(q / (1 - q))


def promedio_recalibrado(p: Pliegue, variable: str) -> np.ndarray:
    y = objetivo(p.entreno, variable)
    prob_ent, prob_pru = [], []
    for m in p.modelos:
        c = metodos.ajustar_logistica(metodos.rasgos(p.entreno, m, variable), y)
        prob_ent.append(metodos.sigmoide(c[0] + metodos.rasgos(p.entreno, m, variable) @ c[1:]))
        prob_pru.append(metodos.sigmoide(c[0] + metodos.rasgos(p.prueba, m, variable) @ c[1:]))
    z_ent = _logit(np.mean(prob_ent, axis=0))[:, None]
    z_pru = _logit(np.mean(prob_pru, axis=0))[:, None]
    c = metodos.ajustar_logistica(z_ent, y)
    return metodos.sigmoide(c[0] + z_pru @ c[1:])


def _rasgos_media(t: pd.DataFrame, modelos: list[str], variable: str) -> np.ndarray:
    hora = t['hora'].dt.hour.to_numpy()
    ventanas = np.column_stack([hora == h for h in (6, 12, 18)]).astype(float)
    if variable == 'lluvia6':
        mm = np.maximum(t[modelos].to_numpy(dtype=float), 0)
        rasgos = [np.log1p(mm).mean(axis=1), (mm >= UMBRAL_LLUVIA).mean(axis=1)]
    elif variable == 'racha6':
        km = t[modelos].to_numpy(dtype=float)
        rasgos = [km.mean(axis=1) / 10, (km >= evaluar.EVENTOS['racha6']).mean(axis=1)]
    elif variable == 'tormenta6':
        mm = np.maximum(t[[f'{m}:lluvia' for m in modelos]].to_numpy(dtype=float), 0)
        rasgos = [np.log1p(mm).mean(axis=1), (mm >= UMBRAL_LLUVIA).mean(axis=1)]
        con_cape = [m for m in modelos if m in t.columns]
        if con_cape:
            rasgos.append(np.log1p(np.maximum(t[con_cape].to_numpy(dtype=float), 0)).mean(axis=1))
    else:
        raise ValueError(variable)
    return np.column_stack(rasgos + [ventanas])


def logistica_media(p: Pliegue, variable: str) -> np.ndarray:
    if p.entreno_conjunto is None:
        raise ValueError('logistica_media necesita el entrenamiento conjunto: medir con conjunto=True')
    ent = p.entreno_conjunto
    c = metodos.ajustar_logistica(_rasgos_media(ent, p.modelos, variable), objetivo(ent, variable))
    return metodos.sigmoide(c[0] + _rasgos_media(p.prueba, p.modelos, variable) @ c[1:])


def predictor(p: Pliegue, variable: str) -> tuple[dict[str, np.ndarray], None]:
    """Predicciones de los candidatos de la variable. El mejor modelo solo lo agrega `medicion.medir`."""
    if variable in evaluar.CONTINUAS:
        return {'sesgo_hora': sesgo_hora(p), 'ocf': ocf(p), 'regresion_hora': regresion_hora(p),
                'boosting': boosting(p)}, None
    return {'promedio_recalibrado': promedio_recalibrado(p, variable),
            'logistica_media': logistica_media(p, variable)}, None
