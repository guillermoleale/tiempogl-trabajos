"""Métodos de la etapa A, de simple a complejo. Todos se ajustan solo con datos de entrenamiento.

Variables continuas (temperatura y viento), con error medio absoluto:

- `mejor_solo`: el modelo con menor error en el entrenamiento, sin tocar.
- `promedio`: promedio simple de los modelos.
- `promedio_corregido`: promedio de los modelos, cada uno con su sesgo restado; el
  sesgo es el error medio del entrenamiento, por modelo y estación.
- `pesos_error`: promedio de los modelos corregidos, con pesos 1/EMA del entrenamiento.
- `regresion`: por estación, obs ≈ c + Σ w·modelo con w ≥ 0 (mínimos cuadrados no negativos).

Eventos (lluvia de 1 mm o más, ráfaga fuerte y tormenta en 6 h), con puntaje de Brier.
Cada modelo da una probabilidad calibrada con una regresión logística sobre su propio
pronóstico; de ahí:

- `mejor_solo`: la probabilidad calibrada del modelo con mejor Brier en el entrenamiento.
- `promedio`: promedio de las probabilidades calibradas de los modelos.
- `pesos_error`: promedio con pesos 1/Brier del entrenamiento.
- `regresion`: una regresión logística con todos los modelos, con pesos no negativos.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize, nnls

METODOS = ('mejor_solo', 'promedio', 'promedio_corregido', 'pesos_error', 'regresion')
METODOS_EVENTO = ('mejor_solo', 'promedio', 'pesos_error', 'regresion')
# De menos a más complejo: si dos métodos pasan la compuerta, queda el primero.
ORDEN = {m: i for i, m in enumerate(METODOS)}
L2 = 1e-3


def ema(prediccion: np.ndarray, obs: np.ndarray) -> float:
    return float(np.mean(np.abs(prediccion - obs)))


def brier(prob: np.ndarray, obs: np.ndarray) -> float:
    return float(np.mean((prob - obs) ** 2))


# --- Continuas ---------------------------------------------------------------------

def filas_minimas_regresion(modelos: int) -> int:
    """Filas de entrenamiento que necesita una estación para su regresión: 2 por modelo, más 2."""
    return 2 * modelos + 2


def ajustar_regresion(ent: pd.DataFrame, modelos: list[str]) -> tuple[float, np.ndarray]:
    """Constante c y pesos w ≥ 0 de obs ≈ c + Σ w·modelo, por mínimos cuadrados no negativos.

    La constante entra como dos columnas (+1 y −1) para que pueda ser negativa. La usan la
    compuerta y el ajuste semanal del modelo propio (`estudio/ajuste.py`).
    """
    x = ent[modelos].to_numpy(dtype=float)
    a = np.column_stack([np.ones(len(ent)), -np.ones(len(ent)), x])
    w, _ = nnls(a, ent['obs'].to_numpy(dtype=float))
    return float(w[0] - w[1]), w[2:]


def predecir_continua(ent: pd.DataFrame, pru: pd.DataFrame, modelos: list[str]) -> tuple[dict[str, np.ndarray], str]:
    """Predicciones de cada método sobre `pru`, y el nombre del mejor modelo solo."""
    errores = {m: ema(ent[m].to_numpy(), ent['obs'].to_numpy()) for m in modelos}
    mejor = min(errores, key=errores.get)
    f_pru = pru[modelos].to_numpy(dtype=float)
    salida = {'mejor_solo': pru[mejor].to_numpy(dtype=float), 'promedio': f_pru.mean(axis=1)}

    sesgo = (ent[modelos].sub(ent['obs'], axis=0)).groupby(ent['oaci']).mean()
    sesgo_pru = sesgo.reindex(pru['oaci']).to_numpy(dtype=float)
    sesgo_pru = np.where(np.isnan(sesgo_pru), 0.0, sesgo_pru)
    corregido = f_pru - sesgo_pru
    salida['promedio_corregido'] = corregido.mean(axis=1)

    sesgo_ent = sesgo.reindex(ent['oaci']).to_numpy(dtype=float)
    corregido_ent = ent[modelos].to_numpy(dtype=float) - sesgo_ent
    ema_corr = np.mean(np.abs(corregido_ent - ent['obs'].to_numpy()[:, None]), axis=0)
    pesos = 1 / np.maximum(ema_corr, 1e-6)
    salida['pesos_error'] = corregido @ (pesos / pesos.sum())

    regresion = np.full(len(pru), np.nan)
    for oaci, filas in pru.groupby('oaci').indices.items():
        e = ent[ent['oaci'] == oaci]
        if len(e) < filas_minimas_regresion(len(modelos)):
            continue
        constante, pesos = ajustar_regresion(e, modelos)
        regresion[filas] = constante + f_pru[filas] @ pesos
    salida['regresion'] = regresion
    return salida, mejor


# --- Eventos -----------------------------------------------------------------------

def sigmoide(z: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def ajustar_logistica(x: np.ndarray, y: np.ndarray, no_negativos: bool = False) -> np.ndarray:
    """Coeficientes [a, b1, ..., bk] de p = σ(a + x·b), con penalización L2 chica.

    Con `no_negativos`, los b quedan ≥ 0 (más pronóstico, más probabilidad).
    """
    xa = np.column_stack([np.ones(len(x)), x])

    def costo(c: np.ndarray) -> tuple[float, np.ndarray]:
        p = sigmoide(xa @ c)
        eps = 1e-9
        valor = -np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps)) + L2 * np.sum(c[1:] ** 2)
        grad = xa.T @ (p - y) / len(y)
        grad[1:] += 2 * L2 * c[1:]
        return valor, grad

    inicio = np.zeros(xa.shape[1])
    tasa = np.clip(y.mean(), 1e-3, 1 - 1e-3)
    inicio[0] = np.log(tasa / (1 - tasa))
    limites = [(None, None)] + [(0, None) if no_negativos else (None, None)] * x.shape[1]
    res = minimize(costo, inicio, jac=True, method='L-BFGS-B', bounds=limites)
    return res.x


def rasgos(tabla: pd.DataFrame, modelo: str, variable: str) -> np.ndarray:
    """Lo que entra a la logística de un modelo: lluvia y CAPE en escala logarítmica, ráfaga en km/h / 10."""
    if variable == 'lluvia6':
        return np.log1p(np.maximum(tabla[[modelo]].to_numpy(dtype=float), 0))
    if variable == 'racha6':
        return tabla[[modelo]].to_numpy(dtype=float) / 10
    if variable == 'tormenta6':
        cols = [c for c in (modelo, f'{modelo}:lluvia') if c in tabla.columns]  # sin CAPE, solo la lluvia
        return np.log1p(np.maximum(tabla[cols].to_numpy(dtype=float), 0))
    raise ValueError(variable)


def predecir_evento(ent: pd.DataFrame, pru: pd.DataFrame, modelos: list[str], variable: str,
                    y_ent: np.ndarray) -> tuple[dict[str, np.ndarray], str]:
    prob_ent, prob_pru = {}, {}
    for m in modelos:
        c = ajustar_logistica(rasgos(ent, m, variable), y_ent)
        prob_ent[m] = sigmoide(c[0] + rasgos(ent, m, variable) @ c[1:])
        prob_pru[m] = sigmoide(c[0] + rasgos(pru, m, variable) @ c[1:])
    puntajes = {m: brier(prob_ent[m], y_ent) for m in modelos}
    mejor = min(puntajes, key=puntajes.get)
    todas = np.column_stack([prob_pru[m] for m in modelos])
    pesos = np.array([1 / max(puntajes[m], 1e-6) for m in modelos])
    x_ent = np.column_stack([rasgos(ent, m, variable) for m in modelos])
    x_pru = np.column_stack([rasgos(pru, m, variable) for m in modelos])
    c = ajustar_logistica(x_ent, y_ent, no_negativos=True)
    salida = {
        'mejor_solo': prob_pru[mejor],
        'promedio': todas.mean(axis=1),
        'pesos_error': todas @ (pesos / pesos.sum()),
        'regresion': sigmoide(c[0] + x_pru @ c[1:]),
    }
    for m in modelos:
        salida[f'modelo:{m}'] = prob_pru[m]
    return salida, mejor
