"""Constante y pesos por hora UTC de los métodos que puede publicar el modelo propio (Fase 8).

Cada método se guarda como valor = constante[h] + Σ pesos[m][h] · modelo m, con h la hora UTC de la hora
de validez. Es la forma que aplican `trabajos.propio` y `trabajos.propio_mapa`, y la misma que mide la
compuerta del ajuste semanal (`estudio.ajuste`): la compuerta prueba estos coeficientes, no otra cuenta.

- `promedio` y `regresion`: los de la etapa A (`estudio.metodos`). Son iguales en las 24 horas.
- `sesgo_hora`, `ocf` y `regresion_hora`: los del relevamiento (`estudio.relevamiento.candidatos`), con
  sus parámetros fijos. `sesgo_hora` y `regresion_hora` cambian la constante con la hora; `ocf`, también
  los pesos.

Se ajustan con las filas de una sola estación. Dan lo mismo que las funciones de las que salen
(`tests/test_coeficientes.py`).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from . import metodos
from .relevamiento import candidatos

HORAS = 24
METODOS = ('promedio', 'regresion', 'sesgo_hora', 'ocf', 'regresion_hora')


@dataclass(frozen=True)
class Coeficientes:
    modelos: list[str]
    constante: np.ndarray  # una por hora UTC: forma (24,)
    pesos: np.ndarray  # forma (24, modelos)

    def aplicar(self, tabla: pd.DataFrame) -> np.ndarray:
        """El método en cada fila de `tabla`, con los coeficientes de la hora UTC de la fila."""
        h = tabla['hora'].dt.hour.to_numpy()
        x = tabla[self.modelos].to_numpy(dtype=float)
        return self.constante[h] + np.einsum('ij,ij->i', x, self.pesos[h])

    def para_publicar(self) -> tuple[list[float], dict[str, list[float]]]:
        """Constante y pesos de cada hora, redondeados como se guardan en el ajuste."""
        constante = [round(float(c), 4) for c in self.constante]
        pesos = {m: [round(float(w), 6) for w in self.pesos[:, i]] for i, m in enumerate(self.modelos)}
        return constante, pesos


def _fijos(modelos: list[str], constante: float, pesos: np.ndarray) -> Coeficientes:
    return Coeficientes(list(modelos), np.full(HORAS, float(constante)), np.tile(np.asarray(pesos, float), (HORAS, 1)))


def _por_hora(valores: pd.Series, ent: pd.DataFrame, pesos: np.ndarray | None) -> np.ndarray:
    """El promedio de `valores` en cada hora UTC, con el mismo cálculo y el mismo respaldo que
    `candidatos._por_estacion_y_hora`: una hora sin filas toma el promedio de todas."""
    oaci = ent['oaci'].iloc[0]
    horas = pd.DataFrame({'oaci': [oaci] * HORAS, 'hora': pd.date_range('2000-01-01', periods=HORAS, freq='h')})
    return candidatos._por_estacion_y_hora(valores, ent, pesos, horas)


def ajustar(metodo: str, ent: pd.DataFrame, modelos: list[str], fin: pd.Timestamp) -> Coeficientes:
    """Coeficientes de `metodo` con el entrenamiento `ent`, de una sola estación y sin faltantes en `modelos`.

    `fin` es el final del entrenamiento: desde ahí se cuenta la antigüedad de cada día en `ocf`.
    """
    if ent['oaci'].nunique() > 1:
        raise ValueError('los coeficientes se ajustan con una sola estación')
    n = len(modelos)
    if metodo == 'promedio':
        return _fijos(modelos, 0.0, np.full(n, 1 / n))
    if metodo == 'regresion':
        constante, pesos = metodos.ajustar_regresion(ent, modelos)
        return _fijos(modelos, constante, pesos)
    if metodo == 'sesgo_hora':
        sesgos = np.column_stack([_por_hora(ent[m] - ent['obs'], ent, None) for m in modelos])
        return Coeficientes(list(modelos), -sesgos.mean(axis=1), np.full((HORAS, n), 1 / n))
    if metodo == 'ocf':
        w = candidatos._pesos_decaimiento(ent, fin)
        sesgos, inversos = [], []
        for m in modelos:
            dif = ent[m] - ent['obs']
            sesgo_ent = candidatos._por_estacion_y_hora(dif, ent, w, ent)
            sesgos.append(_por_hora(dif, ent, w))
            ema = _por_hora((dif - sesgo_ent).abs(), ent, w)
            inversos.append(1 / np.maximum(ema, 1e-3) ** 2)
        sesgos, inversos = np.column_stack(sesgos), np.column_stack(inversos)
        pesos = inversos / inversos.sum(axis=1, keepdims=True)
        return Coeficientes(list(modelos), -(pesos * sesgos).sum(axis=1), pesos)
    if metodo == 'regresion_hora':
        # Como `candidatos.regresion_hora`: una constante por hora (dos columnas, para que pueda ser
        # negativa) y pesos no negativos. Una hora sin entrenamiento toma el promedio de las demás.
        horas = ent['hora'].dt.hour.to_numpy()
        indicadores = (horas[:, None] == np.arange(HORAS)).astype(float)
        a = np.column_stack([indicadores, -indicadores, ent[modelos].to_numpy(dtype=float)])
        w, _ = nnls(a, ent['obs'].to_numpy(dtype=float))
        constantes = w[:HORAS] - w[HORAS:2 * HORAS]
        presentes = np.isin(np.arange(HORAS), horas)
        constantes[~presentes] = constantes[presentes].mean()
        return Coeficientes(list(modelos), constantes, np.tile(w[2 * HORAS:], (HORAS, 1)))
    raise ValueError(metodo)
