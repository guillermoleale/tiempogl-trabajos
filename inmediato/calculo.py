"""Fase 9: el cálculo de los métodos 2 y 3 en una hora de las observaciones t0.

Es un solo camino: el estudio arma cada fila con estas funciones, y el trabajo de la etapa B
tiene que llamar a las mismas, con los rayos recortados a RECORTE_KM de Rosario Aero (punto 4.1
de `docs/revision-2026-12-28.md` del sitio). Recibe lo que se veía en t0 y devuelve los rasgos
que entran a la regresión logística de cada estación y cada horizonte.

- `ventanas`: los rayos de las últimas VENTANAS_ENTRADA ventanas de 10 min antes de t0, de la
  más vieja a la más nueva, como latitud y longitud.
- `partes`: horas (segundos) y si traen precipitación de los METAR que ya se podían leer en t0.
"""

from __future__ import annotations

import numpy as np

from trabajos.estaciones import POR_OACI

from . import celdas, glm, reglas

VENTANAS_ENTRADA = int(reglas.VENTANA / reglas.PASO)   # la última hora
assert VENTANAS_ENTRADA >= celdas.VENTANAS_SEGUIMIENTO
HORIZONTES_H = np.array([float(k) for k in reglas.HORIZONTES])
METAR_VIGENTE_S = int(reglas.METAR_VIGENTE.total_seconds())


def distancia_minima(ventanas: list[tuple[np.ndarray, np.ndarray]], oaci: tuple[str, ...]) -> np.ndarray:
    """[estación] distancia al rayo más cercano de la última hora, hasta DISTANCIA_MAXIMA_KM."""
    lat = np.concatenate([v[0] for v in ventanas]).astype(np.float64)
    lon = np.concatenate([v[1] for v in ventanas]).astype(np.float64)
    salida = np.full(len(oaci), reglas.DISTANCIA_MAXIMA_KM)
    if len(lat):
        for s, o in enumerate(oaci):
            e = POR_OACI[o]
            salida[s] = min(float(glm.distancia_km(lat, lon, e.lat, e.lon).min()), reglas.DISTANCIA_MAXIMA_KM)
    return salida


def rasgos_de_rayos(ventanas: list[tuple[np.ndarray, np.ndarray]], oaci: tuple[str, ...]) -> dict[str, np.ndarray]:
    """Rasgos de los métodos 2 (`distancia`) y 3 (`celdas`): [estación, horizonte, rasgo].

    - distancia: log(1 + km al rayo más cercano de la última hora), igual en todos los horizontes.
    - celdas: log(1 + km a la celda movida), log(1 + rayos de esa celda) y su tendencia."""
    if len(ventanas) != VENTANAS_ENTRADA:
        raise ValueError(f'Hacen falta {VENTANAS_ENTRADA} ventanas, llegaron {len(ventanas)}')
    nk = len(HORIZONTES_H)
    d = distancia_minima(ventanas, oaci)
    distancia = np.repeat(np.log1p(d)[:, None, None], nk, axis=1)
    tabla, tau = celdas.celdas_vigentes(ventanas[-celdas.VENTANAS_SEGUIMIENTO:])
    m3 = celdas.rasgos(tabla, tau, celdas.plano_de_estaciones(oaci), HORIZONTES_H)
    celda = np.stack([np.log1p(m3[..., 0]), np.log1p(m3[..., 1]), m3[..., 2]], axis=-1)
    return {'distancia': distancia, 'celdas': celda}


def ultimo_parte(hora: np.ndarray, precipitacion: np.ndarray, t0: int) -> float:
    """1 si el último parte anterior a t0 trae precipitación y no es más viejo que METAR_VIGENTE."""
    j = int(np.searchsorted(hora, t0, side='left')) - 1
    if j < 0 or t0 - int(hora[j]) > METAR_VIGENTE_S:
        return 0.0
    return float(bool(precipitacion[j]))


def rasgos_de_lluvia(de_rayos: dict[str, np.ndarray], parte: float) -> dict[str, np.ndarray]:
    """En la lluvia, cada método suma si el último parte trae precipitación (PLAN.md, método 2)."""
    salida = {}
    for nombre, x in de_rayos.items():
        extra = np.full(x.shape[:-1] + (1,), parte)
        salida[nombre] = np.concatenate([x, extra], axis=-1)
    return salida
