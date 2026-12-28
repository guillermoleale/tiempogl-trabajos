"""Fase 9, método 3: celdas de rayos, su seguimiento y su extrapolación.

Las cuentas van en km sobre un plano centrado en Rosario Aero (equirrectangular: x hacia el
este, y hacia el norte). A 600 km del centro la escala este-oeste cambia menos del 7 %.

1. Detectar: los rayos de cada ventana de 10 min se cuentan en una grilla de CELDA_KM; las
   casillas con algún rayo se agrupan con sus 8 vecinas (`scipy.ndimage.label`). Cada grupo es
   una celda, con su centro (promedio de sus rayos), su cantidad de rayos y su área.
2. Seguir: en las últimas VENTANAS_SEGUIMIENTO ventanas antes de t0, cada celda se une a la
   celda de la ventana anterior de centro más cercano, a menos de UNION_KM. La velocidad es el
   promedio de hasta ENLACES_VELOCIDAD desplazamientos de la cadena. Una celda sin cadena toma
   la mediana de las velocidades de su ventana, o de la anterior, o 0. La tendencia es
   log(1 + rayos) − log(1 + rayos de la celda anterior).
3. Extrapolar: en t0, las celdas de la última ventana y las de la anterior que no siguieron.
   Para cada estación y cada ventana de pronóstico [a, b), la distancia de la estación al tramo
   que recorre el centro de la celda entre a y b, menos el radio de la celda (el de un círculo de
   su área). Vale la celda más cercana, con su cantidad de rayos y su tendencia; si la estación
   queda dentro de varias, la que la cubre más adentro. La distancia va de 0 a 600 km.

La predicción usa solo numpy y `scipy.ndimage`. El ajuste de la regresión va aparte.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import ndimage

from trabajos.estaciones import POR_OACI

from . import reglas

RADIO_TIERRA_KM = 6371.0
CENTRO = POR_OACI['SAAR']
COS0 = math.cos(math.radians(CENTRO.lat))
LADO = int(round(2 * reglas.RECORTE_KM / reglas.CELDA_KM))
ESTRUCTURA = np.ones((3, 3), dtype=int)

# Columnas de la tabla de celdas.
VENTANA, X, Y, RAYOS, AREA, VX, VY, TENDENCIA, SIGUE = range(9)


def a_plano(lat: np.ndarray, lon: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = RADIO_TIERRA_KM * COS0 * np.radians(np.asarray(lon) - CENTRO.lon)
    y = RADIO_TIERRA_KM * np.radians(np.asarray(lat) - CENTRO.lat)
    return x, y


def detectar(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Celdas de una ventana: filas [x, y, rayos, área en km²]."""
    if len(x) == 0:
        return np.zeros((0, 4))
    ix = np.clip(((x + reglas.RECORTE_KM) // reglas.CELDA_KM).astype(int), 0, LADO - 1)
    iy = np.clip(((y + reglas.RECORTE_KM) // reglas.CELDA_KM).astype(int), 0, LADO - 1)
    cuenta = np.zeros((LADO, LADO), dtype=int)
    np.add.at(cuenta, (iy, ix), 1)
    etiquetas, n = ndimage.label(cuenta > 0, structure=ESTRUCTURA)
    grupo = etiquetas[iy, ix] - 1
    rayos = np.bincount(grupo, minlength=n).astype(float)
    cx = np.bincount(grupo, weights=x, minlength=n) / rayos
    cy = np.bincount(grupo, weights=y, minlength=n) / rayos
    casillas = np.bincount(etiquetas.ravel(), minlength=n + 1)[1:].astype(float)
    return np.column_stack([cx, cy, rayos, casillas * reglas.CELDA_KM ** 2])


def seguir(celdas: list[np.ndarray]) -> np.ndarray:
    """Une las celdas de ventanas consecutivas y les pone velocidad (km/h) y tendencia.

    `celdas[w]` son las celdas de la ventana w (filas [x, y, rayos, área]). Devuelve una tabla
    con una fila por celda: ventana, x, y, rayos, área, vx, vy, tendencia y si alguna celda de
    la ventana siguiente la sigue (1) o no (0)."""
    horas_paso = reglas.PASO.total_seconds() / 3600
    filas = []
    previas = np.zeros((0, 4))
    previas_enlaces: list[list[tuple[float, float]]] = []
    previas_vel = np.zeros((0, 2))
    previas_idx: list[int] = []
    for w, actuales in enumerate(celdas):
        enlaces_act: list[list[tuple[float, float]]] = []
        padres = np.full(len(actuales), -1)
        if len(actuales) and len(previas):
            d = np.hypot(actuales[:, None, 0] - previas[None, :, 0], actuales[:, None, 1] - previas[None, :, 1])
            mas_cerca = d.argmin(axis=1)
            unidas = d[np.arange(len(actuales)), mas_cerca] <= reglas.UNION_KM
            padres[unidas] = mas_cerca[unidas]
        for i in range(len(actuales)):
            p = padres[i]
            if p >= 0:
                propio = ((actuales[i, 0] - previas[p, 0]) / horas_paso, (actuales[i, 1] - previas[p, 1]) / horas_paso)
                enlaces_act.append([propio, *previas_enlaces[p]][:reglas.ENLACES_VELOCIDAD])
            else:
                enlaces_act.append([])
        con = [np.mean(e, axis=0) for e in enlaces_act if e]
        if con:
            general = np.median(np.array(con), axis=0)
        elif len(previas_vel):
            general = np.median(previas_vel, axis=0)
        else:
            general = np.zeros(2)
        vel = np.array([np.mean(e, axis=0) if e else general for e in enlaces_act]).reshape(-1, 2)
        for i in range(len(actuales)):
            p = padres[i]
            anteriores = previas[p, 2] if p >= 0 else 0.0
            tendencia = math.log1p(actuales[i, 2]) - math.log1p(anteriores)
            filas.append([w, actuales[i, 0], actuales[i, 1], actuales[i, 2], actuales[i, 3],
                          vel[i, 0], vel[i, 1], tendencia, 0.0])
            if p >= 0:
                filas[previas_idx[p]][SIGUE] = 1.0
        previas_idx = list(range(len(filas) - len(actuales), len(filas)))
        previas, previas_enlaces, previas_vel = actuales, enlaces_act, vel
    return np.array(filas) if filas else np.zeros((0, 9))


VENTANAS_SEGUIMIENTO = reglas.ENLACES_VELOCIDAD + 1   # 3 desplazamientos piden 4 ventanas
PASO_H = reglas.PASO.total_seconds() / 3600


def celdas_vigentes(ventanas: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    """Celdas que valen en t0 y, para cada una, las horas entre la mitad de su ventana y t0.

    `ventanas`: lat y lon de los rayos de las últimas VENTANAS_SEGUIMIENTO ventanas antes de t0,
    de la más vieja a la más nueva, solo los que ya habían llegado. El seguimiento empieza en la
    más vieja: el cálculo de cada t0 no depende de nada anterior, igual que en la etapa B."""
    tabla = seguir([detectar(*a_plano(lat, lon)) for lat, lon in ventanas])
    n = len(ventanas)
    v = tabla[:, VENTANA]
    vale = (v == n - 1) | ((v >= n - reglas.VENTANAS_CELDAS) & (v < n - 1) & (tabla[:, SIGUE] == 0))
    tau = -((n - v[vale]) - 0.5) * PASO_H
    return tabla[vale], tau


def plano_de_estaciones(oaci: tuple[str, ...]) -> np.ndarray:
    lat = np.array([POR_OACI[o].lat for o in oaci])
    lon = np.array([POR_OACI[o].lon for o in oaci])
    return np.column_stack(a_plano(lat, lon))


def distancia_a_tramo(px: np.ndarray, py: np.ndarray, ax: np.ndarray, ay: np.ndarray,
                      bx: np.ndarray, by: np.ndarray) -> np.ndarray:
    """Distancia de los puntos p a los tramos de a a b (todo con la misma forma, o difundible)."""
    dx, dy = bx - ax, by - ay
    largo2 = dx * dx + dy * dy
    t = np.where(largo2 > 0, ((px - ax) * dx + (py - ay) * dy) / np.where(largo2 > 0, largo2, 1), 0.0)
    t = np.clip(t, 0.0, 1.0)
    return np.hypot(px - (ax + t * dx), py - (ay + t * dy))


def rasgos(celdas_t0: np.ndarray, tau_h: np.ndarray, estaciones_xy: np.ndarray,
           horizontes_h: np.ndarray) -> np.ndarray:
    """Rasgos del método 3 en t0: [estación, horizonte, (distancia, rayos, tendencia)].

    `celdas_t0`: filas de la tabla de `seguir` que valen en t0. `tau_h`: horas entre la mitad
    de la ventana de cada celda y t0 (negativo). `horizontes_h`: comienzo de cada ventana de
    pronóstico, en horas desde t0. Sin celdas: distancia máxima, 0 rayos y tendencia 0."""
    ne, nk = len(estaciones_xy), len(horizontes_h)
    salida = np.empty((ne, nk, 3))
    salida[:, :, 0] = reglas.DISTANCIA_MAXIMA_KM
    salida[:, :, 1:] = 0.0
    if not len(celdas_t0):
        return salida
    cx, cy = celdas_t0[:, X], celdas_t0[:, Y]
    vx, vy = celdas_t0[:, VX], celdas_t0[:, VY]
    radio = np.sqrt(celdas_t0[:, AREA] / math.pi)
    ventana_h = reglas.VENTANA.total_seconds() / 3600
    a = horizontes_h[None, :] - tau_h[:, None]                 # [celda, horizonte], horas desde la celda
    b = a + ventana_h
    ax, ay = cx[:, None] + vx[:, None] * a, cy[:, None] + vy[:, None] * a
    bx, by = cx[:, None] + vx[:, None] * b, cy[:, None] + vy[:, None] * b
    px = estaciones_xy[:, 0][:, None, None]
    py = estaciones_xy[:, 1][:, None, None]
    # [estación, celda, horizonte]. Vale la celda más cercana antes de recortar a 0: si la estación
    # queda dentro de varias, la que la cubre más adentro.
    d = distancia_a_tramo(px, py, ax[None], ay[None], bx[None], by[None]) - radio[None, :, None]
    mejor = d.argmin(axis=1)                                     # [estación, horizonte]
    d_mejor = np.take_along_axis(d, mejor[:, None, :], axis=1)[:, 0, :]
    salida[:, :, 0] = np.clip(d_mejor, 0.0, reglas.DISTANCIA_MAXIMA_KM)
    salida[:, :, 1] = celdas_t0[mejor, RAYOS]
    salida[:, :, 2] = celdas_t0[mejor, TENDENCIA]
    return salida
