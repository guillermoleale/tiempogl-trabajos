"""Fase 9, etapa A: las filas del estudio.

Una fila es una variable, una estación, un horizonte k y una hora de las observaciones t0, al
final de cada ventana de 10 min. La ventana pronosticada es [t0 + k h, t0 + (k + 1) h). Cada
fila trae lo observado en esa ventana y lo que cada método y cada referencia sabían en t0:

- Lo observado: en los rayos, si hubo un rayo a menos de RADIO_EVENTO_KM en un archivo que
  empieza en la ventana, con todos los archivos; la ventana cuenta como observada si están sus
  ARCHIVOS_POR_HORA archivos. En la lluvia, si algún parte de la ventana trae precipitación;
  cuenta como observada si hay algún parte.
- Persistencia, la primera referencia: con todo lo observado antes de t0, sin demoras.
- Métodos 2 y 3: con `inmediato.calculo`, solo con lo que ya había llegado (demora más
  larga): un archivo del GLM, si llegó antes de t0 + ESPERA_GLM; un METAR, si su hora más la
  demora más larga medida no pasa de t0.
- Modelos de las fuentes, la segunda referencia: la corrida más nueva publicada a la hora
  t0 + límite de antigüedad, con la demora más corta medida hoy para la hora de esa corrida.
"""

from __future__ import annotations

import json
import multiprocessing
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import calculo, datos, reglas

HORA_S = datos.HORA_S
VPH = datos.VENTANAS_POR_HORA
HORIZONTES = np.array(list(reglas.HORIZONTES))
PROCESOS = 10


@dataclass
class Fijado:
    """Lo que sale de medir las demoras, fijado antes de la compuerta (`fijado.json`)."""
    limite_s: int                     # límite de antigüedad
    demora_ecmwf_s: dict[int, int]    # hora de la corrida → demora más corta
    demora_wrf_s: dict[int, int]
    demora_metar_s: int               # demora más larga del METAR en el IEM
    archivos_por_hora: int            # archivos del GLM para que una hora cuente como observada


def leer_fijado(ruta: Path) -> Fijado:
    d = json.loads(ruta.read_text())
    return Fijado(
        limite_s=int(d['limiteDeAntiguedadMin']) * 60,
        demora_ecmwf_s={int(h): int(round(m * 60)) for h, m in d['demoraMasCortaMin']['ecmwf_ifs'].items()},
        demora_wrf_s={int(h): int(round(m * 60)) for h, m in d['demoraMasCortaMin']['wrf_smn'].items()},
        demora_metar_s=int(round(d['demoraMasLargaMin']['metar'] * 60)),
        archivos_por_hora=int(d['archivosPorHora']),
    )


@dataclass
class Tabla:
    variable: str
    oaci: tuple[str, ...]
    t0: np.ndarray                 # [fila] segundos
    obs: np.ndarray                # [estación, k, fila] 1, 0, o −1 si no se observó
    persistencia: np.ndarray       # [estación, fila] 0 o 1
    rasgos: dict[str, np.ndarray]  # nombre → [estación, k, fila, rasgo], NaN si falta
    corrida_anterior: dict[str, np.ndarray]  # modelo → [fila] si usó una corrida más vieja que la esperada


# --- Rayos -------------------------------------------------------------------------

def sumas_por_hora(serie: np.ndarray, desde: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Suma de `serie[..., a:a+6]` para cada a de `desde`, y si la hora entra entera en la serie."""
    n = serie.shape[-1]
    acumulada = np.concatenate([np.zeros(serie.shape[:-1] + (1,), dtype=np.int64),
                                np.cumsum(serie, axis=-1, dtype=np.int64)], axis=-1)
    entra = (desde >= 0) & (desde + VPH <= n)
    a = np.clip(desde, 0, n)
    b = np.clip(desde + VPH, 0, n)
    return acumulada[..., b] - acumulada[..., a], entra


def observado_rayos(r: datos.Rayos, i: np.ndarray, archivos_por_hora: int) -> np.ndarray:
    """[estación, k, fila]: 1 si hubo rayo cerca en la ventana k, 0 si no, −1 si faltan archivos."""
    ne = r.cerca.shape[0]
    salida = np.full((ne, len(HORIZONTES), len(i)), -1, dtype=np.int8)
    for k in HORIZONTES:
        desde = i + VPH * k
        archivos, entra = sumas_por_hora(r.archivos, desde)
        completa = entra & (archivos >= archivos_por_hora)
        rayos_cerca, _ = sumas_por_hora(r.cerca, desde)
        salida[:, k, :] = np.where(completa[None, :], (rayos_cerca > 0).astype(np.int8), -1)
    return salida


def persistencia_rayos(r: datos.Rayos, i: np.ndarray) -> np.ndarray:
    rayos_cerca, _ = sumas_por_hora(r.cerca, i - VPH)
    return (rayos_cerca > 0).astype(np.float64)


_RAYOS: datos.Rayos | None = None


def rasgos_en(r: datos.Rayos, i: int) -> dict[str, np.ndarray]:
    """Rasgos de los métodos 2 y 3 en t0 = índice `i`, con lo que se veía en ese momento."""
    return calculo.rasgos_de_rayos(datos.rayos_vistos(r, i, calculo.VENTANAS_ENTRADA), datos.OACI)


def _rasgos_de_tramo(tramo: np.ndarray) -> dict[str, np.ndarray]:
    partes = [rasgos_en(_RAYOS, int(i)) for i in tramo]
    return {n: np.stack([p[n] for p in partes], axis=2) for n in partes[0]}


def rasgos_de_rayos(r: datos.Rayos, i: np.ndarray) -> dict[str, np.ndarray]:
    """{método: [estación, k, fila, rasgo]}, en paralelo por tramos de filas."""
    global _RAYOS
    _RAYOS = r
    tramos = np.array_split(i, max(1, len(i) // 2000))
    with multiprocessing.get_context('fork').Pool(PROCESOS) as grupo:
        partes = grupo.map(_rasgos_de_tramo, tramos)
    return {n: np.concatenate([p[n] for p in partes], axis=2) for n in partes[0]}


# --- Modelos -----------------------------------------------------------------------

def corrida_vista(corridas: np.ndarray, demora_s: dict[int, int], hasta_s: np.ndarray) -> np.ndarray:
    """Índice de la corrida más nueva ya publicada en cada `hasta_s` (−1 si ninguna).

    `corridas` va ordenada. Una corrida se publica a su hora más la demora de la hora de corrida."""
    if not len(corridas):
        return np.full(len(hasta_s), -1)
    horas = (corridas // HORA_S) % 24
    publicada = corridas + np.array([demora_s[int(h)] for h in horas], dtype=np.int64)
    orden = np.argsort(publicada, kind='stable')
    mejor = np.maximum.accumulate(orden)   # entre las ya publicadas, la de índice mayor: la más nueva
    k = np.searchsorted(publicada[orden], hasta_s, side='right') - 1
    return np.where(k >= 0, mejor[np.clip(k, 0, None)], -1)


def pronostico_de_ventana(c: datos.Corridas, cual: np.ndarray, t0: np.ndarray,
                          k: int) -> tuple[np.ndarray, np.ndarray | None]:
    """Lluvia de la ventana [t0 + k h, t0 + (k + 1) h) y CAPE máximo de sus horas, [estación, fila].

    La lluvia pondera cada hora del modelo por la parte que cae en la ventana. El CAPE es el
    máximo de los instantes horarios desde la hora en punto anterior al comienzo hasta la
    posterior al fin. NaN si a la corrida le falta alguno."""
    ne, largo = c.lluvia.shape[1], c.lluvia.shape[2]
    lluvia = np.full((ne, len(t0)), np.nan)
    cape = np.full((ne, len(t0)), np.nan) if c.cape is not None else None
    ok = cual >= 0
    r = cual[ok]
    x = (t0[ok] + k * HORA_S - c.corrida[r]) / HORA_S
    base = np.floor(x).astype(np.int64)
    f = x - base

    def tomar(serie: np.ndarray, j: np.ndarray) -> np.ndarray:
        dentro = (j >= 0) & (j < largo)
        v = np.full((ne, len(j)), np.nan)
        v[:, dentro] = serie[r[dentro], :, j[dentro]].T
        return v

    a, b = tomar(c.lluvia, base + 1), tomar(c.lluvia, base + 2)
    lluvia[:, ok] = np.where(f[None, :] > 0, (1 - f)[None, :] * a + f[None, :] * b, a)
    if cape is not None:
        primero, segundo, tercero = tomar(c.cape, base), tomar(c.cape, base + 1), tomar(c.cape, base + 2)
        hace_falta = np.broadcast_to((f > 0)[None, :], tercero.shape)
        falta = np.isnan(primero) | np.isnan(segundo) | (hace_falta & np.isnan(tercero))
        maximo = np.maximum(primero, segundo)
        maximo = np.where(hace_falta, np.maximum(maximo, tercero), maximo)
        cape[:, ok] = np.where(falta, np.nan, maximo)
    return lluvia, cape


def rasgos_modelo(c: datos.Corridas, demora_s: dict[int, int], limite_s: int, t0: np.ndarray,
                  con_cape: bool) -> tuple[np.ndarray, np.ndarray]:
    """[estación, k, fila, rasgo]: log(1 + lluvia) y, si va, log(1 + CAPE); NaN si falta. Y, por
    fila, si la corrida usada es más vieja que la esperada, porque la esperada no estaba."""
    cual = corrida_vista(c.corrida, demora_s, t0 + limite_s)
    pedidas = np.union1d(c.corrida, c.faltan)
    esperada = corrida_vista(pedidas, demora_s, t0 + limite_s)
    usada = np.where(cual >= 0, c.corrida[np.clip(cual, 0, None)], -1)
    anterior = (esperada >= 0) & (usada < pedidas[np.clip(esperada, 0, None)])
    nf = 2 if con_cape and c.cape is not None else 1
    salida = np.full((c.lluvia.shape[1], len(HORIZONTES), len(t0), nf), np.nan)
    for k in HORIZONTES:
        lluvia, cape = pronostico_de_ventana(c, cual, t0, int(k))
        salida[:, k, :, 0] = np.log1p(np.maximum(lluvia, 0))
        if nf == 2:
            salida[:, k, :, 1] = np.log1p(np.maximum(cape, 0))
    return salida, anterior


# --- METAR -------------------------------------------------------------------------

def observado_lluvia(p: datos.Partes, t0: np.ndarray) -> np.ndarray:
    """[k, fila]: 1 si algún parte de la ventana trae precipitación, 0 si no, −1 sin partes."""
    acumulada = np.concatenate([[0], np.cumsum(p.precipitacion)])
    salida = np.full((len(HORIZONTES), len(t0)), -1, dtype=np.int8)
    for k in HORIZONTES:
        a = np.searchsorted(p.hora, t0 + k * HORA_S, side='left')
        b = np.searchsorted(p.hora, t0 + (k + 1) * HORA_S, side='left')
        salida[k] = np.where(b > a, (acumulada[b] - acumulada[a] > 0).astype(np.int8), -1)
    return salida


def partes_leidos(p: datos.Partes, t0: np.ndarray, demora_s: int) -> np.ndarray:
    """[fila] el último parte con `calculo.ultimo_parte`, con los partes que se podían leer en t0:
    los de hora + demora_s ≤ t0."""
    hasta = np.searchsorted(p.hora, t0 - demora_s, side='right')
    return np.array([calculo.ultimo_parte(p.hora[:h], p.precipitacion[:h], int(t)) for h, t in zip(hasta, t0)])


# --- Armado ------------------------------------------------------------------------

def armar(fijado: Fijado, r: datos.Rayos, ecmwf: datos.Corridas, wrf: datos.Corridas,
          partes: dict[str, datos.Partes]) -> dict[str, Tabla]:
    i = np.arange(calculo.VENTANAS_ENTRADA, r.ventanas + 1, dtype=np.int64)
    t0 = datos.INICIO_S + i * datos.PASO_S
    print(f'{len(i)} horas de observación, {len(ecmwf.corrida)} corridas de ECMWF, '
          f'{len(wrf.corrida)} del WRF', flush=True)
    metodos = rasgos_de_rayos(r, i)
    e, e_ant = rasgos_modelo(ecmwf, fijado.demora_ecmwf_s, fijado.limite_s, t0, True)
    w, w_ant = rasgos_modelo(wrf, fijado.demora_wrf_s, fijado.limite_s, t0, False)
    anterior = {'ecmwf_ifs': e_ant, 'wrf_smn': w_ant}
    tablas = {'rayos': Tabla('rayos', datos.OACI, t0, observado_rayos(r, i, fijado.archivos_por_hora),
                             persistencia_rayos(r, i), {**metodos, 'ecmwf_ifs': e, 'wrf_smn': w}, anterior)}

    sel = [datos.OACI.index(o) for o in reglas.ESTACIONES_LLUVIA]
    obs = np.stack([observado_lluvia(partes[o], t0) for o in reglas.ESTACIONES_LLUVIA])
    pers = np.stack([partes_leidos(partes[o], t0, 0) for o in reglas.ESTACIONES_LLUVIA])
    leido = np.stack([partes_leidos(partes[o], t0, fijado.demora_metar_s) for o in reglas.ESTACIONES_LLUVIA])
    rasgos = {}
    for nombre, x in metodos.items():
        # calculo.rasgos_de_lluvia, para todas las filas a la vez.
        extra = np.broadcast_to(leido[:, None, :, None], (len(sel), len(HORIZONTES), len(t0), 1))
        rasgos[nombre] = np.concatenate([x[sel], extra], axis=-1)
    rasgos['ecmwf_ifs'] = e[sel][..., :1]
    rasgos['wrf_smn'] = w[sel]
    tablas['lluvia'] = Tabla('lluvia', reglas.ESTACIONES_LLUVIA, t0, obs, pers, rasgos, anterior)
    return tablas
