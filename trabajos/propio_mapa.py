"""Modelo propio en el mapa (Fase 8, etapa D): viento a 10 m en la zona de las 7 estaciones.

`python -m trabajos.propio_mapa` corre cada 6 h, en un paso aparte después de
`python -m trabajos.propio publicar`: si este falla, el modelo propio de Rosario Aero se publica igual.

1. Lee el último ajuste semanal, el mismo del panel (`propio/viento/` en `tiempogl-crudo`). Un día de
   anticipación va al mapa solo si pasa las dos compuertas: la de Rosario Aero, que es la del panel, y la
   de traslado, que prueba los pesos de Rosario Aero en las otras 6 estaciones (ver estudio/ajuste.py).
2. De cada modelo de entrada toma la última corrida terminada de los archivos de grilla de Open-Meteo en
   S3: la de `latest.json`, o la anterior si esa no terminó. No pide nada a la API.
3. Horas: 00, 06, 12 y 18 UTC, las únicas que tienen todos los modelos. El día de anticipación se cuenta
   desde la corrida más vieja de las entradas, como en el panel. Una hora entra si su día pasa las dos
   compuertas y todos los modelos de ese día la tienen.
4. Grilla: 0,1°, con el centro de una celda en Rosario Aero, sobre las 7 estaciones con unos 25 km de
   margen. Cada punto toma la celda más cercana de cada modelo, sin interpolar ni mezclar celdas. De u y v
   sale la velocidad de cada modelo, y después se aplica constante + Σ peso·modelo en km/h, con los de la
   hora UTC, como en el panel. Se guarda en m/s, la unidad de la escala de colores del mapa.
5. Sube un archivo por hora, con la forma de los del WRF (`trabajos.wrf`) y la grilla en grados, y al
   final el índice `propio/mapa/ultimo.json`. Si el ajuste y las corridas son los del índice publicado,
   no sube nada.

Es un cálculo de este proyecto, no un dato de las fuentes: el sitio lo muestra aparte, rotulado, y nunca
en lugar de ellas.
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import numpy as np
import omfiles

from . import fuentes, propio, r2, red
from .estaciones import ESTACIONES
from .wrf import ESCALA, FORMATO, SIN_DATO, armar_archivo

VARIABLE = 'wind_speed_10m'
UNIDAD = 'm/s'
KMH_POR_MS = 3.6
HORAS_UTC = (0, 6, 12, 18)
PASO = 0.1
MARGEN_KM = 25
KM_POR_GRADO = 111.32
FUENTE = 'Modelo propio (experimental), cálculo de tiempogl'

# Dominio de cada modelo de entrada en los archivos de grilla de S3. Revisado el 24/12/2026: la celda
# de Rosario Aero y su valor coinciden con la API (docs/spike.md del sitio, punto 19).
DOMINIOS: dict[str, str] = {
    'ecmwf_ifs025': 'ecmwf_ifs025',
    'ecmwf_ifs': 'ecmwf_ifs',
    'ecmwf_aifs025_single': 'ecmwf_aifs025_single',
    'gfs_global': 'ncep_gfs013',
    'icon_global': 'dwd_icon_global_native',
    'gem_global': 'cmc_gem_gdps_15km',
    'jma_gsm': 'jma_gsm',
    'meteofrance_arpege_world': 'meteofrance_arpege_world025',
    'cma_grapes_global': 'cma_grapes_global',
}
RUTA_COORDENADAS_ICON = 'data/dwd_icon_global_native/static/coordinates.om'

# Si la corrida de latest.json no terminó, se prueba la de 6 y la de 12 h antes.
CORRIDAS_ANTERIORES = (timedelta(hours=6), timedelta(hours=12))
# Una corrida más vieja que esto deja al modelo sin dato.
CORRIDA_VIEJA = timedelta(hours=36)

PREFIJO = 'propio/mapa'
CLAVE_INDICE = f'{PREFIJO}/ultimo.json'
CACHE_INDICE = 'public, max-age=300'
CACHE_ARCHIVO = 'public, max-age=259200, immutable'
TIPO_ARCHIVO = 'application/octet-stream'
LECTURAS = 12
SUBIDAS = 8


def iso(t: datetime) -> str:
    return propio.iso(t)


# --- Grillas ----------------------------------------------------------------------------------

@dataclass(frozen=True)
class Regular:
    """Grilla regular en grados: centro de la primera celda (sur, oeste) y paso, como en la librería del mapa."""
    nx: int
    ny: int
    lat0: float
    lon0: float
    dx: float
    dy: float

    @property
    def forma(self) -> tuple[int, int]:
        return self.ny, self.nx

    def indices(self, lat: np.ndarray, lon: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        y = np.round((lat - self.lat0) / self.dy).astype(np.int64)
        x = np.mod(np.round((lon - self.lon0) / self.dx), self.nx).astype(np.int64)
        return y, x


@dataclass(frozen=True)
class Gaussiana:
    """Grilla gaussiana reducida (la O1280 de ECMWF IFS): la fila más cercana y en ella la columna más
    cercana, como en la librería del mapa. Todas las celdas van en una sola fila del archivo."""
    n: int

    @property
    def forma(self) -> tuple[int, int]:
        return 1, 4 * self.n * (self.n + 9)

    def indices(self, lat: np.ndarray, lon: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = self.n
        dy = 180 / (2 * n + 0.5)
        fila = np.clip(np.round(n - 1 - (lat - dy / 2) / dy), 0, 2 * n - 1).astype(np.int64)
        nx = np.where(fila < n, 20 + 4 * fila, (2 * n - fila - 1) * 4 + 20)
        antes = np.where(fila < n, 2 * fila * fila + 18 * fila,
                         4 * n * (n + 9) - (2 * (2 * n - fila) ** 2 + 18 * (2 * n - fila)))
        x = np.mod(np.round(lon / (360 / nx)), nx).astype(np.int64)
        return np.zeros_like(antes), antes + x


@dataclass(frozen=True)
class Nativa:
    """Grilla nativa de ICON: la celda de centro más cercano, con la posición de cada celda que publica
    Open-Meteo. Todas las celdas van en una sola fila del archivo."""
    lat: np.ndarray
    lon: np.ndarray

    @property
    def forma(self) -> tuple[int, int]:
        return 1, len(self.lat)

    def indices(self, lat: np.ndarray, lon: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        margen = 1.0
        cerca = np.flatnonzero((self.lat > lat.min() - margen) & (self.lat < lat.max() + margen)
                               & (self.lon > lon.min() - margen) & (self.lon < lon.max() + margen))
        la, lo = self.lat[cerca].astype(np.float64), self.lon[cerca].astype(np.float64)
        salida = np.empty(lat.shape, dtype=np.int64)
        for k, (a, b) in enumerate(zip(lat.ravel(), lon.ravel())):
            d = (la - a) ** 2 + ((lo - b) * math.cos(math.radians(a))) ** 2
            salida.flat[k] = cerca[np.argmin(d)]
        return np.zeros_like(salida), salida


GRILLAS: dict[str, Regular | Gaussiana | None] = {
    'ecmwf_ifs025': Regular(1440, 721, -90, -180, 0.25, 0.25),
    'ecmwf_ifs': Gaussiana(1280),
    'ecmwf_aifs025_single': Regular(1440, 721, -90, -180, 0.25, 0.25),
    'gfs_global': Regular(3072, 1536, -179.82425225 / 2, -180, 360 / 3072, 0.11714935),
    # La de ICON se arma con sus coordenadas: ver `grilla_icon`.
    'icon_global': None,
    'gem_global': Regular(2400, 1201, -90, -180, 0.15, 0.15),
    'jma_gsm': Regular(720, 361, -90, -180, 0.5, 0.5),
    'meteofrance_arpege_world': Regular(1440, 721, -90, -180, 0.25, 0.25),
    'cma_grapes_global': Regular(2880, 1440, -89.9375, -180, 0.125, 0.125),
}


@dataclass(frozen=True)
class Zona:
    """La grilla del mapa: `ny` filas de sur a norte y `nx` columnas de oeste a este, de PASO grados.
    `fila` y `columna` son las de Rosario Aero, centro de su celda."""
    ny: int
    nx: int
    fila: int
    columna: int

    @property
    def lat0(self) -> float:
        return propio.ESTACION.lat - self.fila * PASO

    @property
    def lon0(self) -> float:
        return propio.ESTACION.lon - self.columna * PASO

    def puntos(self) -> tuple[np.ndarray, np.ndarray]:
        """Latitud y longitud del centro de cada celda, de forma (ny, nx)."""
        lats = propio.ESTACION.lat + PASO * (np.arange(self.ny) - self.fila)
        lons = propio.ESTACION.lon + PASO * (np.arange(self.nx) - self.columna)
        return np.meshgrid(lats, lons, indexing='ij')

    def bordes(self) -> dict[str, float]:
        return {'oeste': round(self.lon0 - PASO / 2, 6), 'sur': round(self.lat0 - PASO / 2, 6),
                'este': round(self.lon0 + (self.nx - 0.5) * PASO, 6),
                'norte': round(self.lat0 + (self.ny - 0.5) * PASO, 6)}


def armar_zona() -> Zona:
    """Las 7 estaciones con MARGEN_KM de margen, en celdas enteras alrededor de Rosario Aero."""
    centro = propio.ESTACION
    margen_lat = MARGEN_KM / KM_POR_GRADO
    margen_lon = MARGEN_KM / (KM_POR_GRADO * math.cos(math.radians(max(abs(e.lat) for e in ESTACIONES))))
    sur = math.floor((min(e.lat for e in ESTACIONES) - margen_lat - centro.lat) / PASO)
    norte = math.ceil((max(e.lat for e in ESTACIONES) + margen_lat - centro.lat) / PASO)
    oeste = math.floor((min(e.lon for e in ESTACIONES) - margen_lon - centro.lon) / PASO)
    este = math.ceil((max(e.lon for e in ESTACIONES) + margen_lon - centro.lon) / PASO)
    return Zona(ny=norte - sur + 1, nx=este - oeste + 1, fila=-sur, columna=-oeste)


@dataclass(frozen=True)
class Celdas:
    """Las celdas de un modelo que lee cada punto de la zona: fila y columna en su archivo."""
    forma: tuple[int, int]
    y: np.ndarray
    x: np.ndarray

    def recortar(self, leer) -> np.ndarray:
        """Lee solo el rectángulo que contiene las celdas y devuelve el valor de cada punto de la zona.

        `leer` recibe el rectángulo como dos `slice` y devuelve sus valores."""
        y0, y1, x0, x1 = int(self.y.min()), int(self.y.max()), int(self.x.min()), int(self.x.max())
        bloque = np.asarray(leer((slice(y0, y1 + 1), slice(x0, x1 + 1))), dtype=np.float64)
        return bloque[self.y - y0, self.x - x0]


def celdas_de(grilla: Regular | Gaussiana | Nativa, zona: Zona) -> Celdas:
    y, x = grilla.indices(*zona.puntos())
    if x.max() - x.min() > grilla.forma[1] // 2:
        raise ValueError('la zona cruza el borde de la grilla')
    if y.min() < 0 or y.max() >= grilla.forma[0]:
        raise ValueError('la zona sale de la grilla')
    return Celdas(grilla.forma, y, x)


def grilla_icon() -> Nativa:
    """La posición de las celdas de ICON: un archivo de 18 MB que se baja entero, en un solo pedido."""
    cuerpo = red.pedir(f'{fuentes.OPEN_METEO_S3}/{RUTA_COORDENADAS_ICON}', espera_s=180)
    with tempfile.NamedTemporaryFile(suffix='.om') as f:
        f.write(cuerpo)
        f.flush()
        lector = omfiles.OmFileReader.from_path(f.name)
        lat = lector.get_child_by_name('lat').read_array((slice(None), slice(None)))[0]
        lon = lector.get_child_by_name('lon').read_array((slice(None), slice(None)))[0]
        lector.close()
    return Nativa(np.asarray(lat), np.asarray(lon))


# --- Corridas y lectura de S3 ------------------------------------------------------------------

@dataclass(frozen=True)
class CorridaS3:
    modelo: str
    dominio: str
    inicio: datetime
    horas: frozenset[datetime]


def desde_iso(texto: str) -> datetime:
    """Horas de los archivos de S3: `2026-12-24T06:00Z` o `2026-12-24T06:00:00Z`."""
    return datetime.fromisoformat(texto.replace('Z', '+00:00')).astimezone(timezone.utc)


def carpeta_corrida(dominio: str, inicio: datetime) -> str:
    return f'data_spatial/{dominio}/{inicio:%Y/%m/%d/%H%M}Z'


def ruta_archivo(c: CorridaS3, validez: datetime) -> str:
    return f'{carpeta_corrida(c.dominio, c.inicio)}/{validez:%Y-%m-%dT%H%M}.om'


def leer_meta(modelo: str, dominio: str, cuerpo: bytes) -> tuple[CorridaS3, bool] | None:
    """La corrida de un latest.json o de un meta.json de S3, y si terminó."""
    try:
        meta = json.loads(cuerpo)
        corrida = CorridaS3(modelo, dominio, desde_iso(meta['reference_time']),
                            frozenset(desde_iso(v) for v in meta['valid_times']))
        return corrida, bool(meta['completed'])
    except (ValueError, KeyError, TypeError):
        return None


def buscar_corrida(modelo: str, ahora: datetime) -> CorridaS3 | None:
    """La última corrida terminada de un modelo en S3, o None si no hay una reciente."""
    dominio = DOMINIOS[modelo]
    leida = leer_meta(modelo, dominio, red.pedir(f'{fuentes.OPEN_METEO_S3}/data_spatial/{dominio}/latest.json'))
    if leida is None:
        return None
    corrida, terminada = leida
    if not terminada:
        ultima = corrida.inicio
        for atras in CORRIDAS_ANTERIORES:
            try:
                cuerpo = red.pedir(f'{fuentes.OPEN_METEO_S3}/{carpeta_corrida(dominio, ultima - atras)}/meta.json')
            except urllib.error.HTTPError as e:
                if e.code in (403, 404):
                    continue
                raise
            leida = leer_meta(modelo, dominio, cuerpo)
            if leida is not None and leida[1]:
                corrida, terminada = leida
                break
    if not terminada or ahora - corrida.inicio > CORRIDA_VIEJA:
        return None
    return corrida


class RangosS3:
    """Lo que omfiles necesita para leer un archivo remoto (`size` y `cat_file`), con pedidos por rangos
    al bucket público de Open-Meteo. Guarda lo que baja en bloques de BLOQUE bytes y pide en un solo
    pedido los bloques seguidos que faltan. Uno por archivo: no se comparte entre hilos."""

    BLOQUE = 64 * 1024

    def __init__(self) -> None:
        self.bloques: dict[tuple[str, int], bytes] = {}
        self.largos: dict[str, int] = {}
        self.pedidos = 0

    def size(self, path: str) -> int:
        if path not in self.largos:
            self.largos[path] = red.largo(f'{fuentes.OPEN_METEO_S3}/{path}')
            self.pedidos += 1
        return self.largos[path]

    def cat_file(self, path: str, start: int | None = None, end: int | None = None, **_) -> bytes:
        largo = self.size(path)
        inicio = 0 if start is None else (start + largo if start < 0 else start)
        fin = largo if end is None else min(end + largo if end < 0 else end, largo)
        if fin <= inicio:
            return b''
        b = self.BLOQUE
        numeros = range(inicio // b, (fin - 1) // b + 1)
        faltan = [n for n in numeros if (path, n) not in self.bloques]
        k = 0
        while k < len(faltan):
            j = k
            while j + 1 < len(faltan) and faltan[j + 1] == faltan[j] + 1:
                j += 1
            desde, hasta = faltan[k] * b, min((faltan[j] + 1) * b, largo)
            datos = red.pedir(f'{fuentes.OPEN_METEO_S3}/{path}', encabezados={'Range': f'bytes={desde}-{hasta - 1}'})
            if len(datos) != hasta - desde:
                raise OSError(f'{path}: el rango {desde}-{hasta - 1} trajo {len(datos)} bytes')
            self.pedidos += 1
            for i, n in enumerate(range(faltan[k], faltan[j] + 1)):
                self.bloques[(path, n)] = datos[i * b:(i + 1) * b]
            k = j + 1
        datos = b''.join(self.bloques[(path, n)] for n in numeros)
        desplazamiento = inicio - numeros[0] * b
        return datos[desplazamiento:desplazamiento + (fin - inicio)]


def leer_velocidad(corrida: CorridaS3, validez: datetime, celdas: Celdas) -> np.ndarray:
    """Velocidad del viento a 10 m de un modelo en cada punto de la zona, en km/h.

    Sale de u y v; GEM la trae hecha. Falla si el archivo no está o si la variable no tiene la forma
    de la grilla."""
    lector = omfiles.OmFileReader.from_fsspec(RangosS3(), ruta_archivo(corrida, validez))
    try:
        hijos = {lector.get_child_by_index(i).name: i for i in range(lector.num_children)}

        def leer(nombre: str) -> np.ndarray:
            if nombre not in hijos:
                raise ValueError(f'{corrida.dominio}: falta {nombre}')
            variable = lector.get_child_by_index(hijos[nombre])
            if tuple(variable.shape) != celdas.forma:
                raise ValueError(f'{corrida.dominio}: {nombre} tiene forma {tuple(variable.shape)}, no {celdas.forma}')
            return celdas.recortar(variable.read_array)

        if VARIABLE in hijos:
            ms = leer(VARIABLE)
        else:
            ms = np.hypot(leer('wind_u_component_10m'), leer('wind_v_component_10m'))
    finally:
        lector.close()
    return ms * KMH_POR_MS


# --- Cálculo -----------------------------------------------------------------------------------

def en_mapa(dia: dict | None) -> bool:
    """Un día va al mapa si pasa la compuerta de Rosario Aero y la de traslado. Un ajuste sin la de
    traslado, de antes de la etapa D, no pone ningún día."""
    return bool(dia and dia['pasa'] and dia.get('pesos') and (dia.get('traslado') or {}).get('pasa'))


def horas_del_mapa(ajuste: dict, corridas: dict[str, CorridaS3],
                   ahora: datetime) -> tuple[datetime | None, list[tuple[datetime, int]]]:
    """La corrida desde la que se cuentan los días, y las horas que van al mapa con su día."""
    dias = {d['dia']: d for d in ajuste['dias']}
    entradas = sorted({m for d in ajuste['dias'] for m in d['modelos']})
    con_corrida = [corridas[m] for m in entradas if m in corridas]
    if not propio.vigente(ajuste, ahora) or not con_corrida:
        return None, []
    base = min(c.inicio for c in con_corrida)
    desde = ahora.replace(minute=0, second=0, microsecond=0)
    candidatas = sorted({h for c in con_corrida for h in c.horas
                         if h >= desde and h.hour in HORAS_UTC and h.minute == 0})
    horas = []
    for hora in candidatas:
        n = propio.dia_de(hora, base)
        if n is None:
            break
        dia = dias.get(n)
        if en_mapa(dia) and all(m in corridas and hora in corridas[m].horas for m in dia['modelos']):
            horas.append((hora, n))
    return base, horas


def combinar(dia: dict, velocidades: dict[str, np.ndarray], hora: datetime) -> np.ndarray:
    """constante + Σ peso·modelo en cada punto, en km/h, con los de la hora UTC de `hora`, como
    `propio.valor`: 0 si da menos. NaN donde falta algún modelo."""
    constante, pesos = propio.coeficientes_hora(dia, hora)
    total = np.full(next(iter(velocidades.values())).shape, constante)
    for modelo, peso in pesos.items():
        total = total + peso * velocidades[modelo]
    return np.maximum(total, 0.0)


def cabecera(zona: Zona, dia: dict, validez: datetime, base: datetime, corridas: dict[str, CorridaS3],
             publicado: datetime) -> dict:
    return {
        'formato': FORMATO,
        'fuente': FUENTE,
        'variable': VARIABLE,
        'unidad': UNIDAD,
        # La corrida más vieja de las entradas: desde ella se cuentan los días de anticipación.
        'corrida': iso(base),
        'validez': iso(validez),
        'publicado': iso(publicado),
        'dia': dia['dia'],
        'metodo': dia['metodo'],
        'entradas': [{'modelo': m, 'corrida': iso(corridas[m].inicio)} for m in dia['modelos']],
        'nx': zona.nx, 'ny': zona.ny,
        'x0': round(zona.lon0, 6), 'y0': round(zona.lat0, 6), 'dx': PASO, 'dy': PASO,
        'proyeccion': {'tipo': 'latlon'},
        'escala': ESCALA,
        'sinDato': SIN_DATO,
    }


def carpeta(publicado: datetime) -> str:
    return f'{PREFIJO}/{publicado:%Y/%m/%d/%H%M}Z'


def clave_archivo(publicado: datetime, validez: datetime) -> str:
    """`propio/mapa/AAAA/MM/DD/HHMMZ/AAAA-MM-DDTHHMM/wind_speed_10m.gz`, con la hora de publicación en
    lugar de la corrida, como las carpetas del WRF."""
    return f'{carpeta(publicado)}/{validez:%Y-%m-%dT%H%M}/{VARIABLE}.gz'


def resumen_dia(d: dict) -> dict:
    claves = ('dia', 'metodo', 'modelos', 'constante', 'pesos', 'mejorModelo', 'pasa', 'motivo', 'compuerta',
              'traslado')
    return {**{k: d.get(k) for k in claves}, 'enMapa': en_mapa(d)}


def armar_indice(ajuste: dict, corridas: dict[str, CorridaS3], base: datetime | None,
                 horas: list[tuple[datetime, int]], zona: Zona, publicado: datetime, ahora: datetime) -> dict:
    entradas = sorted({m for d in ajuste['dias'] for m in d['modelos']})
    return {
        'version': 1,
        'fuente': FUENTE,
        'publicado': iso(publicado),
        'carpeta': carpeta(publicado),
        'variable': VARIABLE,
        'unidad': UNIDAD,
        'ajuste': {'version': ajuste.get('version', 1), 'calculado': ajuste['calculado'],
                   'estacion': ajuste['estacion'], 'entrenamiento': ajuste['entrenamiento'],
                   'vigente': propio.vigente(ajuste, ahora)},
        'dias': [resumen_dia(d) for d in ajuste['dias']],
        'corridas': [{'modelo': m, 'dominio': corridas[m].dominio, 'inicio': iso(corridas[m].inicio)}
                     for m in entradas if m in corridas],
        'sinCorrida': [m for m in entradas if m not in corridas],
        'baseDias': iso(base) if base else None,
        'zona': {**zona.bordes(), 'nx': zona.nx, 'ny': zona.ny, 'paso': PASO},
        'horas': [{'hora': iso(h), 'dia': n} for h, n in horas],
    }


def sin_cambios(publicado: bytes | None, ajuste: dict, corridas: dict[str, CorridaS3]) -> bool:
    """El índice publicado ya es de este ajuste y de estas corridas."""
    if publicado is None:
        return False
    try:
        anterior = json.loads(publicado)
        antes = {c['modelo']: c['inicio'] for c in anterior['corridas']}
        return anterior['ajuste']['calculado'] == ajuste['calculado'] and antes == {
            m: iso(c.inicio) for m, c in corridas.items()}
    except (ValueError, KeyError, TypeError):
        return False


def buscar_corridas(modelos: list[str], ahora: datetime) -> dict[str, CorridaS3]:
    corridas = {}
    for modelo in modelos:
        try:
            c = buscar_corrida(modelo, ahora)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            print(f'{modelo}: latest.json {e}', flush=True)
            continue
        if c is None:
            print(f'{modelo}: sin corrida terminada y reciente en S3, queda sin dato', flush=True)
            continue
        corridas[modelo] = c
    return corridas


def calcular(ajuste: dict, corridas: dict[str, CorridaS3], ahora: datetime,
             publicado: datetime) -> tuple[dict, dict[str, bytes]]:
    """El índice y los archivos de cada hora. Una hora con un modelo que no se pudo leer no entra."""
    zona = armar_zona()
    dias = {d['dia']: d for d in ajuste['dias']}
    base, horas = horas_del_mapa(ajuste, corridas, ahora)
    modelos = sorted({m for _, n in horas for m in dias[n]['modelos']})
    celdas = {}
    for m in modelos:
        grilla = GRILLAS[m] or grilla_icon()
        celdas[m] = celdas_de(grilla, zona)
    with ThreadPoolExecutor(max_workers=LECTURAS) as hilos:
        tareas = {(m, h): hilos.submit(leer_velocidad, corridas[m], h, celdas[m])
                  for h, n in horas for m in dias[n]['modelos']}
        archivos, publicadas = {}, []
        for hora, n in horas:
            dia = dias[n]
            try:
                velocidades = {m: tareas[(m, hora)].result() for m in dia['modelos']}
            except (OSError, ValueError, RuntimeError, urllib.error.URLError) as e:
                print(f'{iso(hora)}: no se pudo leer un modelo de entrada ({e}), la hora no se publica', flush=True)
                continue
            kmh = combinar(dia, velocidades, hora)
            cuerpo = armar_archivo(cabecera(zona, dia, hora, base, corridas, publicado), kmh / KMH_POR_MS)
            archivos[clave_archivo(publicado, hora)] = cuerpo
            publicadas.append((hora, n))
    return armar_indice(ajuste, corridas, base, publicadas, zona, publicado, ahora), archivos


def correr(ahora: datetime | None = None) -> None:
    ahora = ahora or datetime.now(timezone.utc)
    cred = r2.Credenciales.del_entorno()
    ajuste = propio.ultimo_ajuste(cred)
    if ajuste is None:
        raise SystemExit('no hay ajuste del modelo propio: correr antes python -m estudio ajustar')
    entradas = sorted({m for d in ajuste['dias'] for m in d['modelos']})
    corridas = buscar_corridas(entradas, ahora)
    if sin_cambios(r2.leer(cred, CLAVE_INDICE), ajuste, corridas):
        print('el mapa ya es de este ajuste y de estas corridas', flush=True)
        return
    indice, archivos = calcular(ajuste, corridas, ahora, datetime.now(timezone.utc))
    with ThreadPoolExecutor(max_workers=SUBIDAS) as hilos:
        for subida in [hilos.submit(r2.subir, cred, clave, cuerpo, TIPO_ARCHIVO, CACHE_ARCHIVO)
                       for clave, cuerpo in archivos.items()]:
            subida.result()
    r2.subir(cred, CLAVE_INDICE, json.dumps(indice, ensure_ascii=False, separators=(',', ':')).encode(),
             'application/json', CACHE_INDICE)
    por_dia: dict[int, int] = {}
    for h in indice['horas']:
        por_dia[h['dia']] = por_dia.get(h['dia'], 0) + 1
    en = [d['dia'] for d in indice['dias'] if d['enMapa']]
    print(f'publicado {CLAVE_INDICE}: ajuste del {ajuste["calculado"]}, días que pasan las dos compuertas '
          f'{en or "ninguno"}, horas por día {por_dia}, sin corrida: {indice["sinCorrida"] or "ninguno"}', flush=True)


if __name__ == '__main__':
    correr()
    sys.exit(0)
