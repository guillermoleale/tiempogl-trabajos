"""Fase 9, etapa A: lo bajado al crudo, leído en arreglos para el estudio.

La copia local es la del estudio de la Fase 8 (`estudio.local`, variable CRUDO_LOCAL). Las
horas van en segundos UTC desde el 01/01/1970 y las ventanas de 10 min se numeran desde
`reglas.INICIO`: la ventana `w` empieza en INICIO + w·10 min. Una hora de las observaciones
`t0` se numera con la ventana que termina en ella: `i` es INICIO + i·10 min, y su última
ventana es la `i − 1`.
"""

from __future__ import annotations

import csv
import io
import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from estudio import local
from trabajos import rayos
from trabajos.estaciones import ESTACIONES, POR_OACI

from . import glm, reglas

PREFIJOS = ('glm/', 'smn/wrf/pp-estaciones/', 'open-meteo/corridas/ecmwf_ifs/', 'iem/metar/')
PASO_S = int(reglas.PASO.total_seconds())
HORA_S = 3600
INICIO_S = int(reglas.INICIO.timestamp())
ESPERA_S = int(reglas.ESPERA_GLM.total_seconds())
VENTANAS_POR_HORA = HORA_S // PASO_S
ARCHIVOS_POR_VENTANA = rayos.ARCHIVOS_POR_VENTANA
# Un rayo entra en el cálculo de t0 si su archivo llegó a tiempo; con más atraso que esto
# (en ventanas) ya no entra en ninguna hora de entrada.
ATRASO_TOPE = VENTANAS_POR_HORA

OACI = tuple(e.oaci for e in ESTACIONES)
assert OACI == reglas.ESTACIONES_RAYOS


def sincronizar() -> int:
    return local.sincronizar(PREFIJOS)


def segundos(t: datetime) -> int:
    return int(t.timestamp())


def fecha(s: int | float) -> datetime:
    return datetime.fromtimestamp(int(s), tz=reglas.UTC)


def de_iso(texto: str) -> int:
    return segundos(datetime.strptime(texto[:19], '%Y-%m-%dT%H:%M:%S').replace(tzinfo=reglas.UTC))


def leer_json(ruta: Path):
    return json.loads(local.leer(ruta))


# --- GLM ---------------------------------------------------------------------------

@dataclass
class Rayos:
    """Los rayos a menos de 600 km de Rosario Aero, por ventana de 10 min."""
    ventanas: int
    archivos: np.ndarray    # [ventana] archivos leídos (sin los fallidos), con tope 30
    cerca: np.ndarray       # [estación, ventana] rayos a menos de RADIO_EVENTO_KM, con todos los archivos
    w: np.ndarray           # [rayo] ventana de cada rayo, ordenados por ventana
    atraso: np.ndarray      # [rayo] ventanas entre el fin de su ventana y el primer t0 que lo ve
    lat: np.ndarray
    lon: np.ndarray
    satelite: dict[str, list[str]]  # 'AAAA-MM' → satélites del mes


def atraso_en_ventanas(w: np.ndarray, llegada_s: np.ndarray) -> np.ndarray:
    """Ventanas entre el fin de la ventana `w` y el primer t0 en que el archivo ya llegó.

    Un archivo entra en el cálculo de t0 si llegó antes de t0 + ESPERA_GLM, la hora en que el
    trabajo de rayos arma la ventana que termina en t0 (y vuelve a armar las incompletas)."""
    primero = np.ceil((llegada_s - ESPERA_S - INICIO_S) / PASO_S).astype(np.int64)
    return np.clip(primero - (w + 1), 0, ATRASO_TOPE).astype(np.int8)


def dia_de_rayos(datos: dict, estaciones: list) -> tuple:
    """Lo de un día del GLM: ventana y atraso de cada archivo y de cada rayo, y las distancias."""
    nombres = [a[0] for a in datos['archivos']]
    inicio = np.array([segundos(rayos.inicio_de_archivo(n)) for n in nombres], dtype=np.int64)
    llegada = np.array([de_iso(a[1]) for a in datos['archivos']], dtype=np.int64)
    w_archivo = (inicio - INICIO_S) // PASO_S
    atraso_archivo = atraso_en_ventanas(w_archivo, llegada)
    leidos = np.ones(len(nombres), dtype=bool)
    leidos[list(datos.get('fallidos', []))] = False
    # Un archivo cuenta una vez por hora de inicio, aunque el bucket lo tenga repetido.
    unicos = {}
    for k in np.flatnonzero(leidos):
        unicos.setdefault(inicio[k], w_archivo[k])
    w_unicos = np.array(list(unicos.values()), dtype=np.int64)
    r = np.array(datos['rayos'], dtype=np.float64).reshape(-1, 5)
    i_archivo = r[:, 0].astype(np.int64)
    lat, lon = r[:, 1], r[:, 2]
    d = np.stack([glm.distancia_km(lat, lon, e.lat, e.lon) for e in estaciones]) if len(r) else np.zeros((len(estaciones), 0))
    return w_unicos, w_archivo[i_archivo], atraso_archivo[i_archivo], lat, lon, d


def leer_rayos(desde_dias: list[Path] | None = None) -> Rayos:
    """Lee los días del GLM de la copia local. Las ventanas van del INICIO al último día leído."""
    dias = desde_dias if desde_dias is not None else local.archivos('glm/')
    if not dias:
        raise SystemExit('No hay días del GLM en la copia local: falta sincronizar.')
    ultimo = datetime.strptime('/'.join(dias[-1].with_suffix('').with_suffix('').parts[-3:]), '%Y/%m/%d')
    ventanas = (segundos(ultimo.replace(tzinfo=reglas.UTC)) + 86400 - INICIO_S) // PASO_S
    estaciones = [POR_OACI[o] for o in OACI]
    ne = len(estaciones)
    archivos = np.zeros(ventanas, dtype=np.int16)
    cerca = np.zeros((ne, ventanas), dtype=np.int32)
    partes_w, partes_atraso, partes_lat, partes_lon = [], [], [], []
    satelite = {}
    for ruta in dias:
        datos = leer_json(ruta)
        lista = satelite.setdefault(datos['dia'][:7], [])
        if datos['satelite'] not in lista:
            lista.append(datos['satelite'])
        w_unicos, w, atraso, lat, lon, d = dia_de_rayos(datos, estaciones)
        dentro = (w_unicos >= 0) & (w_unicos < ventanas)
        np.add.at(archivos, w_unicos[dentro], 1)
        ok = (w >= 0) & (w < ventanas)
        w, atraso, lat, lon, d = w[ok], atraso[ok], lat[ok], lon[ok], d[:, ok]
        for s in range(ne):
            np.add.at(cerca[s], w[d[s] <= reglas.RADIO_EVENTO_KM], 1)
        partes_w.append(w)
        partes_atraso.append(atraso)
        partes_lat.append(lat)
        partes_lon.append(lon)
    np.minimum(archivos, ARCHIVOS_POR_VENTANA, out=archivos)
    w = np.concatenate(partes_w)
    orden = np.argsort(w, kind='stable')
    return Rayos(ventanas, archivos, cerca, w[orden], np.concatenate(partes_atraso)[orden],
                 np.concatenate(partes_lat)[orden], np.concatenate(partes_lon)[orden], satelite)


def rayos_vistos(r: Rayos, i: int, ventanas: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Lat y lon de los rayos de las `ventanas` últimas ventanas antes de t0 (índice `i`), solo
    los de archivos que ya habían llegado: de la más vieja a la más nueva."""
    salida = []
    a, b = np.searchsorted(r.w, [i - ventanas, i])
    w, atraso = r.w[a:b], r.atraso[a:b]
    lat, lon = r.lat[a:b], r.lon[a:b]
    for v in range(i - ventanas, i):
        sel = (w == v) & (atraso <= i - (v + 1))
        salida.append((lat[sel], lon[sel]))
    return salida


# --- METAR -------------------------------------------------------------------------

PRECIPITACION = re.compile(r'^(?:\+|-)?(?:MI|PR|BC|SH|TS|FZ)?(?:DZ|RA|SN|SG|IC|PL|GR|GS|UP)+$')
FIN_DEL_CUERPO = ('RMK', 'TEMPO', 'BECMG', 'NOSIG')


def precipitacion_en_parte(parte: str) -> bool:
    """Si el tiempo presente del parte trae precipitación en la estación (DZ, RA, SHRA, TSRA, GR…).

    Se lee solo lo observado: se corta en RMK y en el pronóstico de tendencia. No cuentan la
    precipitación cercana (VCSH) ni la reciente (RERA), ni una tormenta sin precipitación (TS)."""
    for token in parte.split():
        if token in FIN_DEL_CUERPO:
            return False
        if PRECIPITACION.match(token):
            return True
    return False


@dataclass
class Partes:
    hora: np.ndarray          # segundos, ordenados
    precipitacion: np.ndarray  # bool


def leer_metar(estaciones: tuple[str, ...] = reglas.ESTACIONES_LLUVIA) -> dict[str, Partes]:
    """Partes METAR y SPECI del IEM: los anuales del estudio de la Fase 8 y los diarios del
    archivador. Si una estación tiene dos partes con la misma hora, vale el último leído."""
    filas: dict[tuple[str, int], bool] = {}
    for ruta in local.archivos('iem/metar/'):
        for fila in csv.DictReader(io.StringIO(local.leer(ruta).decode())):
            estacion = fila.get('station')
            parte = fila.get('metar')
            if estacion not in estaciones or not parte or parte == 'M':
                continue
            hora = segundos(datetime.strptime(fila['valid'], '%Y-%m-%d %H:%M').replace(tzinfo=reglas.UTC))
            filas[(estacion, hora)] = precipitacion_en_parte(parte)
    salida = {}
    for e in estaciones:
        horas = sorted(h for (o, h) in filas if o == e)
        salida[e] = Partes(np.array(horas, dtype=np.int64), np.array([filas[(e, h)] for h in horas], dtype=bool))
    return salida


# --- Corridas de los modelos -------------------------------------------------------

@dataclass
class Corridas:
    """Corridas de un modelo en las 7 estaciones. El índice j de las series es la hora desde la
    corrida; la lluvia de j es la de la hora previa, de j − 1 a j, como en Open-Meteo y el WRF."""
    modelo: str
    corrida: np.ndarray        # segundos, ordenadas
    lluvia: np.ndarray         # [corrida, estación, j] mm, NaN si falta
    cape: np.ndarray | None    # [corrida, estación, j] J/kg, NaN si falta
    faltan: np.ndarray         # segundos de las corridas que se pidieron y no estaban


def corrida_de_ruta(ruta: Path) -> int:
    partes = ruta.parts
    hora = partes[-1].split('Z')[0]
    return segundos(datetime(int(partes[-4]), int(partes[-3]), int(partes[-2]), int(hora), tzinfo=reglas.UTC))


def _serie(valores: list, largo: int) -> np.ndarray:
    v = np.array([np.nan if x is None else x for x in valores[:largo]], dtype=np.float64)
    return np.concatenate([v, np.full(largo - len(v), np.nan)]) if len(v) < largo else v


def leer_ecmwf() -> Corridas:
    """Corridas de ECMWF IFS de la API de corridas sueltas, sin las que no estaban disponibles."""
    from . import ecmwf
    largo = 24 * ecmwf.DIAS
    todas = local.archivos(ecmwf.PREFIJO)
    rutas = [r for r in todas if not r.name.endswith('-no-disponible.json.gz')]
    faltan = sorted(corrida_de_ruta(r) for r in todas if r.name.endswith('-no-disponible.json.gz'))
    corridas, lluvia, cape = [], [], []
    for ruta in rutas:
        c = corrida_de_ruta(ruta)
        datos = leer_json(ruta)
        if len(datos) != len(OACI):
            raise ValueError(f'{ruta}: {len(datos)} lugares')
        ll, ca = [], []
        for e, lugar in zip(ESTACIONES, datos):
            if abs(lugar['latitude'] - e.lat) > 0.1 or abs(lugar['longitude'] - e.lon) > 0.1:
                raise ValueError(f'{ruta}: el lugar {lugar["latitude"]}, {lugar["longitude"]} no es {e.oaci}')
            horas = lugar['hourly']['time']
            if de_iso(horas[0] + ':00') != c:
                raise ValueError(f'{ruta}: la serie empieza en {horas[0]}')
            ll.append(_serie(lugar['hourly']['precipitation'], largo))
            ca.append(_serie(lugar['hourly']['cape'], largo))
        corridas.append(c)
        lluvia.append(ll)
        cape.append(ca)
    orden = np.argsort(corridas)
    return Corridas('ecmwf_ifs', np.array(corridas, dtype=np.int64)[orden],
                    np.array(lluvia).reshape(-1, len(OACI), largo)[orden],
                    np.array(cape).reshape(-1, len(OACI), largo)[orden], np.array(faltan, dtype=np.int64))


def leer_wrf() -> Corridas:
    """Corridas del WRF del SMN con la lluvia de las horas 1 a 24; sin las que no están en el bucket."""
    from . import wrf
    largo = max(wrf.HORAS) + 1
    corridas, lluvia, faltan = [], [], []
    for ruta in local.archivos(wrf.PREFIJO):
        datos = leer_json(ruta)
        if not datos.get('salidasEnBucket'):
            faltan.append(corrida_de_ruta(ruta))
            continue
        serie = np.full((len(OACI), largo), np.nan)
        for s, oaci in enumerate(OACI):
            for h, v in zip(datos['horas'], datos['pp'][oaci]):
                serie[s, h] = np.nan if v is None else v
        corridas.append(corrida_de_ruta(ruta))
        lluvia.append(serie)
    orden = np.argsort(corridas)
    return Corridas('wrf_smn', np.array(corridas, dtype=np.int64)[orden],
                    np.array(lluvia).reshape(-1, len(OACI), largo)[orden], None,
                    np.array(sorted(faltan), dtype=np.int64))


def mes(s: int) -> str:
    return fecha(s).strftime('%Y-%m')
