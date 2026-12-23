"""Rayos del GLM de GOES-19, por ventanas de 10 minutos, para el tramo observado del sitio.

Cada corrida:
1. Lee del bucket qué ventanas ya se publicaron.
2. Arma la lista de ventanas de las últimas 3 horas que faltan o que se publicaron
   incompletas hace menos de 1 hora (un archivo del GLM puede llegar tarde).
3. Por cada una baja los 30 archivos de 20 s del GLM y se queda con los rayos
   («flashes») dentro de la región, tal como los da NOAA: centro, hora del primer
   evento y marca de calidad. No los agrupa, no los cuenta por celda y no los filtra
   por calidad.
4. Publica un JSON por ventana y el índice `rayos/ultimo.json`.
"""

from __future__ import annotations

import io
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import h5py
import numpy as np

from . import fuentes, r2, red

PASO = timedelta(minutes=10)
HISTORIA = timedelta(hours=3)
# Un archivo aparece de 20 a 30 s después de terminar: se espera un poco más.
ESPERA = timedelta(seconds=90)
# Una ventana con menos archivos se vuelve a armar mientras tenga menos de esto.
REVISAR_INCOMPLETAS = timedelta(hours=1)
ARCHIVOS_POR_VENTANA = 30
DECIMALES = 4
J2000 = datetime(2000, 1, 1, 12, tzinfo=timezone.utc)

CLAVE_INDICE = 'rayos/ultimo.json'
CACHE_INDICE = 'public, max-age=60'
CACHE_VENTANA = 'public, max-age=600'


@dataclass(frozen=True)
class Region:
    """Rectángulo en grados. Por defecto, el que cubre el dominio del WRF del SMN."""
    lat_min: float = -57.0
    lat_max: float = -11.5
    lon_min: float = -95.0
    lon_max: float = -35.5

    def json(self) -> dict[str, float]:
        return {'latMin': self.lat_min, 'latMax': self.lat_max,
                'lonMin': self.lon_min, 'lonMax': self.lon_max}


REGION = Region()


def iso(t: datetime) -> str:
    return t.astimezone(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def de_iso(texto: str) -> datetime:
    return datetime.strptime(texto, '%Y-%m-%dT%H:%M:%SZ').replace(tzinfo=timezone.utc)


def clave_ventana(inicio: datetime) -> str:
    return f'rayos/{inicio.strftime("%Y%m%dT%H%MZ")}.json'


def inicio_de_archivo(clave: str) -> datetime:
    """Hora de inicio de un archivo del GLM, leída de su nombre (`_sAAAAJJJHHMMSSd`)."""
    m = re.search(r'_s(\d{4})(\d{3})(\d{2})(\d{2})(\d{2})(\d)', clave)
    if not m:
        raise ValueError(f'Nombre de archivo del GLM inesperado: {clave}')
    anio, dia, h, mi, s, d = (int(x) for x in m.groups())
    return (datetime(anio, 1, 1, tzinfo=timezone.utc)
            + timedelta(days=dia - 1, hours=h, minutes=mi, seconds=s, milliseconds=100 * d))


def piso(t: datetime, paso: timedelta = PASO) -> datetime:
    segundos = int(paso.total_seconds())
    return datetime.fromtimestamp(int(t.timestamp()) // segundos * segundos, tz=timezone.utc)


def ventanas_a_procesar(ahora: datetime, publicadas: dict[datetime, int]) -> list[datetime]:
    """Inicios de las ventanas que hay que armar, de la más vieja a la más nueva.

    Una ventana se arma si ya terminó hace más de ESPERA, empezó dentro de HISTORIA
    y no está publicada, o está publicada con menos archivos de los esperados y
    terminó hace menos de REVISAR_INCOMPLETAS.
    """
    ultima = piso(ahora - ESPERA) - PASO
    primera = piso(ahora - HISTORIA)
    salida = []
    t = primera
    while t <= ultima:
        archivos = publicadas.get(t)
        if archivos is None:
            salida.append(t)
        elif archivos < ARCHIVOS_POR_VENTANA and ahora - (t + PASO) < REVISAR_INCOMPLETAS:
            salida.append(t)
        t += PASO
    return salida


def _escala(ds: h5py.Dataset) -> np.ndarray:
    """Valores de una variable con su scale_factor, add_offset y _Unsigned aplicados."""
    datos = ds[()]
    if ds.attrs.get('_Unsigned', b'') in (b'true', 'true'):
        datos = datos.view(np.dtype(datos.dtype.str.replace('i', 'u')))
    datos = datos.astype(np.float64)
    escala = float(np.asarray(ds.attrs.get('scale_factor', 1.0)).ravel()[0])
    desplazamiento = float(np.asarray(ds.attrs.get('add_offset', 0.0)).ravel()[0])
    return datos * escala + desplazamiento


def rayos_de_archivo(contenido: bytes, region: Region = REGION) -> list[tuple[float, float, datetime, int]]:
    """Rayos de un archivo del GLM dentro de la región: latitud, longitud, hora y calidad."""
    with h5py.File(io.BytesIO(contenido), 'r') as f:
        if f['flash_lat'].shape[0] == 0:
            return []
        lat = f['flash_lat'][()].astype(np.float64)
        lon = f['flash_lon'][()].astype(np.float64)
        desde = _escala(f['flash_time_offset_of_first_event'])
        calidad = f['flash_quality_flag'][()].astype(np.int64)
        inicio = J2000 + timedelta(seconds=float(f['product_time'][()]))
    dentro = ((lat >= region.lat_min) & (lat <= region.lat_max)
              & (lon >= region.lon_min) & (lon <= region.lon_max))
    return [
        (float(lat[i]), float(lon[i]), inicio + timedelta(seconds=float(desde[i])), int(calidad[i]))
        for i in np.flatnonzero(dentro)
    ]


def archivos_de_ventana(inicio: datetime) -> list[str]:
    """Claves de los archivos del GLM que empiezan dentro de la ventana."""
    fin = inicio + PASO
    prefijo = f'{fuentes.GLM_PRODUCTO}/{inicio:%Y}/{inicio.timetuple().tm_yday:03d}/{inicio:%H}/'
    return [clave for clave, _ in red.listar(fuentes.GLM_BUCKET, prefijo)
            if inicio <= inicio_de_archivo(clave) < fin]


def armar_ventana(inicio: datetime, claves: list[str], contenidos: list[bytes],
                  region: Region = REGION) -> dict:
    """JSON de una ventana: cada rayo es [latitud, longitud, segundos desde el inicio, calidad]."""
    rayos = []
    for contenido in contenidos:
        for lat, lon, hora, calidad in rayos_de_archivo(contenido, region):
            segundos = int((hora - inicio).total_seconds())
            rayos.append([round(lat, DECIMALES), round(lon, DECIMALES), segundos, calidad])
    rayos.sort(key=lambda r: (r[2], r[0], r[1]))
    return {
        'inicio': iso(inicio),
        'fin': iso(inicio + PASO),
        'archivos': len(claves),
        'archivosEsperados': ARCHIVOS_POR_VENTANA,
        'rayos': rayos,
    }


def armar_indice(ventanas: dict[datetime, dict], ahora: datetime, region: Region = REGION) -> dict:
    """Índice de las ventanas de las últimas HISTORIA, de la más vieja a la más nueva."""
    desde = piso(ahora - HISTORIA)
    lista = [
        {'inicio': iso(t), 'archivos': v['archivos'], 'rayos': v['rayos']}
        for t, v in sorted(ventanas.items()) if t >= desde
    ]
    return {
        'fuente': 'NOAA',
        'satelite': 'GOES-19',
        'producto': fuentes.GLM_PRODUCTO,
        'region': region.json(),
        'pasoMin': int(PASO.total_seconds() // 60),
        'archivosEsperados': ARCHIVOS_POR_VENTANA,
        'generado': iso(ahora),
        'ventanas': lista,
    }


def leer_indice(texto: bytes | None) -> dict[datetime, dict]:
    if not texto:
        return {}
    datos = json.loads(texto)
    return {de_iso(v['inicio']): {'archivos': v['archivos'], 'rayos': v['rayos']}
            for v in datos.get('ventanas', [])}


def correr(ahora: datetime | None = None) -> None:
    ahora = ahora or datetime.now(timezone.utc)
    cred = r2.Credenciales.del_entorno()
    publicadas = leer_indice(r2.leer(cred, CLAVE_INDICE))
    pendientes = ventanas_a_procesar(ahora, {t: v['archivos'] for t, v in publicadas.items()})
    print(f'{len(publicadas)} ventanas publicadas, {len(pendientes)} por armar')
    for inicio in pendientes:
        claves = archivos_de_ventana(inicio)
        if not claves and ahora - (inicio + PASO) < REVISAR_INCOMPLETAS:
            print(f'{iso(inicio)}: sin archivos del GLM todavía')
            continue
        with ThreadPoolExecutor(max_workers=8) as grupo:
            contenidos = list(grupo.map(lambda c: red.pedir(f'{fuentes.GLM_BUCKET}/{c}'), claves))
        ventana = armar_ventana(inicio, claves, contenidos)
        cuerpo = json.dumps(ventana, separators=(',', ':')).encode()
        r2.subir(cred, clave_ventana(inicio), cuerpo, 'application/json', CACHE_VENTANA)
        publicadas[inicio] = {'archivos': ventana['archivos'], 'rayos': len(ventana['rayos'])}
        print(f'{iso(inicio)}: {ventana["archivos"]} archivos, {len(ventana["rayos"])} rayos, '
              f'{len(cuerpo) // 1024} KB')
    indice = armar_indice(publicadas, ahora)
    r2.subir(cred, CLAVE_INDICE, json.dumps(indice, separators=(',', ':')).encode(),
             'application/json', CACHE_INDICE)


if __name__ == '__main__':
    correr()
    sys.exit(0)
