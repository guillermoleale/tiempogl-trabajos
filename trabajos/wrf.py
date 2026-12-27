"""Pronóstico WRF determinístico del SMN (4 km) para el selector de modelos del sitio.

Cada corrida:
1. Busca la corrida más nueva del SMN que ya tiene sus 73 salidas horarias (0 a
   72 h). Lo decide por los archivos que hay en el bucket, no por la hora.
2. Si esa corrida ya está publicada en `wrf/ultimo.json`, termina.
3. Por cada hora de 1 a 72 lee por rangos la lluvia de la hora previa (`PP`) y la
   temperatura a 2 m (`T2`). La hora 0 no se publica: su `PP` es 0 en todo el
   dominio, porque no hay hora previa.
4. Guarda cada variable de cada hora en la misma grilla del SMN: Lambert conforme,
   999 × 1249 celdas de 4 km. No reproyecta, no interpola y no promedia. Cada
   valor se redondea a centésimas y se guarda como entero de 16 bits; el archivo
   va comprimido con gzip.
5. Escribe el índice `wrf/ultimo.json` al final, cuando ya subieron todas las horas.

Formato de cada archivo, antes de comprimir:
- 4 bytes: largo de la cabecera, entero sin signo little-endian.
- La cabecera: JSON en UTF-8, con la grilla, la proyección, la escala y la marca
  de celda sin dato.
- Los valores: un entero de 16 bits con signo por celda, fila por fila de sur a
  norte y cada fila de oeste a este. Primero va el byte bajo de todas las celdas
  y después el alto: así gzip comprime mejor.

El modelo propio en el mapa (`trabajos.propio_mapa`) usa la misma forma con la grilla
en grados: `proyeccion` es `{"tipo": "latlon"}`, `x0` y `y0` son la longitud y la
latitud del centro de la primera celda, y `dx` y `dy` el paso en grados.
"""

from __future__ import annotations

import gzip
import json
import struct
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import h5py
import numpy as np

from . import fuentes, r2, red

HORAS = range(1, 73)
SALIDAS_POR_CORRIDA = 73
PASO_CORRIDAS = timedelta(hours=6)
# Corridas que se miran hacia atrás, de la más nueva a la más vieja.
CORRIDAS_A_MIRAR = 4

ESCALA = 0.01
SIN_DATO = -32768
FORMATO = 'tiempogl-rejilla-1'
# El SMN marca las celdas sin dato con este valor (`_FillValue`).
RELLENO_SMN = 1e20

# Variable del sitio (nombre de Open-Meteo) → variable del SMN y su unidad.
VARIABLES = {
    'precipitation': ('PP', 'mm'),
    'temperature_2m': ('T2', '°C'),
}

CLAVE_INDICE = 'wrf/ultimo.json'
CACHE_INDICE = 'public, max-age=300'
# Cada archivo queda fijo a su corrida y su hora: no cambia nunca.
CACHE_ARCHIVO = 'public, max-age=259200, immutable'
TIPO_ARCHIVO = 'application/octet-stream'

PROCESOS = 6
SUBIDAS = 8


def iso(t: datetime) -> str:
    return t.astimezone(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def de_iso(texto: str) -> datetime:
    return datetime.strptime(texto, '%Y-%m-%dT%H:%M:%SZ').replace(tzinfo=timezone.utc)


def prefijo_corrida(corrida: datetime) -> str:
    return f'DATA/WRF/DET/{corrida:%Y/%m/%d/%H}/WRFDETAR_01H_{corrida:%Y%m%d_%H}_'


def clave_archivo(corrida: datetime, validez: datetime, variable: str) -> str:
    """`wrf/AAAA/MM/DD/HHMMZ/AAAA-MM-DDTHHMM/{variable}.gz`, como los archivos de Open-Meteo."""
    return f'wrf/{corrida:%Y/%m/%d/%H%M}Z/{validez:%Y-%m-%dT%H%M}/{variable}.gz'


def corridas_candidatas(ahora: datetime) -> list[datetime]:
    """Horas de corrida que pueden estar completas, de la más nueva a la más vieja."""
    ultima = ahora.astimezone(timezone.utc).replace(minute=0, second=0, microsecond=0)
    ultima -= timedelta(hours=ultima.hour % 6)
    return [ultima - i * PASO_CORRIDAS for i in range(CORRIDAS_A_MIRAR)]


def salidas_de_listado(claves: list[tuple[str, int]], corrida: datetime) -> dict[int, tuple[str, int]]:
    """Salidas horarias de una corrida en un listado del bucket, por hora de pronóstico."""
    prefijo = prefijo_corrida(corrida)
    salidas = {}
    for clave, largo in claves:
        resto = clave[len(prefijo):] if clave.startswith(prefijo) else ''
        if len(resto) == 6 and resto.endswith('.nc') and resto[:3].isdigit():
            salidas[int(resto[:3])] = (clave, largo)
    return salidas


def corrida_completa(salidas: dict[int, tuple[str, int]]) -> bool:
    return all(h in salidas for h in range(SALIDAS_POR_CORRIDA))


def buscar_corrida(ahora: datetime) -> tuple[datetime, dict[int, tuple[str, int]]] | None:
    """La corrida más nueva con todas sus salidas horarias, o None."""
    for corrida in corridas_candidatas(ahora):
        salidas = salidas_de_listado(red.listar(fuentes.WRF_BUCKET, prefijo_corrida(corrida)), corrida)
        if corrida_completa(salidas):
            return corrida, salidas
        print(f'{iso(corrida)}: {len(salidas)} de {SALIDAS_POR_CORRIDA} salidas')
    return None


@dataclass(frozen=True)
class Rejilla:
    """Grilla del WRF: centro de la primera celda, paso y proyección, leídos del archivo."""
    nx: int
    ny: int
    x0: float
    y0: float
    dx: float
    dy: float
    paralelos: tuple[float, float]
    meridiano_central: float
    latitud_origen: float
    radio_tierra: float

    def json(self) -> dict:
        return {
            'nx': self.nx, 'ny': self.ny, 'x0': self.x0, 'y0': self.y0, 'dx': self.dx, 'dy': self.dy,
            'proyeccion': {
                'tipo': 'lambert_conformal_conic',
                'paralelos': list(self.paralelos),
                'meridianoCentral': self.meridiano_central,
                'latitudOrigen': self.latitud_origen,
                'radioTierra': self.radio_tierra,
            },
        }


def _numero(valor) -> float:
    return float(np.asarray(valor).reshape(-1)[0])


def leer_rejilla(f: h5py.File) -> Rejilla:
    x = f['x'][()].astype(np.float64)
    y = f['y'][()].astype(np.float64)
    dx, dy = np.diff(x), np.diff(y)
    if not (np.allclose(dx, dx[0]) and np.allclose(dy, dy[0])):
        raise ValueError('La grilla del WRF no tiene paso fijo')
    lcc = f['Lambert_Conformal'].attrs
    if lcc['grid_mapping_name'] not in (b'lambert_conformal_conic', 'lambert_conformal_conic'):
        raise ValueError('El WRF no viene en Lambert conforme')
    paralelos = np.asarray(lcc['standard_parallel'], dtype=np.float64).reshape(-1)
    return Rejilla(
        nx=len(x), ny=len(y), x0=float(x[0]), y0=float(y[0]), dx=float(dx[0]), dy=float(dy[0]),
        paralelos=(float(paralelos[0]), float(paralelos[-1])),
        meridiano_central=_numero(lcc['longitude_of_central_meridian']),
        latitud_origen=_numero(lcc['latitude_of_projection_origin']),
        radio_tierra=_numero(lcc['earth_radius']),
    )


def leer_variables(f: h5py.File, rejilla: Rejilla) -> dict[str, np.ndarray]:
    """Valores de cada variable, tal como están en el archivo. Sin dato: NaN."""
    salida = {}
    for variable, (nombre, _) in VARIABLES.items():
        datos = f[nombre][()]
        if datos.shape != (1, rejilla.ny, rejilla.nx):
            raise ValueError(f'{nombre} tiene forma {datos.shape}')
        valores = datos[0].astype(np.float64)
        valores[~np.isfinite(valores) | (valores >= RELLENO_SMN)] = np.nan
        salida[variable] = valores
    return salida


def codificar(valores: np.ndarray) -> tuple[bytes, int]:
    """Enteros de 16 bits en centésimas, bytes bajos primero. Devuelve también cuántas
    celdas quedaron sin dato por estar fuera del rango de 16 bits."""
    escalados = np.round(valores / ESCALA)
    fuera = np.isfinite(escalados) & ((escalados < -32767) | (escalados > 32767))
    enteros = np.where(np.isfinite(escalados) & ~fuera, escalados, SIN_DATO).astype('<i2')
    planos = enteros.reshape(-1).view(np.uint8).reshape(-1, 2).T
    return planos.tobytes(), int(fuera.sum())


def decodificar(datos: bytes, nx: int, ny: int) -> np.ndarray:
    """Inversa de `codificar`: valores en las unidades del SMN, NaN sin dato."""
    planos = np.frombuffer(datos, dtype=np.uint8).reshape(2, -1)
    enteros = planos.T.copy().view('<i2').reshape(ny, nx)
    valores = enteros.astype(np.float64) * ESCALA
    valores[enteros == SIN_DATO] = np.nan
    return valores


def armar_archivo(cabecera: dict, valores: np.ndarray) -> bytes:
    datos, fuera = codificar(valores)
    cabecera = {**cabecera, 'fueraDeRango': fuera}
    texto = json.dumps(cabecera, ensure_ascii=False, separators=(',', ':')).encode()
    return gzip.compress(struct.pack('<I', len(texto)) + texto + datos, compresslevel=9, mtime=0)


def leer_archivo(contenido: bytes) -> tuple[dict, np.ndarray]:
    crudo = gzip.decompress(contenido)
    (largo,) = struct.unpack_from('<I', crudo)
    cabecera = json.loads(crudo[4:4 + largo])
    valores = decodificar(crudo[4 + largo:], cabecera['nx'], cabecera['ny'])
    return cabecera, valores


def armar_cabecera(rejilla: Rejilla, corrida: datetime, validez: datetime, variable: str) -> dict:
    nombre, unidad = VARIABLES[variable]
    return {
        'formato': FORMATO,
        'fuente': 'SMN · WRF determinístico 4 km',
        'variable': variable,
        'variableSmn': nombre,
        'unidad': unidad,
        'corrida': iso(corrida),
        'validez': iso(validez),
        **rejilla.json(),
        'escala': ESCALA,
        'sinDato': SIN_DATO,
    }


def procesar_hora(corrida: datetime, hora: int, clave: str, largo: int) -> dict[str, bytes]:
    """Lee una salida horaria y arma el archivo de cada variable. Corre en otro proceso."""
    archivo = red.ArchivoRemoto(f'{fuentes.WRF_BUCKET}/{clave}', largo)
    with h5py.File(archivo, 'r') as f:
        rejilla = leer_rejilla(f)
        variables = leer_variables(f, rejilla)
    validez = corrida + timedelta(hours=hora)
    return {v: armar_archivo(armar_cabecera(rejilla, corrida, validez, v), valores)
            for v, valores in variables.items()}


def armar_indice(corrida: datetime, ahora: datetime) -> dict:
    return {
        'fuente': 'SMN · WRF determinístico 4 km, datos abiertos en AWS',
        'licencia': 'CC BY 2.5 AR',
        'corrida': iso(corrida),
        'publicada': iso(ahora),
        'horas': [iso(corrida + timedelta(hours=h)) for h in HORAS],
        'variables': list(VARIABLES),
    }


def corrida_publicada(texto: bytes | None) -> datetime | None:
    if texto is None:
        return None
    return de_iso(json.loads(texto)['corrida'])


def correr(ahora: datetime | None = None) -> None:
    ahora = ahora or datetime.now(timezone.utc)
    cred = r2.Credenciales.del_entorno()
    encontrada = buscar_corrida(ahora)
    if encontrada is None:
        print('Ninguna corrida reciente está completa')
        return
    corrida, salidas = encontrada
    publicada = corrida_publicada(r2.leer(cred, CLAVE_INDICE))
    if publicada is not None and publicada >= corrida:
        print(f'{iso(corrida)}: ya publicada')
        return
    print(f'{iso(corrida)}: publicando {len(HORAS)} horas')

    subidas: list = []
    with ProcessPoolExecutor(max_workers=PROCESOS) as procesos, ThreadPoolExecutor(max_workers=SUBIDAS) as hilos:
        tareas = {h: procesos.submit(procesar_hora, corrida, h, *salidas[h]) for h in HORAS}
        for hora, tarea in tareas.items():
            validez = corrida + timedelta(hours=hora)
            for variable, cuerpo in tarea.result().items():
                clave = clave_archivo(corrida, validez, variable)
                subidas.append(hilos.submit(r2.subir, cred, clave, cuerpo, TIPO_ARCHIVO, CACHE_ARCHIVO))
            print(f'+{hora:02d} h listo')
        for subida in subidas:
            subida.result()

    indice = armar_indice(corrida, datetime.now(timezone.utc))
    r2.subir(cred, CLAVE_INDICE, json.dumps(indice, separators=(',', ':')).encode(),
             'application/json', CACHE_INDICE)
    print(f'{iso(corrida)}: publicada')


if __name__ == '__main__':
    correr()
    sys.exit(0)
