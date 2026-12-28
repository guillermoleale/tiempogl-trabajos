"""Fase 9, etapa A: pasado del GLM, recortado a 600 km de Rosario Aero, en el crudo.

Por cada día UTC lista los archivos del GLM del GOES-East del día (GOES-16 hasta el
06/04/2025, GOES-19 desde el 07/04/2025), baja cada uno entero y lee sus rayos con
`trabajos.rayos.rayos_de_archivo`, la misma función del trabajo de rayos: centro, hora
del primer evento y marca de calidad, sin filtrar por calidad. Leer por rangos no
conviene: los rayos están repartidos por todo el archivo (`docs/spike.md`, punto 20).

Guarda un archivo por día en `tiempogl-crudo`, `glm/AAAA/MM/DD.json.gz`:

- `archivos`: cada archivo del día, con su nombre y la fecha de llegada al bucket
  (`LastModified`). Con eso se arman las ventanas de 10 min como el trabajo de rayos
  (cada archivo va a la ventana de su hora de inicio) y se sabe qué archivo ya estaba a
  la hora de cada cálculo.
- `rayos`: los que están a menos de RADIO_KM de Rosario Aero, como
  `[archivo, latitud, longitud, segundos, calidad]`. Latitud, longitud y segundos son los
  de las ventanas publicadas: 4 decimales y segundos enteros desde el inicio de la ventana
  de 10 min del archivo, con la misma cuenta que `trabajos.rayos.armar_ventana`.
- `fallidos`: archivos que no se pudieron bajar o leer.

No es lo crudo «tal como vino»: el GLM entero pesa de 1,5 a 2 TB desde 2024 y NOAA lo
conserva. Es un recorte, como el de los rayos del archivador.
"""

from __future__ import annotations

import argparse
import calendar
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone

import numpy as np

from trabajos import crudo, fuentes, r2, red, rayos
from trabajos.estaciones import POR_OACI

from . import s3

INICIO = date(2024, 2, 1)
CAMBIO_GOES19 = date(2025, 4, 7)
CENTRO = POR_OACI['SAAR']
RADIO_KM = 600.0
RADIO_TIERRA_KM = 6371.0
DECIMALES = rayos.DECIMALES
HILOS = 16
PROCESOS = 4


def satelite(dia: date) -> tuple[str, str]:
    """Nombre y bucket del GOES-East de ese día."""
    if dia < CAMBIO_GOES19:
        return 'GOES-16', fuentes.GLM_BUCKET_GOES16
    return 'GOES-19', fuentes.GLM_BUCKET


def clave(dia: date) -> str:
    return f'glm/{dia:%Y/%m/%d}.json.gz'


def distancia_km(lat: np.ndarray, lon: np.ndarray, lat0: float, lon0: float) -> np.ndarray:
    """Distancia sobre la esfera (haversine), vectorizada."""
    f1, f2 = math.radians(lat0), np.radians(lat)
    df, dl = f2 - f1, np.radians(lon - lon0)
    a = np.sin(df / 2) ** 2 + math.cos(f1) * np.cos(f2) * np.sin(dl / 2) ** 2
    return 2 * RADIO_TIERRA_KM * np.arcsin(np.sqrt(a))


def recortar(lista: list[tuple[float, float, datetime, int]], inicio_ventana: datetime) -> list[list]:
    """Rayos a menos de RADIO_KM del centro: [lat, lon, segundos desde el inicio de la ventana,
    calidad], con los redondeos de `trabajos.rayos.armar_ventana`."""
    if not lista:
        return []
    lat = np.array([r[0] for r in lista])
    lon = np.array([r[1] for r in lista])
    dentro = distancia_km(lat, lon, CENTRO.lat, CENTRO.lon) <= RADIO_KM
    salida = []
    for i in np.flatnonzero(dentro):
        la, lo, hora, calidad = lista[i]
        segundos = int((hora - inicio_ventana).total_seconds())
        salida.append([round(la, DECIMALES), round(lo, DECIMALES), segundos, calidad])
    return salida


def ventana(datos: dict, inicio: datetime) -> list[list]:
    """Rayos de la ventana de 10 min que empieza en `inicio`, con la forma de las ventanas
    publicadas: [latitud, longitud, segundos desde el inicio, calidad], con la misma cuenta y el
    mismo orden que `trabajos.rayos.armar_ventana`. Cada archivo va a la ventana de su hora de
    inicio."""
    fin = inicio + rayos.PASO
    dentro = {i for i, (nombre, _) in enumerate(datos['archivos'])
              if inicio <= rayos.inicio_de_archivo(nombre) < fin}
    salida = [[lat, lon, segundos, calidad] for i, lat, lon, segundos, calidad in datos['rayos'] if i in dentro]
    salida.sort(key=lambda r: (r[2], r[0], r[1]))
    return salida


def listar_dia(bucket: str, dia: date) -> list[tuple[str, int, datetime]]:
    juliano = dia.timetuple().tm_yday
    objetos = []
    for hora in range(24):
        objetos += s3.listar(bucket, f'{fuentes.GLM_PRODUCTO}/{dia:%Y}/{juliano:03d}/{hora:02d}/')
    return objetos


def armar_dia(dia: date, objetos: list[tuple[str, int, datetime]] | None = None) -> dict:
    """Los rayos del día cerca de Rosario. `objetos` limita los archivos (las pruebas lo usan)."""
    nombre_sat, bucket = satelite(dia)
    if objetos is None:
        objetos = listar_dia(bucket, dia)

    def leer(objeto: tuple[str, int, datetime]) -> list[list] | None:
        try:
            contenido = red.pedir(f'{bucket}/{objeto[0]}')
            return recortar(rayos.rayos_de_archivo(contenido), rayos.piso(rayos.inicio_de_archivo(objeto[0])))
        except Exception as e:  # noqa: BLE001 — un archivo roto no frena el día; queda anotado
            print(f'{objeto[0]}: {e}', flush=True)
            return None

    with ThreadPoolExecutor(max_workers=HILOS) as hilos:
        leidos = list(hilos.map(leer, objetos))
    archivos, lista, fallidos = [], [], []
    for i, (objeto, rayos_archivo) in enumerate(zip(objetos, leidos)):
        nombre = objeto[0].rsplit('/', 1)[-1]
        archivos.append([nombre, objeto[2].strftime('%Y-%m-%dT%H:%M:%SZ')])
        if rayos_archivo is None:
            fallidos.append(i)
            continue
        lista += [[i, *r] for r in rayos_archivo]
    return {
        'dia': dia.isoformat(),
        'satelite': nombre_sat,
        'producto': fuentes.GLM_PRODUCTO,
        'bucket': bucket,
        'recorte': {'centro': CENTRO.oaci, 'lat': CENTRO.lat, 'lon': CENTRO.lon, 'radioKm': RADIO_KM},
        'archivos': archivos,
        'rayos': lista,
        'fallidos': fallidos,
    }


def procesar_dia(dia: date) -> str:
    """Arma y guarda un día. Corre en otro proceso."""
    cred = r2.Credenciales.del_entorno()
    inicio = datetime.now(timezone.utc)
    datos = armar_dia(dia)
    cuerpo = json.dumps(datos, separators=(',', ':')).encode()
    crudo.guardar(cred, clave(dia), cuerpo, f'{datos["bucket"]}/{fuentes.GLM_PRODUCTO}', inicio)
    segundos = (datetime.now(timezone.utc) - inicio).total_seconds()
    return (f'{dia}: {datos["satelite"]}, {len(datos["archivos"])} archivos, {len(datos["fallidos"])} fallidos, '
            f'{len(datos["rayos"])} rayos, {len(cuerpo) // 1024} KB, {segundos:.0f} s')


def dias_del_mes(mes: str, hoy: date) -> list[date]:
    """Días del mes `AAAA-MM` desde INICIO, ya terminados antes de hoy."""
    anio, m = (int(x) for x in mes.split('-'))
    ultimo = calendar.monthrange(anio, m)[1]
    return [d for d in (date(anio, m, i) for i in range(1, ultimo + 1)) if INICIO <= d < hoy]


def correr(meses: list[str]) -> None:
    cred = r2.Credenciales.del_entorno()
    hoy = datetime.now(timezone.utc).date()
    hechos = crudo.existentes(cred, 'glm/')
    dias = [d for mes in meses for d in dias_del_mes(mes, hoy) if clave(d) not in hechos]
    print(f'{len(dias)} días por armar', flush=True)
    fallas = 0
    with ProcessPoolExecutor(max_workers=PROCESOS) as procesos:
        for dia, tarea in [(d, procesos.submit(procesar_dia, d)) for d in dias]:
            try:
                print(tarea.result(), flush=True)
            except Exception as e:  # noqa: BLE001 — el día queda para otra corrida
                print(f'{dia}: {e}, queda para otra corrida', flush=True)
                fallas += 1
    if fallas:
        sys.exit(1)


if __name__ == '__main__':
    argumentos = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    argumentos.add_argument('meses', nargs='+', help='meses AAAA-MM')
    correr(argumentos.parse_args().meses)
