"""Fase 9, etapa A: lluvia de las primeras horas de cada corrida pasada del WRF del SMN.

Es la entrada del WRF en la referencia de modelos de la compuerta. Por cada corrida
(00, 06, 12 y 18 UTC) desde el 01/02/2024, lee por rangos la lluvia de la hora previa
(`PP`) de las salidas horarias 1 a HORAS y guarda el valor de la celda de cada una de las
7 estaciones, con la fecha de llegada de cada salida al bucket. Un archivo por corrida en
`tiempogl-crudo`, `smn/wrf/pp-estaciones/AAAA/MM/DD/HHZ.json.gz`.

La celda es la que usa el sitio: la que contiene al punto en la grilla Lambert del WRF
(`src/layers/rejilla.ts`, `celdaEn`). El bloque de `PP` de cada salida es uno solo, de
1,5 MB comprimido, así que no se puede leer solo la celda: se lee el bloque entero.
"""

from __future__ import annotations

import argparse
import calendar
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import date, datetime, timedelta, timezone

import h5py
import numpy as np

from trabajos import crudo, fuentes, r2, red, wrf
from trabajos.estaciones import ESTACIONES

from . import s3

INICIO = date(2024, 2, 1)
HORAS = range(1, 25)
# h5py no lee en paralelo dentro de un proceso: cada salida va en un proceso aparte.
PROCESOS = 12
PREFIJO = 'smn/wrf/pp-estaciones/'


def clave(corrida: datetime) -> str:
    return f'{PREFIJO}{corrida:%Y/%m/%d}/{corrida:%H}Z.json.gz'


def _tangente(fi: float) -> float:
    return math.tan(math.pi / 4 + fi / 2)


def a_metros(rejilla: wrf.Rejilla, lat: float, lon: float) -> tuple[float, float]:
    """Lambert conforme sobre una esfera: la misma cuenta que `src/layers/lambert.ts` del sitio."""
    f1, f2 = (math.radians(p) for p in rejilla.paralelos)
    if abs(f1 - f2) < 1e-10:
        n = math.sin(f1)
    else:
        n = math.log(math.cos(f1) / math.cos(f2)) / math.log(_tangente(f2) / _tangente(f1))
    rf = rejilla.radio_tierra * math.cos(f1) * _tangente(f1) ** n / n

    def rho(la: float) -> float:
        return rf / _tangente(math.radians(la)) ** n

    dif = ((lon - rejilla.meridiano_central + 180) % 360 + 360) % 360 - 180
    theta = n * math.radians(dif)
    return rho(lat) * math.sin(theta), rho(rejilla.latitud_origen) - rho(lat) * math.cos(theta)


def celda(rejilla: wrf.Rejilla, lat: float, lon: float) -> tuple[int, int] | None:
    """Columna y fila de la celda que contiene al punto, como `celdaEn` del sitio."""
    x, y = a_metros(rejilla, lat, lon)
    i = round((x - rejilla.x0) / rejilla.dx)
    j = round((y - rejilla.y0) / rejilla.dy)
    if not (0 <= i < rejilla.nx and 0 <= j < rejilla.ny):
        return None
    return i, j


def leer_salida(url: str, largo: int) -> tuple[wrf.Rejilla, np.ndarray | None]:
    """Grilla y `PP` de una salida horaria. None si la salida no trae `PP` (pasó una vez, en la
    corrida del 19/10/2026 a las 12 UTC): volver a pedirla no lo arregla."""
    archivo = red.ArchivoRemoto(url, largo)
    with h5py.File(archivo, 'r') as f:
        rejilla = wrf.leer_rejilla(f)
        if 'PP' not in f:
            return rejilla, None
        pp = f['PP'][()]
    valores = np.asarray(pp, dtype=np.float64).reshape(rejilla.ny, rejilla.nx)
    valores[~np.isfinite(valores) | (valores >= wrf.RELLENO_SMN)] = np.nan
    return rejilla, valores


def armar_corrida(corrida: datetime) -> dict | None:
    objetos = s3.listar(fuentes.WRF_BUCKET, wrf.prefijo_corrida(corrida))
    salidas = wrf.salidas_de_listado([(c, t) for c, t, _ in objetos], corrida)
    llegadas = {c: f for c, _, f in objetos}
    horas = [h for h in HORAS if h in salidas]
    if not horas:
        return None

    urls = [f'{fuentes.WRF_BUCKET}/{salidas[h][0]}' for h in horas]
    largos = [salidas[h][1] for h in horas]
    with ProcessPoolExecutor(max_workers=PROCESOS) as procesos:
        leidas = dict(zip(horas, procesos.map(leer_salida, urls, largos)))
    rejilla = leidas[horas[0]][0]
    celdas = {}
    for e in ESTACIONES:
        c = celda(rejilla, e.lat, e.lon)
        if c is not None:
            celdas[e.oaci] = {'i': c[0], 'j': c[1]}
    pp = {}
    for oaci, c in celdas.items():
        serie = []
        for h in HORAS:
            v = leidas[h][1][c['j'], c['i']] if h in leidas and leidas[h][1] is not None else np.nan
            serie.append(None if np.isnan(v) else round(float(v), 3))
        pp[oaci] = serie
    return {
        'corrida': corrida.strftime('%Y-%m-%dT%H:%M:%SZ'),
        'fuente': 'SMN · WRF determinístico 4 km, datos abiertos en AWS',
        'variable': 'PP',
        'unidad': 'mm',
        'horas': list(HORAS),
        'salidasEnBucket': len(salidas),
        'salidasSinPP': [h for h in horas if leidas[h][1] is None],
        'llegadas': {str(h): llegadas[salidas[h][0]].strftime('%Y-%m-%dT%H:%M:%SZ') for h in sorted(salidas)},
        'celdas': celdas,
        'pp': pp,
    }


def corridas_del_mes(mes: str, ahora: datetime) -> list[datetime]:
    anio, m = (int(x) for x in mes.split('-'))
    inicio = datetime(anio, m, 1, tzinfo=timezone.utc)
    fin = inicio + timedelta(days=calendar.monthrange(anio, m)[1])
    salida = []
    c = inicio
    while c < fin:
        if c.date() >= INICIO and c <= ahora - timedelta(hours=24):
            salida.append(c)
        c += timedelta(hours=6)
    return salida


def correr(meses: list[str]) -> None:
    cred = r2.Credenciales.del_entorno()
    ahora = datetime.now(timezone.utc)
    hechos = crudo.existentes(cred, PREFIJO)
    pendientes = [c for mes in meses for c in corridas_del_mes(mes, ahora) if clave(c) not in hechos]
    print(f'{len(pendientes)} corridas por leer', flush=True)
    fallas = 0
    for corrida in pendientes:
        inicio = datetime.now(timezone.utc)
        try:
            datos = armar_corrida(corrida)
        except Exception as e:  # noqa: BLE001 — la corrida queda para otra vez
            print(f'{corrida:%Y-%m-%dT%H}Z: {e}, queda para otra corrida', flush=True)
            fallas += 1
            continue
        if datos is None:
            datos = {'corrida': corrida.strftime('%Y-%m-%dT%H:%M:%SZ'), 'salidasEnBucket': 0}
        cuerpo = json.dumps(datos, separators=(',', ':')).encode()
        crudo.guardar(cred, clave(corrida), cuerpo, f'{fuentes.WRF_BUCKET}/{wrf.prefijo_corrida(corrida)}', inicio)
        segundos = (datetime.now(timezone.utc) - inicio).total_seconds()
        print(f'{corrida:%Y-%m-%dT%H}Z: {datos["salidasEnBucket"]} salidas en el bucket, {segundos:.0f} s', flush=True)
    if fallas:
        sys.exit(1)


if __name__ == '__main__':
    argumentos = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    argumentos.add_argument('meses', nargs='+', help='meses AAAA-MM')
    correr(argumentos.parse_args().meses)
