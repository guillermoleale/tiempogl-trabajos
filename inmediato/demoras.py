"""Fase 9, etapa A: demoras de las fuentes y edad de los rayos publicados.

Cada medición guarda lo que leyó en la carpeta local del estudio (`CRUDO_LOCAL`, como la
Fase 8) y el resumen en `resultados/fase9-etapa-a/`. De acá salen los números que el
estudio fija antes de medir la compuerta:

- GLM: llegada de cada archivo al bucket (`LastModified`) menos el fin del archivo, en
  todo el período, de los archivos del día que guarda `inmediato.glm`.
- Trabajo de rayos: con todo su historial en GitHub, la hora de cada corrida y la última
  ventana que publicó. De ahí la edad de la última ventana que ve quien mira el sitio, que
  relee el índice cada 10 min, y el límite de antigüedad.
- WRF del SMN: llegada de la última salida de cada corrida reciente al bucket y la corrida
  del trabajo `wrf.yml` que la publicó.
- ECMWF IFS: hora de `meta.json` de cada corrida en el bucket S3 de Open-Meteo (S3 borra
  las corridas a los 7 días).
- METAR: hora de recepción en el AWC de NOAA (últimos 7 días) y primera vez que cada parte
  aparece en el archivo del IEM, que es lo que lee el trabajo, vigilándolo cada 2 min.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import re
import subprocess
import time
import urllib.parse
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from trabajos import fuentes, pedidos, rayos, red

from . import s3

UTC = timezone.utc
REPO = 'guillermoleale/tiempogl-trabajos'
PASO_RELECTURA = timedelta(minutes=10)
CACHE_INDICE = timedelta(seconds=60)


def carpeta() -> Path:
    from estudio import local
    destino = local.carpeta() / 'inmediato'
    destino.mkdir(parents=True, exist_ok=True)
    return destino


def de_iso(texto: str) -> datetime:
    return datetime.strptime(texto[:19], '%Y-%m-%dT%H:%M:%S').replace(tzinfo=UTC)


def fin_de_archivo_glm(nombre: str) -> datetime:
    """Hora de fin de un archivo del GLM, leída de su nombre (`_eAAAAJJJHHMMSSd`)."""
    m = re.search(r'_e(\d{4})(\d{3})(\d{2})(\d{2})(\d{2})(\d)', nombre)
    if not m:
        raise ValueError(f'Nombre de archivo del GLM inesperado: {nombre}')
    anio, dia, h, mi, s, d = (int(x) for x in m.groups())
    return (datetime(anio, 1, 1, tzinfo=UTC)
            + timedelta(days=dia - 1, hours=h, minutes=mi, seconds=s, milliseconds=100 * d))


# --- Trabajo de rayos --------------------------------------------------------------

def _gh(ruta: str) -> dict:
    salida = subprocess.run(['gh', 'api', ruta], check=True, capture_output=True, text=True).stdout
    return json.loads(salida)


def bajar_historial(flujo: str) -> list[dict]:
    """Corridas de un flujo de tiempogl-trabajos con el comienzo y el fin de su paso de Python.

    Usa la API de GitHub por `gh`, con la sesión de quien corre el estudio. Guarda lo leído en la
    carpeta local y la próxima vez pide los pasos solo de las corridas nuevas."""
    guardado = carpeta() / f'historial-{flujo}.json'
    previas = {c['id']: c for c in json.loads(guardado.read_text())} if guardado.exists() else {}
    corridas = []
    pagina = 1
    while True:
        datos = _gh(f'repos/{REPO}/actions/workflows/{flujo}/runs?per_page=100&page={pagina}&status=completed')
        lote = datos['workflow_runs']
        if not lote:
            break
        corridas += [{'id': c['id'], 'evento': c['event'], 'creada': c['created_at'],
                      'conclusion': c['conclusion']} for c in lote]
        pagina += 1
    for c in corridas:
        if c['id'] in previas:
            c.update(previas[c['id']])
            continue
        trabajos = _gh(f'repos/{REPO}/actions/runs/{c["id"]}/jobs')['jobs']
        pasos = [p for t in trabajos for p in t.get('steps', []) if p['name'].startswith('Run python -m')]
        if pasos:
            c['paso_inicio'] = pasos[0]['started_at']
            c['paso_fin'] = pasos[0]['completed_at']
            c['paso_conclusion'] = pasos[0]['conclusion']
    corridas.sort(key=lambda c: c['creada'])
    guardado.write_text(json.dumps(corridas))
    return corridas


def publicaciones_rayos(historial: list[dict]) -> list[tuple[datetime, datetime]]:
    """(hora en que subió el índice, fin de la última ventana publicada) de cada corrida exitosa.

    La corrida toma `ahora` al empezar su paso de Python y publica hasta la ventana que terminó
    ESPERA antes (`trabajos.rayos.ventanas_a_procesar`). El índice se sube al final del paso."""
    salida = []
    for c in historial:
        if c.get('paso_conclusion') != 'success' or not c.get('paso_inicio') or not c.get('paso_fin'):
            continue
        ahora = de_iso(c['paso_inicio'])
        salida.append((de_iso(c['paso_fin']), rayos.piso(ahora - rayos.ESPERA)))
    return sorted(salida)


def edades_vistas(publicaciones: list[tuple[datetime, datetime]], paso_min: int = 1) -> list[float]:
    """Edad, en minutos, de la última ventana que ve quien mira el sitio.

    Para cada minuto del período y cada uno de los 10 desfasajes posibles de la relectura del
    sitio (cada 10 min), la edad es la hora menos el fin de la última ventana del índice que el
    sitio leyó en su última relectura, con 60 s de caché del índice."""
    if not publicaciones:
        return []
    subidas = [p[0] for p in publicaciones]
    fines = [p[1] for p in publicaciones]
    # El fin publicado más nuevo hasta cada subida (una corrida atrasada no hace retroceder el índice).
    maximo = []
    actual = None
    for f in fines:
        actual = f if actual is None or f > actual else actual
        maximo.append(actual)
    import bisect
    edades = []
    t = subidas[0] + PASO_RELECTURA + CACHE_INDICE
    fin = subidas[-1]
    while t <= fin:
        for desfasaje in range(10):
            lectura = t - timedelta(minutes=desfasaje) - CACHE_INDICE
            i = bisect.bisect_right(subidas, lectura) - 1
            if i >= 0:
                edades.append((t - maximo[i]).total_seconds() / 60)
        t += timedelta(minutes=paso_min)
    return edades


def percentil(valores: list[float], p: float) -> float:
    ordenados = sorted(valores)
    if not ordenados:
        return math.nan
    k = (len(ordenados) - 1) * p / 100
    i = int(math.floor(k))
    j = min(i + 1, len(ordenados) - 1)
    return ordenados[i] + (ordenados[j] - ordenados[i]) * (k - i)


def limite_de_antiguedad(edades: list[float]) -> int:
    """Percentil 95 de la edad vista, redondeado hacia arriba a 10 min (decidido en el plan)."""
    return int(math.ceil(percentil(edades, 95) / 10) * 10)


# --- WRF ---------------------------------------------------------------------------

def llegadas_wrf(desde: date, hasta: date) -> list[tuple[datetime, datetime | None, int]]:
    """(corrida, llegada de su última salida horaria, salidas) de las corridas entre dos fechas."""
    from trabajos import wrf
    salida = []
    c = datetime(desde.year, desde.month, desde.day, tzinfo=UTC)
    fin = datetime(hasta.year, hasta.month, hasta.day, tzinfo=UTC) + timedelta(days=1)
    while c < fin:
        objetos = s3.listar(fuentes.WRF_BUCKET, wrf.prefijo_corrida(c))
        horarias = [o for o in objetos if wrf.salidas_de_listado([(o[0], o[1])], c)]
        llegada = max((o[2] for o in horarias), default=None) if len(horarias) == wrf.SALIDAS_POR_CORRIDA else None
        salida.append((c, llegada, len(horarias)))
        c += timedelta(hours=6)
    return salida


# --- ECMWF IFS ---------------------------------------------------------------------

def llegadas_ecmwf() -> list[tuple[datetime, datetime]]:
    """(corrida, hora de su `meta.json`) de las corridas de `ecmwf_ifs` que siguen en S3."""
    base = 'data_spatial/ecmwf_ifs/'
    salida = []
    hoy = datetime.now(UTC).date()
    for i in range(10, -1, -1):
        d = hoy - timedelta(days=i)
        for hora in range(0, 24, 6):
            prefijo = f'{base}{d:%Y/%m/%d}/{hora:02d}00Z/meta.json'
            objetos = s3.listar(fuentes.OPEN_METEO_S3, prefijo)
            if objetos:
                salida.append((datetime(d.year, d.month, d.day, hora, tzinfo=UTC), objetos[0][2]))
    return salida


# --- METAR -------------------------------------------------------------------------

def recepciones_awc(estaciones: tuple[str, ...] = ('SAAR', 'SAAV')) -> list[dict]:
    """Partes de los últimos 7 días con su hora de recepción en el AWC, un pedido por estación."""
    salida = []
    for e in estaciones:
        params = {'ids': e, 'format': 'json', 'hours': '168'}
        datos = json.loads(red.pedir(f'{fuentes.AWC_METAR}?{urllib.parse.urlencode(params)}'))
        salida += [{'estacion': d['icaoId'], 'valido': d['reportTime'], 'recibido': d['receiptTime'],
                    'tipo': d.get('metarType'), 'parte': d.get('rawOb')} for d in datos]
        time.sleep(2)
    return salida


def vigilar_iem(destino: Path, hasta: datetime, cada_s: int = 120) -> None:
    """Pide al IEM los partes de SAAR y SAAV de hoy y de ayer cada `cada_s` segundos y anota la
    primera vez que aparece cada uno. Respeta el pedido por segundo del IEM con creces."""
    vistos: set[tuple[str, str]] = set()
    if destino.exists():
        with destino.open() as f:
            vistos = {(r['estacion'], r['valido']) for r in csv.DictReader(f)}
    nuevo = not destino.exists()
    with destino.open('a', newline='') as f:
        escritor = csv.writer(f)
        if nuevo:
            escritor.writerow(['estacion', 'valido', 'visto', 'parte'])
        while datetime.now(UTC) < hasta:
            ahora = datetime.now(UTC)
            hoy = ahora.date()
            try:
                texto = red.pedir(pedidos.url_iem(('SAAR', 'SAAV'), hoy - timedelta(days=1), hoy + timedelta(days=1)),
                                  reintentos=1).decode()
            except Exception as e:  # noqa: BLE001 — se sigue en la próxima vuelta
                print(f'{ahora:%FT%TZ}: {e}', flush=True)
                texto = ''
            for fila in csv.DictReader(io.StringIO(texto)):
                clave = (fila.get('station', ''), fila.get('valid', ''))
                if clave[0] and clave not in vistos and fila.get('metar') not in (None, '', 'M'):
                    vistos.add(clave)
                    escritor.writerow([clave[0], clave[1], ahora.strftime('%Y-%m-%dT%H:%M:%SZ'), fila['metar']])
            f.flush()
            time.sleep(cada_s)


def main() -> None:
    argumentos = argparse.ArgumentParser(description='Demoras de las fuentes de la Fase 9')
    argumentos.add_argument('accion', choices=['vigilar-iem'])
    argumentos.add_argument('--hasta', required=True, help='AAAA-MM-DDTHH:MM, UTC')
    a = argumentos.parse_args()
    hasta = datetime.strptime(a.hasta, '%Y-%m-%dT%H:%M').replace(tzinfo=UTC)
    vigilar_iem(carpeta() / 'iem-vigilado.csv', hasta)


if __name__ == '__main__':
    main()
