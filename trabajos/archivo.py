"""Archivador diario de la Fase 8: guarda en `tiempogl-crudo` lo que después no se recupera.

Corre cada 6 horas. En cada corrida:

1. Rayos: copia las ventanas de 10 min que publicó el trabajo de rayos y que ya no
   cambian (terminaron hace más de 70 min), recortadas a los rayos a menos de
   RADIO_RAYOS_KM de alguna estación. R2 borra las ventanas publicadas al día, y
   el GLM entero pesa más de 1 GB por día: este recorte es lo que queda.
2. Observaciones de los últimos días cerrados: el dato horario del SMN, los partes
   SYNOP de OGIMET y los METAR del IEM. Un día UTC se da por cerrado 6 h después
   de terminar; el dato horario del SMN, cuando el archivo ya tiene datos.
3. GFS: la corrida entera de las 00 UTC del día, de 16 días, en las 7 estaciones.
   La API de pronósticos pasados llega al día 7, y las corridas enteras de GFS se
   guardan solo unos meses.
4. Probabilidad de lluvia de ECMWF, la que muestra el panel del sitio, con los
   metadatos de la corrida del ensamble. No está en las APIs de archivo.

Todo se guarda tal como vino, salvo el recorte de los rayos. Lo que ya está no se
vuelve a pedir.
"""

from __future__ import annotations

import json
import math
import re
import urllib.error
import urllib.parse
from datetime import date, datetime, timedelta, timezone

from . import crudo, fuentes, pedidos, r2, red
from .estaciones import ESTACIONES

RADIO_RAYOS_KM = 100.0
RADIO_TIERRA_KM = 6371.0
VENTANA_RAYOS = timedelta(minutes=10)
VENTANA_FINAL = timedelta(minutes=70)
DIAS_ATRAS = 4
DIA_CERRADO = timedelta(hours=6)
GFS_LISTA = timedelta(hours=5)
DIAS_GFS = 16
DIAS_PROBABILIDAD = 15
VARIABLES_GFS = ('temperature_2m', 'precipitation', 'wind_speed_10m', 'wind_gusts_10m', 'cape')
DOMINIO_ENSAMBLE_ECMWF = 'ecmwf_ifs025_ensemble'

PATRON_VENTANA = re.compile(r'^rayos/(\d{8}T\d{4}Z)\.json$')


def distancia_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Distancia sobre la esfera (haversine)."""
    f1, f2 = math.radians(lat1), math.radians(lat2)
    df, dl = f2 - f1, math.radians(lon2 - lon1)
    a = math.sin(df / 2) ** 2 + math.cos(f1) * math.cos(f2) * math.sin(dl / 2) ** 2
    return 2 * RADIO_TIERRA_KM * math.asin(math.sqrt(a))


def cerca_de_estacion(lat: float, lon: float, radio_km: float = RADIO_RAYOS_KM) -> bool:
    return any(distancia_km(lat, lon, e.lat, e.lon) <= radio_km for e in ESTACIONES)


def recortar_ventana(ventana: dict) -> dict:
    """La ventana publicada, con solo los rayos cerca de alguna estación."""
    return {
        **ventana,
        'rayos': [r for r in ventana['rayos'] if cerca_de_estacion(r[0], r[1])],
        'recorte': {'radioKm': RADIO_RAYOS_KM, 'estaciones': [e.oaci for e in ESTACIONES]},
    }


def inicio_ventana(clave: str) -> datetime | None:
    m = PATRON_VENTANA.match(clave)
    if not m:
        return None
    return datetime.strptime(m.group(1), '%Y%m%dT%H%MZ').replace(tzinfo=timezone.utc)


def clave_rayos(inicio: datetime) -> str:
    return f'rayos/{inicio:%Y/%m/%d/%H%M}Z.json.gz'


def ventanas_a_copiar(publicadas: list[str], copiadas: set[str], ahora: datetime) -> list[tuple[str, datetime]]:
    """Ventanas publicadas que ya no cambian y que todavía no están en lo crudo."""
    lista = []
    for clave in publicadas:
        inicio = inicio_ventana(clave)
        if inicio is None or inicio + VENTANA_RAYOS > ahora - VENTANA_FINAL:
            continue
        if clave_rayos(inicio) not in copiadas:
            lista.append((clave, inicio))
    return lista


def dias_cerrados(ahora: datetime) -> list[date]:
    """Días UTC que terminaron hace más de DIA_CERRADO, de los últimos DIAS_ATRAS."""
    hoy = ahora.date()
    return [d for d in (hoy - timedelta(days=i) for i in range(1, DIAS_ATRAS + 1))
            if ahora >= datetime(d.year, d.month, d.day, tzinfo=timezone.utc) + timedelta(days=1) + DIA_CERRADO]


def smn_con_datos(cuerpo: bytes) -> bool:
    """El dato horario de un día que todavía no se publicó responde «El archivo no existe»."""
    return b'FECHA' in cuerpo[:200] and len(cuerpo) > 10_000


def pedidos_observaciones(dia: date) -> list[pedidos.Pedido]:
    inicio = datetime(dia.year, dia.month, dia.day)
    fin = inicio + timedelta(hours=23, minutes=59)
    lista = [pedidos.Pedido('smn', pedidos.clave_smn(dia), pedidos.url_smn(dia))]
    lista += [pedidos.Pedido('ogimet', f'ogimet/synop/{e.omm}/diario/{dia.isoformat()}.txt.gz',
                             pedidos.url_ogimet(e.omm, inicio, fin)) for e in ESTACIONES]
    lista.append(pedidos.Pedido('iem', f'iem/metar/diario/{dia.isoformat()}.csv.gz',
                                pedidos.url_iem(pedidos.ESTACIONES_IEM, dia, dia + timedelta(days=1))))
    return lista


def coordenadas() -> dict[str, str]:
    return {
        'latitude': ','.join(f'{e.lat:.4f}' for e in ESTACIONES),
        'longitude': ','.join(f'{e.lon:.4f}' for e in ESTACIONES),
        'elevation': ','.join('nan' for _ in ESTACIONES),
        'cell_selection': 'nearest',
        'timezone': 'GMT',
    }


def url_gfs(corrida: datetime) -> str:
    params = {
        **coordenadas(),
        'hourly': ','.join(VARIABLES_GFS),
        'models': 'gfs_global',
        'run': corrida.strftime('%Y-%m-%dT%H:%M'),
        'forecast_days': str(DIAS_GFS),
    }
    return f'{fuentes.OPEN_METEO_CORRIDA}?{urllib.parse.urlencode(params, safe=",:")}'


def clave_gfs(corrida: datetime) -> str:
    return f'open-meteo/gfs/{corrida:%Y/%m/%d}/{corrida:%H}Z.json.gz'


def corridas_gfs(ahora: datetime) -> list[datetime]:
    """Las corridas de las 00 UTC de hoy (si ya pasó GFS_LISTA) y de los días anteriores."""
    hoy = datetime(ahora.year, ahora.month, ahora.day, tzinfo=timezone.utc)
    lista = [hoy - timedelta(days=i) for i in range(DIAS_ATRAS)]
    return [c for c in lista if ahora >= c + GFS_LISTA]


def url_probabilidad() -> str:
    params = {
        **coordenadas(),
        'hourly': 'precipitation_probability',
        'models': 'ecmwf_ifs',
        'forecast_days': str(DIAS_PROBABILIDAD),
    }
    return f'{fuentes.OPEN_METEO_PRONOSTICO}?{urllib.parse.urlencode(params, safe=",")}'


def url_meta_ensamble() -> str:
    return f'{fuentes.OPEN_METEO_DATOS}/{DOMINIO_ENSAMBLE_ECMWF}/static/meta.json'


def es_json_con_horas(cuerpo: bytes) -> bool:
    """Open-Meteo con varios lugares responde una lista, con uno solo un objeto."""
    try:
        datos = json.loads(cuerpo)
    except ValueError:
        return False
    lista = datos if isinstance(datos, list) else [datos]
    return bool(lista) and all(isinstance(d, dict) and 'hourly' in d for d in lista)


def guardar_si(cred: r2.Credenciales, clave: str, url: str, valido) -> bool:
    bajado = datetime.now(timezone.utc)
    try:
        cuerpo = red.pedir(url)
    except urllib.error.HTTPError as e:
        print(f'{clave}: HTTP {e.code}, queda para otra corrida')
        return False
    except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
        print(f'{clave}: {e}, queda para otra corrida')
        return False
    if not valido(cuerpo):
        print(f'{clave}: todavía sin datos ({len(cuerpo)} bytes)')
        return False
    crudo.guardar(cred, clave, cuerpo, url, bajado)
    print(f'{clave}: {len(cuerpo) // 1024} KB')
    return True


def correr(ahora: datetime | None = None) -> None:
    ahora = ahora or datetime.now(timezone.utc)
    cred = r2.Credenciales.del_entorno()

    # 1. Rayos.
    publicadas = r2.listar(cred, 'rayos/')
    copiadas = crudo.existentes(cred, 'rayos/')
    copiar = ventanas_a_copiar(publicadas, copiadas, ahora)
    total = 0
    for clave, inicio in copiar:
        cuerpo = r2.leer(cred, clave)
        if cuerpo is None:
            continue
        recorte = recortar_ventana(json.loads(cuerpo))
        total += len(recorte['rayos'])
        crudo.guardar(cred, clave_rayos(inicio), json.dumps(recorte, separators=(',', ':')).encode(),
                      f'{fuentes.DESTINO_PUBLICO}/{clave}', ahora)
    print(f'rayos: {len(copiar)} ventanas copiadas, {total} rayos a menos de {RADIO_RAYOS_KM:.0f} km')

    # 2. Observaciones.
    hechos = (crudo.existentes(cred, 'smn/') | crudo.existentes(cred, 'ogimet/')
              | crudo.existentes(cred, 'iem/'))
    for dia in dias_cerrados(ahora):
        for p in pedidos_observaciones(dia):
            if p.clave in hechos:
                continue
            valido = smn_con_datos if p.fuente == 'smn' else (lambda c, f=p.fuente: pedidos.respuesta_valida(f, c))
            guardar_si(cred, p.clave, p.url, valido)

    # 3. GFS.
    hechos_gfs = crudo.existentes(cred, 'open-meteo/gfs/')
    for corrida in corridas_gfs(ahora):
        if clave_gfs(corrida) not in hechos_gfs:
            guardar_si(cred, clave_gfs(corrida), url_gfs(corrida), es_json_con_horas)

    # 4. Probabilidad de lluvia de ECMWF y la corrida del ensamble.
    momento = f'open-meteo/probabilidad/{ahora:%Y/%m/%d/%H%M}Z'
    guardar_si(cred, f'{momento}.json.gz', url_probabilidad(), es_json_con_horas)
    guardar_si(cred, f'{momento}-meta.json.gz', url_meta_ensamble(), lambda c: c.startswith(b'{'))


if __name__ == '__main__':
    correr()
