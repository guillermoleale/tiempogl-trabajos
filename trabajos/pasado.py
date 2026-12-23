"""Bajada del pasado para la etapa A de la Fase 8: pronósticos y observaciones desde 2024.

Guarda en el bucket privado `tiempogl-crudo`, tal como vienen:

- Open-Meteo, pronósticos pasados: lo que cada modelo pronosticaba de 1 a 7 días
  antes (`*_previous_day1` … `*_previous_day7`), hora por hora, en las 7 estaciones.
  Un pedido por modelo, estación y año. Con `elevation=nan` y `cell_selection=nearest`,
  como el panel del sitio: la celda más cercana, sin corregir por altura.
- SMN: el dato horario de cada día.
- OGIMET: los partes SYNOP de cada estación, por mes.
- IEM: los partes METAR de las 7 estaciones, por año.

Retoma donde quedó: lo que ya está en el bucket no se vuelve a pedir. Cada corrida
pide como mucho LIMITE_CORRIDA llamadas a Open-Meteo, y entre todas las corridas de
un día UTC no se pasa de LIMITE_DIA (el plan gratuito pide menos de 10.000 por día,
5.000 por hora y 600 por minuto). Si Open-Meteo responde 429, la corrida para.
"""

from __future__ import annotations

import calendar
import json
import time
import urllib.error
import urllib.parse
from datetime import date, datetime, timedelta, timezone

from . import crudo, fuentes, r2, red
from .pedidos import ESTACIONES_IEM, Pedido, clave_smn, respuesta_valida, url_iem, url_ogimet, url_smn
from .estaciones import ESTACIONES, Estacion

INICIO = date(2024, 2, 1)
FIN = date(2026, 12, 22)

# Primer día que se pide de cada modelo: antes no hay datos (revisado el 23/12/2026).
MODELOS: dict[str, date] = {
    'ecmwf_ifs025': INICIO,
    'ecmwf_ifs': date(2025, 10, 1),
    'ecmwf_aifs025_single': date(2025, 1, 1),
    'gfs_global': INICIO,
    'icon_global': INICIO,
    'gem_global': INICIO,
    'jma_gsm': INICIO,
    'meteofrance_arpege_world': INICIO,
    'ukmo_global_deterministic_10km': date(2024, 10, 1),
    'cma_grapes_global': INICIO,
}
VARIABLES_BASE = ('temperature_2m', 'precipitation', 'wind_speed_10m')
# Ráfagas y CAPE solo donde hay partes METAR todo el día para verificarlas.
VARIABLES_METAR = VARIABLES_BASE + ('wind_gusts_10m', 'cape')
HORIZONTES = range(1, 8)

LIMITE_DIA = 9000
LIMITE_CORRIDA = 2500
LLAMADAS_POR_MINUTO = 400
SMN_POR_CORRIDA = 400
OGIMET_POR_CORRIDA = 40
PAUSA_SMN_S = 1.0
PAUSA_OGIMET_S = 10.0
PAUSA_IEM_S = 2.0
# Open-Meteo va primero: es lo que tiene límite por día. Las observaciones siguen
# hasta este tiempo, para terminar antes del límite de 55 min del flujo.
TIEMPO_CORRIDA_S = 45 * 60
# Un pedido de un año puede tardar 3 min: no se empieza otro después de este tiempo.
TIEMPO_OPEN_METEO_S = 40 * 60
ESPERA_OPEN_METEO_S = 180


def tramos_anuales(desde: date, hasta: date) -> list[tuple[date, date]]:
    """Corta [desde, hasta] en tramos que no cruzan de año."""
    tramos = []
    inicio = desde
    while inicio <= hasta:
        fin = min(date(inicio.year, 12, 31), hasta)
        tramos.append((inicio, fin))
        inicio = fin + timedelta(days=1)
    return tramos


def costo_open_meteo(series: int, desde: date, hasta: date, lugares: int = 1) -> float:
    """Llamadas que cuenta Open-Meteo: más de 10 series o de 14 días pesan en proporción.

    Medido con la cabecera X-RateLimit-Cost: un año de 21 series cuenta 55 llamadas.
    """
    dias = (hasta - desde).days + 1
    return lugares * max(1.0, series / 10) * max(1.0, dias / 14)


def variables(estacion: Estacion) -> list[str]:
    base = VARIABLES_METAR if estacion.metar_completo else VARIABLES_BASE
    return [f'{v}_previous_day{h}' for v in base for h in HORIZONTES]


def url_anteriores(modelo: str, estacion: Estacion, desde: date, hasta: date) -> str:
    params = {
        'latitude': f'{estacion.lat:.4f}',
        'longitude': f'{estacion.lon:.4f}',
        'hourly': ','.join(variables(estacion)),
        'models': modelo,
        'start_date': desde.isoformat(),
        'end_date': hasta.isoformat(),
        'timezone': 'GMT',
        'elevation': 'nan',
        'cell_selection': 'nearest',
    }
    return f'{fuentes.OPEN_METEO_ANTERIORES}?{urllib.parse.urlencode(params, safe=",")}'


def pedidos_open_meteo() -> list[Pedido]:
    pedidos = []
    for estacion in ESTACIONES:
        n = len(variables(estacion))
        for modelo, primero in MODELOS.items():
            for desde, hasta in tramos_anuales(max(primero, INICIO), FIN):
                pedidos.append(Pedido(
                    'open-meteo',
                    f'open-meteo/anteriores/{modelo}/{estacion.oaci}/{desde.isoformat()}_{hasta.isoformat()}.json.gz',
                    url_anteriores(modelo, estacion, desde, hasta),
                    costo_open_meteo(n, desde, hasta),
                ))
    return pedidos


def dias(desde: date, hasta: date) -> list[date]:
    return [desde + timedelta(days=i) for i in range((hasta - desde).days + 1)]


def pedidos_smn() -> list[Pedido]:
    return [Pedido('smn', clave_smn(d), url_smn(d)) for d in dias(INICIO, FIN)]


def meses(desde: date, hasta: date) -> list[tuple[date, date]]:
    """Meses entre las dos fechas, recortados a ellas."""
    tramos = []
    inicio = date(desde.year, desde.month, 1)
    while inicio <= hasta:
        ultimo = date(inicio.year, inicio.month, calendar.monthrange(inicio.year, inicio.month)[1])
        tramos.append((max(inicio, desde), min(ultimo, hasta)))
        inicio = ultimo + timedelta(days=1)
    return tramos


def pedidos_ogimet() -> list[Pedido]:
    pedidos = []
    for estacion in ESTACIONES:
        for desde, hasta in meses(INICIO, FIN):
            pedidos.append(Pedido(
                'ogimet',
                f'ogimet/synop/{estacion.omm}/{desde:%Y-%m}.txt.gz',
                url_ogimet(estacion.omm, datetime(desde.year, desde.month, desde.day),
                           datetime(hasta.year, hasta.month, hasta.day, 23, 59)),
            ))
    return pedidos


def pedidos_iem() -> list[Pedido]:
    return [Pedido('iem', f'iem/metar/{desde.year}.csv.gz',
                   url_iem(ESTACIONES_IEM, desde, hasta + timedelta(days=1)))
            for desde, hasta in tramos_anuales(INICIO, FIN)]


def presupuesto(usado_hoy: float) -> float:
    """Llamadas a Open-Meteo que puede hacer esta corrida."""
    return max(0.0, min(LIMITE_CORRIDA, LIMITE_DIA - usado_hoy))


def clave_consumo(dia: date) -> str:
    return f'control/open-meteo/{dia.isoformat()}.json.gz'


def bajar(cred: r2.Credenciales, pedido: Pedido) -> bool:
    """Baja y guarda un pedido. False si la respuesta no sirve."""
    bajado = datetime.now(timezone.utc)
    if pedido.fuente == 'open-meteo':
        # Un año de 21 series tarda más de 30 s. Sin reintentos: cada intento cuenta en el límite
        # de Open-Meteo y el consumo anotado tiene que ser el real.
        cuerpo = red.pedir(pedido.url, espera_s=ESPERA_OPEN_METEO_S, reintentos=1)
    else:
        cuerpo = red.pedir(pedido.url)
    if not respuesta_valida(pedido.fuente, cuerpo):
        print(f'{pedido.clave}: respuesta que no sirve ({len(cuerpo)} bytes), queda para otra corrida')
        return False
    crudo.guardar(cred, pedido.clave, cuerpo, pedido.url, bajado)
    return True


def leer_consumo(cred: r2.Credenciales, dia: date) -> float:
    datos = crudo.leer(cred, clave_consumo(dia))
    return float(json.loads(datos)['llamadas']) if datos else 0.0


def anotar_consumo(cred: r2.Credenciales, dia: date, llamadas: float) -> None:
    # El consumo es lo único del bucket que se reescribe: no es crudo, es control.
    cuerpo = json.dumps({'dia': dia.isoformat(), 'llamadas': round(llamadas, 2)}).encode()
    crudo.guardar(cred, clave_consumo(dia), cuerpo, 'control', datetime.now(timezone.utc))


def correr() -> None:
    inicio = time.monotonic()
    cred = r2.Credenciales.del_entorno()
    hechos = crudo.existentes(cred, '')
    pendientes = {
        'iem': [p for p in pedidos_iem() if p.clave not in hechos],
        'smn': [p for p in pedidos_smn() if p.clave not in hechos],
        'ogimet': [p for p in pedidos_ogimet() if p.clave not in hechos],
        'open-meteo': [p for p in pedidos_open_meteo() if p.clave not in hechos],
    }
    for fuente, lista in pendientes.items():
        extra = f', unas {sum(p.costo for p in lista):.0f} llamadas' if fuente == 'open-meteo' else ''
        print(f'{fuente}: {len(lista)} pedidos pendientes{extra}')

    hoy = datetime.now(timezone.utc).date()
    usado = leer_consumo(cred, hoy)
    disponible = presupuesto(usado)
    print(f'open-meteo: {usado:.0f} llamadas usadas hoy, {disponible:.0f} disponibles en esta corrida')
    gastado = 0.0
    for pedido in pendientes['open-meteo']:
        if gastado + pedido.costo > disponible or time.monotonic() - inicio > TIEMPO_OPEN_METEO_S:
            break
        # Se anota antes de pedir: si la corrida se corta, el consumo ya quedó escrito.
        gastado += pedido.costo
        anotar_consumo(cred, hoy, usado + gastado)
        try:
            bajar(cred, pedido)
        except urllib.error.HTTPError as e:
            if e.code == 429:
                print('open-meteo respondió 429: la corrida para acá', flush=True)
                break
            print(f'{pedido.clave}: HTTP {e.code} {e.read()[:200]!r}', flush=True)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            print(f'{pedido.clave}: {e}, queda para otra corrida', flush=True)
        time.sleep(pedido.costo * 60 / LLAMADAS_POR_MINUTO)
    print(f'open-meteo: {gastado:.0f} llamadas en esta corrida', flush=True)

    # Después, las observaciones, mientras quede tiempo en la corrida.
    for fuente, cuantos, pausa in (('iem', None, PAUSA_IEM_S), ('smn', SMN_POR_CORRIDA, PAUSA_SMN_S),
                                   ('ogimet', OGIMET_POR_CORRIDA, PAUSA_OGIMET_S)):
        hechos_fuente = 0
        for pedido in pendientes[fuente][:cuantos]:
            if time.monotonic() - inicio > TIEMPO_CORRIDA_S:
                break
            try:
                bajar(cred, pedido)
                hechos_fuente += 1
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                print(f'{pedido.clave}: {e}, queda para otra corrida')
            time.sleep(pausa)
        print(f'{fuente}: {hechos_fuente} bajados', flush=True)


if __name__ == '__main__':
    correr()
