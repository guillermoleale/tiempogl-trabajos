"""Bajada del día 0 de Open-Meteo en Rosario Aero: los pronósticos de menos de 24 h de anticipación.

La bajada del pasado (`trabajos.pasado`) trae los días 1 a 7 (`*_previous_dayN`). El día 1 que publica
el modelo propio va de 1 a 24 h de anticipación, y su borde cercano necesita el día 0. Según Open-Meteo,
`_previous_day0` es la corrida vigente; en la API de corridas anteriores, la variable sin sufijo es la
misma serie (probado el 28/12/2026: pedir las dos da una sola).

Solo Rosario Aero, la estación que publica el modelo propio. Cada pedido lleva dos modelos y las 5
variables del estudio (10 series), que Open-Meteo cuenta como un pedido de un modelo. Lo bajado va a
`tiempogl-crudo`, tal como vino, en `open-meteo/dia0/`. El consumo se anota antes de cada pedido en el
control diario compartido de `trabajos.pasado`, y no se pasa de su límite por día.
"""

from __future__ import annotations

import time
import urllib.error
import urllib.parse
from datetime import date, datetime, timezone

from trabajos import crudo, fuentes, pasado, r2, red
from trabajos.estaciones import ESTACIONES, Estacion
from trabajos.pedidos import Pedido, respuesta_valida

PREFIJO = 'open-meteo/dia0/'
ESTACION = next(e for e in ESTACIONES if e.oaci == 'SAAR')
VARIABLES = pasado.VARIABLES_METAR
POR_PEDIDO = 2


def grupos() -> list[tuple[date, tuple[str, ...]]]:
    """Modelos de a dos, en orden de primer día; cada grupo empieza en el primer día del más viejo."""
    orden = sorted(pasado.MODELOS.items(), key=lambda m: m[1])
    salida = []
    for i in range(0, len(orden), POR_PEDIDO):
        parte = orden[i:i + POR_PEDIDO]
        salida.append((min(d for _, d in parte), tuple(m for m, _ in parte)))
    return salida


def url(modelos: tuple[str, ...], estacion: Estacion, desde: date, hasta: date) -> str:
    params = {
        'latitude': f'{estacion.lat:.4f}',
        'longitude': f'{estacion.lon:.4f}',
        'hourly': ','.join(VARIABLES),
        'models': ','.join(modelos),
        'start_date': desde.isoformat(),
        'end_date': hasta.isoformat(),
        'timezone': 'GMT',
        'elevation': 'nan',
        'cell_selection': 'nearest',
    }
    return f'{fuentes.OPEN_METEO_ANTERIORES}?{urllib.parse.urlencode(params, safe=",")}'


def clave(modelos: tuple[str, ...], estacion: Estacion, desde: date, hasta: date) -> str:
    return f'{PREFIJO}{estacion.oaci}/{"+".join(modelos)}/{desde.isoformat()}_{hasta.isoformat()}.json.gz'


def pedidos(estacion: Estacion = ESTACION) -> list[Pedido]:
    lista = []
    for inicio, modelos in grupos():
        for desde, hasta in pasado.tramos_anuales(inicio, pasado.FIN):
            lista.append(Pedido('open-meteo', clave(modelos, estacion, desde, hasta),
                                url(modelos, estacion, desde, hasta),
                                pasado.costo_open_meteo(len(VARIABLES) * len(modelos), desde, hasta)))
    return lista


def correr() -> None:
    cred = r2.Credenciales.del_entorno()
    hechos = crudo.existentes(cred, PREFIJO)
    pendientes = [p for p in pedidos() if p.clave not in hechos]
    hoy = datetime.now(timezone.utc).date()
    usado = pasado.leer_consumo(cred, hoy)
    disponible = pasado.presupuesto(usado)
    print(f'día 0: {len(pendientes)} pedidos pendientes, unas {sum(p.costo for p in pendientes):.0f} llamadas; '
          f'{usado:.0f} usadas hoy, {disponible:.0f} disponibles', flush=True)
    gastado = 0.0
    for pedido in pendientes:
        if gastado + pedido.costo > disponible:
            print('día 0: sin presupuesto para el próximo pedido, sigue otro día', flush=True)
            break
        gastado += pedido.costo
        pasado.anotar_consumo(cred, hoy, usado + gastado)
        bajado = datetime.now(timezone.utc)
        try:
            cuerpo = red.pedir(pedido.url, espera_s=pasado.ESPERA_OPEN_METEO_S, reintentos=1)
        except urllib.error.HTTPError as e:
            print(f'{pedido.clave}: HTTP {e.code}', flush=True)
            if e.code == 429:
                break
            continue
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            print(f'{pedido.clave}: {e}, queda para otra corrida', flush=True)
            continue
        if respuesta_valida('open-meteo', cuerpo):
            crudo.guardar(cred, pedido.clave, cuerpo, pedido.url, bajado)
            print(f'{pedido.clave}: {len(cuerpo)} bytes', flush=True)
        else:
            print(f'{pedido.clave}: respuesta que no sirve ({len(cuerpo)} bytes)', flush=True)
        time.sleep(pedido.costo * 60 / pasado.LLAMADAS_POR_MINUTO)
    print(f'día 0: {gastado:.0f} llamadas en esta corrida', flush=True)
