"""Fase 9, etapa A: corridas pasadas de ECMWF IFS 9 km en las 7 estaciones.

Son la entrada de la referencia de modelos de la compuerta. Cada pedido a la API de
corridas sueltas de Open-Meteo trae una corrida entera, con la lluvia y CAPE de sus
primeras 48 h, en las 7 estaciones a la vez: celda más cercana y sin corregir por
altura, como el panel del sitio. La respuesta se guarda tal como vino en
`tiempogl-crudo`, en `open-meteo/corridas/ecmwf_ifs/AAAA/MM/DD/HHZ.json.gz`.

- Corridas: de las 00 UTC del 15/03/2024 a las 18 UTC del 31/12/2026. Hasta el
  09/08/2024 la API tiene solo las de las 00 y las 12 UTC (`docs/spike.md`, punto 20).
- Una corrida que la API no tiene responde 400 con «The requested model run is not
  available». Esa respuesta también se guarda, con la clave terminada en
  `-no-disponible.json.gz`, y no se vuelve a pedir. Las corridas de menos de 24 h no se
  piden: todavía pueden no estar.
- Costo medido el 28/12/2026 con `X-RateLimit-Cost`: 1 llamada por estación y por
  corrida, 7 por pedido. Un pedido rechazado también cuesta.
- Límite: antes de cada pedido relee el registro compartido de llamadas a Open-Meteo
  (`control/open-meteo/AAAA-MM-DD.json.gz`, el de la Fase 8) y anota el pedido. Para al
  llegar a LIMITE_PROPIO llamadas propias en el día UTC, a LIMITE_DIA en el registro o
  con un 429. Sin reintentos: cada intento cuenta.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
from datetime import date, datetime, timedelta, timezone

from trabajos import archivo, crudo, fuentes, pasado, r2, red
from trabajos.estaciones import ESTACIONES

MODELO = 'ecmwf_ifs'
VARIABLES = ('precipitation', 'cape')
DIAS = 2
PRIMERA = datetime(2024, 3, 15, 0, tzinfo=timezone.utc)
CUATRO_POR_DIA_DESDE = datetime(2024, 8, 10, 0, tzinfo=timezone.utc)
ULTIMA = datetime(2026, 12, 31, 18, tzinfo=timezone.utc)
PASO = timedelta(hours=6)
MADURA = timedelta(hours=24)

PREFIJO = f'open-meteo/corridas/{MODELO}/'
NO_DISPONIBLE = 'The requested model run is not available'
CLAVE_PROPIA = 'inmediato'

LIMITE_PROPIO = 7000
LIMITE_DIA = pasado.LIMITE_DIA
PAUSA_S = 2.0
ESPERA_S = 60
FALLAS_SEGUIDAS = 3
TIEMPO_S = 100 * 60


def costo() -> float:
    """Llamadas que cuenta Open-Meteo por pedido: 1 por estación con 2 variables y 2 días."""
    hoy = date(2000, 1, 1)
    return pasado.costo_open_meteo(len(VARIABLES), hoy, hoy + timedelta(days=DIAS - 1), len(ESTACIONES))


def corridas(ahora: datetime) -> list[datetime]:
    """Corridas a pedir, de la más vieja a la más nueva."""
    salida = []
    c = PRIMERA
    while c <= ULTIMA and c <= ahora - MADURA:
        if c >= CUATRO_POR_DIA_DESDE or c.hour in (0, 12):
            salida.append(c)
        c += PASO
    return salida


def clave(corrida: datetime) -> str:
    return f'{PREFIJO}{corrida:%Y/%m/%d}/{corrida:%H}Z.json.gz'


def clave_no_disponible(corrida: datetime) -> str:
    return f'{PREFIJO}{corrida:%Y/%m/%d}/{corrida:%H}Z-no-disponible.json.gz'


def url(corrida: datetime) -> str:
    params = {
        **archivo.coordenadas(),
        'hourly': ','.join(VARIABLES),
        'models': MODELO,
        'run': corrida.strftime('%Y-%m-%dT%H:%M'),
        'forecast_days': str(DIAS),
    }
    return f'{fuentes.OPEN_METEO_CORRIDA}?{urllib.parse.urlencode(params, safe=",:")}'


def es_no_disponible(cuerpo: bytes) -> bool:
    try:
        datos = json.loads(cuerpo)
    except ValueError:
        return False
    return isinstance(datos, dict) and bool(datos.get('error')) and NO_DISPONIBLE in str(datos.get('reason', ''))


def leer_registro(cred: r2.Credenciales, dia: date) -> tuple[float, float]:
    """Llamadas del día en el registro compartido y, de ellas, las de esta bajada."""
    datos = crudo.leer(cred, pasado.clave_consumo(dia))
    if not datos:
        return 0.0, 0.0
    registro = json.loads(datos)
    return float(registro.get('llamadas', 0)), float(registro.get(CLAVE_PROPIA, 0))


def anotar_registro(cred: r2.Credenciales, dia: date, total: float, propias: float) -> None:
    cuerpo = json.dumps({'dia': dia.isoformat(), 'llamadas': round(total, 2),
                         CLAVE_PROPIA: round(propias, 2)}).encode()
    crudo.guardar(cred, pasado.clave_consumo(dia), cuerpo, 'control', datetime.now(timezone.utc))


def hay_lugar(total: float, propias: float, gasto: float) -> bool:
    return propias + gasto <= LIMITE_PROPIO and total + gasto <= LIMITE_DIA


def correr(ahora: datetime | None = None) -> None:
    inicio = time.monotonic()
    ahora = ahora or datetime.now(timezone.utc)
    cred = r2.Credenciales.del_entorno()
    hechos = crudo.existentes(cred, PREFIJO)
    pendientes = [c for c in corridas(ahora) if clave(c) not in hechos and clave_no_disponible(c) not in hechos]
    gasto = costo()
    print(f'{len(pendientes)} corridas pendientes, {len(pendientes) * gasto:.0f} llamadas', flush=True)
    bajadas = no_disponibles = fallas = 0
    for corrida in pendientes:
        if time.monotonic() - inicio > TIEMPO_S:
            print('se terminó el tiempo de la corrida', flush=True)
            break
        dia = datetime.now(timezone.utc).date()
        total, propias = leer_registro(cred, dia)
        if not hay_lugar(total, propias, gasto):
            print(f'{dia}: registro en {total:.0f}, {propias:.0f} propias: se llegó al límite', flush=True)
            break
        # Se anota antes de pedir: si la corrida se corta, el consumo ya quedó escrito.
        anotar_registro(cred, dia, total + gasto, propias + gasto)
        bajado = datetime.now(timezone.utc)
        direccion = url(corrida)
        try:
            cuerpo = red.pedir(direccion, espera_s=ESPERA_S, reintentos=1)
        except urllib.error.HTTPError as e:
            if e.code == 429:
                print('open-meteo respondió 429: la bajada para acá', flush=True)
                break
            cuerpo_error = e.read()
            if e.code == 400 and es_no_disponible(cuerpo_error):
                crudo.guardar(cred, clave_no_disponible(corrida), cuerpo_error, direccion, bajado)
                no_disponibles += 1
                fallas = 0
            else:
                print(f'{corrida:%Y-%m-%dT%H}Z: HTTP {e.code} {cuerpo_error[:200]!r}', flush=True)
                fallas += 1
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            print(f'{corrida:%Y-%m-%dT%H}Z: {e}, queda para otra corrida', flush=True)
            fallas += 1
        else:
            if archivo.es_json_con_horas(cuerpo):
                crudo.guardar(cred, clave(corrida), cuerpo, direccion, bajado)
                bajadas += 1
                fallas = 0
            else:
                print(f'{corrida:%Y-%m-%dT%H}Z: respuesta que no sirve ({len(cuerpo)} bytes)', flush=True)
                fallas += 1
        if fallas >= FALLAS_SEGUIDAS:
            print(f'{fallas} fallas seguidas: la bajada para acá', flush=True)
            break
        time.sleep(PAUSA_S)
    total, propias = leer_registro(cred, datetime.now(timezone.utc).date())
    print(f'{bajadas} corridas bajadas, {no_disponibles} no disponibles; registro del día: '
          f'{total:.0f} llamadas, {propias:.0f} de esta bajada', flush=True)


if __name__ == '__main__':
    correr()
