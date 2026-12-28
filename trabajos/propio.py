"""Modelo propio de la Fase 8, etapa C: viento a 10 m en Rosario Aero, con los modelos de las fuentes.

Dos pasos, cada uno con su comando:

- `python -m trabajos.propio bajar` (cada semana, antes del ajuste): pide a la API de pronósticos
  pasados el viento de 1 a 7 días de los modelos de entrada en las 7 estaciones, para los días UTC
  cerrados que falten desde el fin de la bajada del pasado. Pide también el día 0 de Rosario Aero, el de
  menos de 24 h, con los 9 modelos en un solo pedido: la compuerta lo usa para medir el comienzo del día
  1. Lo guarda en `tiempogl-crudo` tal como vino.
- `python -m trabajos.propio publicar` (cada 6 h): lee el último ajuste, que arma cada semana
  `python -m estudio ajustar`, y la última corrida de cada modelo de entrada. Publica
  `propio/rosario.json` en el bucket `tiempogl` con la serie horaria del modelo propio.

Cada modelo entra solo con su última corrida, cortada donde esa corrida termina: la API completa
después con corridas anteriores, y eso no se usa. Si falta un modelo de entrada en una hora, esa hora
queda sin valor. Un día de anticipación que no pasó la compuerta en el último ajuste no se publica.
Cada hora usa la constante y los pesos de su hora UTC (ajuste de la versión 2; en la versión 1 eran los
mismos para todas las horas).

Es un cálculo de este proyecto, no un dato de las fuentes: el sitio lo muestra al lado de ellas y nunca
en su lugar. No corrige ni reemplaza los pronósticos de las fuentes.
"""

from __future__ import annotations

import json
import math
import re
import sys
import time
import urllib.error
import urllib.parse
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

from . import crudo, fuentes, pasado, r2, red
from .estaciones import ESTACIONES, POR_OACI, Estacion
from .verificacion import dias_de_claves, tramos, ultimo_dia_cerrado

ESTACION = POR_OACI['SAAR']
VARIABLE = 'wind_speed_10m'
UNIDADES = 'km/h'
# Modelos de entrada con el nombre de la API, el mismo de la bajada del pasado, y el dominio de su
# meta.json, que dice qué corrida sirve la API y hasta dónde llega. Revisado el 24/12/2026 contra la
# API de corridas sueltas: el viento de gfs_global es el de ncep_gfs013, dwd_icon redirige a
# dwd_icon_global_native y cmc_gem_gdps quedó en mayo de 2026 (el vigente es cmc_gem_gdps_15km).
# Sin UKMO: su licencia, CC BY-SA 4.0, pasaría al resultado.
MODELOS: dict[str, str] = {
    'ecmwf_ifs025': 'ecmwf_ifs025',
    'ecmwf_ifs': 'ecmwf_ifs',
    'ecmwf_aifs025_single': 'ecmwf_aifs025_single',
    'gfs_global': 'ncep_gfs013',
    'icon_global': 'dwd_icon',
    'gem_global': 'cmc_gem_gdps_15km',
    'jma_gsm': 'jma_gsm',
    'meteofrance_arpege_world': 'meteofrance_arpege_world025',
    'cma_grapes_global': 'cma_grapes_global',
}
HORIZONTES = range(1, 8)
DIA = timedelta(hours=24)

# Bajada semanal: desde el día siguiente al último de la bajada del pasado.
INICIO = pasado.FIN + timedelta(days=1)
PREFIJO_VIENTO = 'open-meteo/propio/'
ESPERA_S = 120
PAUSA_S = 1.0
# Una respuesta se guarda si trae todas las horas y el día 1 tiene dato en al menos esta parte de ellas.
COBERTURA_DIA_1 = 0.9
# Día 0 de Rosario Aero, con la forma de la bajada del relevamiento (`estudio.relevamiento.dia0`), que
# llega hasta el fin de la bajada del pasado: una carpeta por grupo de modelos y una serie
# `wind_speed_10m_{modelo}` por modelo. En la API de pronósticos pasados, la variable sin sufijo es el
# día 0. Los 9 modelos con una variable son 9 series: Open-Meteo lo cuenta como un pedido.
PREFIJO_DIA0 = 'open-meteo/dia0/'

# Ajustes semanales, en `tiempogl-crudo`: uno por corrida del ajuste, que no se reescribe.
PREFIJO_AJUSTE = 'propio/viento/'
TRAMO_AJUSTE = re.compile(r'^' + PREFIJO_AJUSTE + r'\d{8}T\d{4}Z\.json$')
# Si el ajuste no se rehizo en este tiempo, no se publican valores.
AJUSTE_VENCIDO = timedelta(days=15)
# Una meta.json cuya corrida tiene más de estos pasos de actualización dejó de cambiar: ese modelo
# queda sin dato, no con una corrida vieja.
PASOS_VIEJA = 4
INTENTOS = 2
ESPERA_ENTRE_INTENTOS_S = 60

CLAVE = 'propio/rosario.json'
CACHE = 'public, max-age=600'


def iso(t: datetime) -> str:
    return t.astimezone(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def desde_iso(texto: str) -> datetime:
    return datetime.fromisoformat(texto.replace('Z', '+00:00')).astimezone(timezone.utc)


# --- Bajada semanal de los pronósticos pasados ---------------------------------------------

def url_viento(modelo: str, estacion: Estacion, desde: date, hasta: date) -> str:
    params = {
        'latitude': f'{estacion.lat:.4f}',
        'longitude': f'{estacion.lon:.4f}',
        'hourly': ','.join(f'{VARIABLE}_previous_day{n}' for n in HORIZONTES),
        'models': modelo,
        'start_date': desde.isoformat(),
        'end_date': hasta.isoformat(),
        'timezone': 'GMT',
        'elevation': 'nan',
        'cell_selection': 'nearest',
    }
    return f'{fuentes.OPEN_METEO_ANTERIORES}?{urllib.parse.urlencode(params, safe=",")}'


def clave_viento(modelo: str, estacion: Estacion, desde: date, hasta: date) -> str:
    return f'{PREFIJO_VIENTO}{modelo}/{estacion.oaci}/{desde.isoformat()}_{hasta.isoformat()}.json.gz'


def respuesta_valida(cuerpo: bytes, desde: date, hasta: date) -> bool:
    """Todas las horas del tramo, las 7 series, y el día 1 con dato en casi todas las horas.

    Lo crudo no se reescribe: una respuesta a medias no se guarda y se vuelve a pedir la semana siguiente.
    """
    try:
        datos = json.loads(cuerpo)
    except ValueError:
        return False
    horario = datos.get('hourly') if isinstance(datos, dict) else None
    horas = 24 * ((hasta - desde).days + 1)
    if not isinstance(horario, dict) or len(horario.get('time', [])) != horas:
        return False
    series = [horario.get(f'{VARIABLE}_previous_day{n}') for n in HORIZONTES]
    if any(not isinstance(s, list) or len(s) != horas for s in series):
        return False
    return sum(v is not None for v in series[0]) >= COBERTURA_DIA_1 * horas


def url_dia0(desde: date, hasta: date) -> str:
    params = {
        'latitude': f'{ESTACION.lat:.4f}',
        'longitude': f'{ESTACION.lon:.4f}',
        'hourly': VARIABLE,
        'models': ','.join(MODELOS),
        'start_date': desde.isoformat(),
        'end_date': hasta.isoformat(),
        'timezone': 'GMT',
        'elevation': 'nan',
        'cell_selection': 'nearest',
    }
    return f'{fuentes.OPEN_METEO_ANTERIORES}?{urllib.parse.urlencode(params, safe=",")}'


def carpeta_dia0() -> str:
    return f'{PREFIJO_DIA0}{ESTACION.oaci}/{"+".join(MODELOS)}/'


def clave_dia0(desde: date, hasta: date) -> str:
    return f'{carpeta_dia0()}{desde.isoformat()}_{hasta.isoformat()}.json.gz'


def respuesta_dia0_valida(cuerpo: bytes, desde: date, hasta: date) -> bool:
    """Todas las horas del tramo y la serie de cada modelo, con dato en casi todas las horas."""
    try:
        datos = json.loads(cuerpo)
    except ValueError:
        return False
    horario = datos.get('hourly') if isinstance(datos, dict) else None
    horas = 24 * ((hasta - desde).days + 1)
    if not isinstance(horario, dict) or len(horario.get('time', [])) != horas:
        return False
    series = [horario.get(f'{VARIABLE}_{m}') for m in MODELOS]
    return all(isinstance(s, list) and len(s) == horas and sum(v is not None for v in s) >= COBERTURA_DIA_1 * horas
               for s in series)


def bajar_dia0(cred: r2.Credenciales, cerrado: date) -> bool:
    """Pide y guarda los días cerrados que faltan del día 0 de Rosario Aero. False si Open-Meteo dijo 429."""
    dias = {INICIO + timedelta(days=i) for i in range((cerrado - INICIO).days + 1)}
    hechas = crudo.existentes(cred, carpeta_dia0())
    for desde, hasta in tramos(sorted(dias - dias_de_claves(hechas))):
        url = url_dia0(desde, hasta)
        try:
            cuerpo = red.pedir(url, espera_s=ESPERA_S)
        except urllib.error.HTTPError as e:
            print(f'día 0 {ESTACION.oaci} {desde} a {hasta}: HTTP {e.code}, queda para otra corrida', flush=True)
            if e.code == 429:
                return False
            continue
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            print(f'día 0 {ESTACION.oaci} {desde} a {hasta}: {e}, queda para otra corrida', flush=True)
            continue
        finally:
            time.sleep(PAUSA_S)
        if not respuesta_dia0_valida(cuerpo, desde, hasta):
            print(f'día 0 {ESTACION.oaci} {desde} a {hasta}: respuesta incompleta, queda para otra corrida', flush=True)
            continue
        crudo.guardar(cred, clave_dia0(desde, hasta), cuerpo, url, datetime.now(timezone.utc))
        print(f'día 0 {ESTACION.oaci} {desde} a {hasta}: guardado', flush=True)
    return True


def bajar(ahora: datetime | None = None) -> None:
    """Pide y guarda los días cerrados que faltan de cada modelo y estación, y del día 0 de Rosario Aero."""
    ahora = ahora or datetime.now(timezone.utc)
    cred = r2.Credenciales.del_entorno()
    cerrado = ultimo_dia_cerrado(ahora)
    if not bajar_dia0(cred, cerrado):
        print('open-meteo respondió 429: la corrida para acá', flush=True)
        return
    dias = {INICIO + timedelta(days=i) for i in range((cerrado - INICIO).days + 1)}
    pedidos = guardados = 0
    for modelo in MODELOS:
        for estacion in ESTACIONES:
            hechas = crudo.existentes(cred, f'{PREFIJO_VIENTO}{modelo}/{estacion.oaci}/')
            for desde, hasta in tramos(sorted(dias - dias_de_claves(hechas))):
                url = url_viento(modelo, estacion, desde, hasta)
                pedidos += 1
                try:
                    cuerpo = red.pedir(url, espera_s=ESPERA_S)
                except urllib.error.HTTPError as e:
                    print(f'{modelo} {estacion.oaci} {desde} a {hasta}: HTTP {e.code}, queda para otra corrida',
                          flush=True)
                    if e.code == 429:
                        print('open-meteo respondió 429: la corrida para acá', flush=True)
                        return
                    continue
                except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                    print(f'{modelo} {estacion.oaci} {desde} a {hasta}: {e}, queda para otra corrida', flush=True)
                    continue
                finally:
                    time.sleep(PAUSA_S)
                if not respuesta_valida(cuerpo, desde, hasta):
                    print(f'{modelo} {estacion.oaci} {desde} a {hasta}: respuesta incompleta, queda para otra corrida',
                          flush=True)
                    continue
                crudo.guardar(cred, clave_viento(modelo, estacion, desde, hasta), cuerpo, url,
                              datetime.now(timezone.utc))
                guardados += 1
    print(f'viento pasado: {pedidos} pedidos, {guardados} guardados, hasta el {cerrado}', flush=True)


# --- Publicación cada 6 h ------------------------------------------------------------------

@dataclass(frozen=True)
class Corrida:
    """La corrida que sirve la API para un modelo: desde su inicio hasta su última hora con dato."""
    modelo: str
    inicio: datetime
    fin: datetime


def url_meta(dominio: str) -> str:
    return f'{fuentes.OPEN_METEO_DATOS}/{dominio}/static/meta.json'


def leer_meta(modelo: str, cuerpo: bytes, ahora: datetime) -> Corrida | None:
    """La corrida de una meta.json. `data_end_time` no incluye esa hora: la última con dato de la
    corrida es un paso antes. None si la meta no sirve o su corrida es demasiado vieja."""
    try:
        meta = json.loads(cuerpo)
        inicio = datetime.fromtimestamp(int(meta['last_run_initialisation_time']), timezone.utc)
        fin = datetime.fromtimestamp(int(meta['data_end_time']) - int(meta['temporal_resolution_seconds']),
                                     timezone.utc)
        paso = timedelta(seconds=int(meta['update_interval_seconds']))
    except (ValueError, KeyError, TypeError):
        return None
    if fin <= inicio or ahora - inicio > PASOS_VIEJA * paso:
        return None
    return Corrida(modelo, inicio, fin)


def url_pronostico() -> str:
    params = {
        'latitude': f'{ESTACION.lat:.4f}',
        'longitude': f'{ESTACION.lon:.4f}',
        'hourly': VARIABLE,
        'models': ','.join(MODELOS),
        'forecast_days': '8',
        'timezone': 'GMT',
        'elevation': 'nan',
        'cell_selection': 'nearest',
    }
    return f'{fuentes.OPEN_METEO_PRONOSTICO}?{urllib.parse.urlencode(params, safe=",")}'


def leer_pronostico(cuerpo: bytes) -> dict[str, dict[datetime, float]]:
    """Viento de cada modelo por hora UTC, tal como lo da la API (con las horas sin dato afuera)."""
    horario = json.loads(cuerpo)['hourly']
    horas = [datetime.fromisoformat(t).replace(tzinfo=timezone.utc) for t in horario['time']]
    series = {}
    for modelo in MODELOS:
        valores = horario.get(f'{VARIABLE}_{modelo}') or []
        series[modelo] = {h: float(v) for h, v in zip(horas, valores) if v is not None}
    return series


def vigente(ajuste: dict, ahora: datetime) -> bool:
    return ahora - desde_iso(ajuste['calculado']) <= AJUSTE_VENCIDO


def dia_de(hora: datetime, mas_vieja: datetime) -> int | None:
    """Día de anticipación de una hora: ceil((hora − corrida más vieja de las entradas) / 24 h), al menos 1.

    None pasado el día 7: el ajuste llega hasta ahí.
    """
    n = max(1, math.ceil((hora - mas_vieja) / DIA))
    return n if n <= max(HORIZONTES) else None


def coeficientes_hora(dia: dict, hora: datetime) -> tuple[float, dict[str, float]]:
    """Constante y pesos de un día del ajuste para una hora de validez.

    En un ajuste de la versión 2 son listas con un valor por hora UTC; en la versión 1, un solo valor.
    """
    h = hora.astimezone(timezone.utc).hour
    constante = dia['constante']
    if isinstance(constante, list):
        return float(constante[h]), {m: float(w[h]) for m, w in dia['pesos'].items()}
    return float(constante), {m: float(w) for m, w in dia['pesos'].items()}


def valor(constante: float, pesos: dict[str, float], entradas: dict[str, float]) -> float:
    """El modelo propio en una hora: constante + Σ peso·modelo. El viento no puede ser negativo: 0 si da menos."""
    return max(0.0, constante + sum(w * entradas[m] for m, w in pesos.items()))


def armar(ajuste: dict, corridas: dict[str, Corrida], series: dict[str, dict[datetime, float]],
          ahora: datetime) -> dict:
    """El JSON que publica el trabajo. Solo lleva horas de días que pasan la compuerta, con todas sus entradas."""
    es_vigente = vigente(ajuste, ahora)
    dias = {d['dia']: d for d in ajuste['dias']}
    entradas_ajuste = sorted({m for d in ajuste['dias'] for m in d['modelos']})
    con_corrida = [corridas[m] for m in entradas_ajuste if m in corridas]
    horas = []
    if es_vigente and con_corrida:
        mas_vieja = min(c.inicio for c in con_corrida)
        desde = ahora.replace(minute=0, second=0, microsecond=0)
        todas = sorted({h for s in series.values() for h in s if h >= desde})
        for hora in todas:
            n = dia_de(hora, mas_vieja)
            if n is None:
                break
            dia = dias.get(n)
            if not dia or not dia['pasa']:
                continue
            entradas = {}
            for m in dia['modelos']:
                c = corridas.get(m)
                if c and c.inicio <= hora <= c.fin and hora in series.get(m, {}):
                    entradas[m] = series[m][hora]
            if len(entradas) < len(dia['modelos']):
                continue
            horas.append({
                'hora': iso(hora),
                'dia': n,
                'valor': round(valor(*coeficientes_hora(dia, hora), entradas), 1),
                'entradas': [{'modelo': m, 'corrida': iso(corridas[m].inicio), 'valor': entradas[m]}
                             for m in dia['modelos']],
            })
    return {
        'version': 1,
        'publicado': iso(ahora),
        'estacion': {'oaci': ESTACION.oaci, 'omm': ESTACION.omm, 'nombre': ESTACION.nombre.title(),
                     'lat': round(ESTACION.lat, 4), 'lon': round(ESTACION.lon, 4), 'alturaM': ESTACION.altura_m},
        'variable': VARIABLE,
        'unidades': UNIDADES,
        'ajuste': {**ajuste, 'vigente': es_vigente},
        'corridas': [{'modelo': c.modelo, 'inicio': iso(c.inicio), 'fin': iso(c.fin)}
                     for c in sorted(con_corrida, key=lambda c: c.modelo)],
        'sinCorrida': [m for m in entradas_ajuste if m not in corridas],
        'horas': horas,
    }


def ultimo_ajuste(cred: r2.Credenciales) -> dict | None:
    claves = sorted(c for c in r2.listar(cred, PREFIJO_AJUSTE, bucket=fuentes.R2_BUCKET_CRUDO)
                    if TRAMO_AJUSTE.match(c))
    if not claves:
        return None
    cuerpo = r2.leer(cred, claves[-1], bucket=fuentes.R2_BUCKET_CRUDO)
    return json.loads(cuerpo) if cuerpo else None


def pedir_corridas(ahora: datetime) -> dict[str, Corrida]:
    corridas = {}
    for modelo, dominio in MODELOS.items():
        try:
            c = leer_meta(modelo, red.pedir(url_meta(dominio)), ahora)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            print(f'{modelo}: meta.json {e}', flush=True)
            continue
        if c is None:
            print(f'{modelo}: meta.json sin corrida vigente, queda sin dato', flush=True)
            continue
        corridas[modelo] = c
    return corridas


def leer_entradas(ahora: datetime) -> tuple[dict[str, Corrida], dict[str, dict[datetime, float]]]:
    """Corridas y series de la API. Si una corrida cambia mientras se pide la serie, se vuelve a pedir;
    si cambia otra vez, ese modelo queda sin dato."""
    for intento in range(INTENTOS):
        antes = pedir_corridas(ahora)
        series = leer_pronostico(red.pedir(url_pronostico(), espera_s=ESPERA_S))
        despues = pedir_corridas(ahora)
        cambiaron = [m for m in antes if antes[m] != despues.get(m)]
        if not cambiaron:
            return antes, series
        print(f'cambió la corrida de {", ".join(cambiaron)} mientras se pedía la serie', flush=True)
        if intento < INTENTOS - 1:
            time.sleep(ESPERA_ENTRE_INTENTOS_S)
    return {m: c for m, c in antes.items() if m not in cambiaron}, series


def publicar(ahora: datetime | None = None) -> None:
    ahora = ahora or datetime.now(timezone.utc)
    cred = r2.Credenciales.del_entorno()
    ajuste = ultimo_ajuste(cred)
    if ajuste is None:
        raise SystemExit('no hay ajuste del modelo propio: correr antes python -m estudio ajustar')
    corridas, series = leer_entradas(ahora)
    datos = armar(ajuste, corridas, series, ahora)
    r2.subir(cred, CLAVE, json.dumps(datos, ensure_ascii=False, separators=(',', ':')).encode(),
             'application/json', CACHE)
    por_dia = {}
    for h in datos['horas']:
        por_dia[h['dia']] = por_dia.get(h['dia'], 0) + 1
    print(f'publicado {CLAVE}: ajuste del {ajuste["calculado"]}'
          f'{"" if datos["ajuste"]["vigente"] else " (vencido: sin valores)"}, '
          f'horas por día {por_dia}, sin corrida: {datos["sinCorrida"] or "ninguno"}', flush=True)


if __name__ == '__main__':
    paso = sys.argv[1] if len(sys.argv) > 1 else ''
    if paso == 'bajar':
        bajar()
    elif paso == 'publicar':
        publicar()
    else:
        print(__doc__)
