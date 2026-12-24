"""Verificación de la etapa B de la Fase 8: error reciente de los modelos del panel en Rosario Aero.

Corre dos veces por día, después del archivador. En cada corrida:

1. Pide a la API de pronósticos pasados de Open-Meteo los días UTC cerrados que falten
   de los últimos DIAS_ATRAS, para Rosario Aero y los modelos del panel del sitio, y los
   guarda en `tiempogl-crudo` tal como vinieron. Lo que ya está no se vuelve a pedir.
2. Lee de `tiempogl-crudo` el dato horario del SMN que guarda el archivador.
3. Calcula la temperatura de cada modelo contra la observada, por día de anticipación
   (1 a 7): error medio absoluto, sesgo y cantidad de casos, en los últimos 30 y 90 días.
4. Publica `verificacion/rosario.json` en el bucket `tiempogl`, que lee el sitio.

No genera ni corrige pronósticos: mide los de las fuentes contra lo observado.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.parse
from datetime import date, datetime, timedelta, timezone

from . import crudo, fuentes, pedidos, r2, red
from .estaciones import POR_OACI

ESTACION = POR_OACI['SAAR']
# Modelos del panel del sitio, con el nombre que el panel usa en la API. La de
# pronósticos pasados los acepta igual (revisado el 24/12/2026).
MODELOS = ('ecmwf_ifs', 'ncep_gfs013', 'dwd_icon')
VARIABLE = 'temperature_2m'
HORIZONTES = range(1, 8)
VENTANAS = (30, 90)
DIAS_ATRAS = max(VENTANAS)
# Un día UTC se da por cerrado 6 h después de terminar, como en el archivador.
DIA_CERRADO = timedelta(hours=6)
# El dato horario del SMN está en hora oficial argentina, UTC−3 todo el año.
HORA_OFICIAL = timedelta(hours=3)

PREFIJO = 'open-meteo/verificacion/'
CLAVE = 'verificacion/rosario.json'
CACHE = 'public, max-age=600'
ESPERA_S = 120
SERIE = re.compile(r'^' + VARIABLE + r'_previous_day(\d)$')
TRAMO_CLAVE = re.compile(r'/(\d{4}-\d{2}-\d{2})_(\d{4}-\d{2}-\d{2})\.json\.gz$')


def url_pronostico(modelo: str, desde: date, hasta: date) -> str:
    params = {
        'latitude': f'{ESTACION.lat:.4f}',
        'longitude': f'{ESTACION.lon:.4f}',
        'hourly': ','.join(f'{VARIABLE}_previous_day{n}' for n in HORIZONTES),
        'models': modelo,
        'start_date': desde.isoformat(),
        'end_date': hasta.isoformat(),
        'timezone': 'GMT',
        'elevation': 'nan',
        'cell_selection': 'nearest',
    }
    return f'{fuentes.OPEN_METEO_ANTERIORES}?{urllib.parse.urlencode(params, safe=",")}'


def clave_pronostico(modelo: str, desde: date, hasta: date) -> str:
    return f'{PREFIJO}{modelo}/{ESTACION.oaci}/{desde.isoformat()}_{hasta.isoformat()}.json.gz'


def dias_de_claves(claves: set[str]) -> set[date]:
    """Días UTC que ya cubren las claves guardadas de un modelo."""
    dias: set[date] = set()
    for clave in claves:
        m = TRAMO_CLAVE.search(clave)
        if m:
            desde, hasta = date.fromisoformat(m.group(1)), date.fromisoformat(m.group(2))
            dias.update(desde + timedelta(days=i) for i in range((hasta - desde).days + 1))
    return dias


def tramos(dias: list[date]) -> list[tuple[date, date]]:
    """Días seguidos agrupados en tramos (desde, hasta)."""
    lista: list[tuple[date, date]] = []
    for d in sorted(dias):
        if lista and d == lista[-1][1] + timedelta(days=1):
            lista[-1] = (lista[-1][0], d)
        else:
            lista.append((d, d))
    return lista


def ultimo_dia_cerrado(ahora: datetime) -> date:
    d = ahora.date() - timedelta(days=1)
    while ahora < datetime(d.year, d.month, d.day, tzinfo=timezone.utc) + timedelta(days=1) + DIA_CERRADO:
        d -= timedelta(days=1)
    return d


def respuesta_valida(cuerpo: bytes, desde: date, hasta: date) -> bool:
    """JSON con todas las horas del tramo y al menos un valor del modelo."""
    try:
        datos = json.loads(cuerpo)
    except ValueError:
        return False
    horario = datos.get('hourly') if isinstance(datos, dict) else None
    if not isinstance(horario, dict) or len(horario.get('time', [])) != 24 * ((hasta - desde).days + 1):
        return False
    return any(SERIE.match(k) and any(v is not None for v in valores) for k, valores in horario.items())


def leer_pronostico(cuerpo: bytes) -> dict[int, dict[datetime, float]]:
    """Por día de anticipación: temperatura pronosticada de cada hora UTC."""
    horario = json.loads(cuerpo)['hourly']
    horas = [datetime.fromisoformat(t).replace(tzinfo=timezone.utc) for t in horario['time']]
    series: dict[int, dict[datetime, float]] = {}
    for nombre, valores in horario.items():
        m = SERIE.match(nombre)
        if m:
            series[int(m.group(1))] = {h: float(v) for h, v in zip(horas, valores) if v is not None}
    return series


def leer_smn(texto: str) -> dict[datetime, float]:
    """Temperatura de Rosario Aero de cada hora UTC, del dato horario del SMN.

    Ancho fijo: FECHA (DDMMAAAA) en las columnas 1 a 8, HORA (oficial) en 9 a 14,
    TEMP en 15 a 20 y NOMBRE desde la 44. Un dato faltante viene en blanco.
    """
    obs: dict[datetime, float] = {}
    for linea in texto.splitlines():
        if len(linea) < 44 or not linea[:8].isdigit() or linea[43:].strip() != ESTACION.nombre:
            continue
        temp = linea[14:20].strip()
        if not temp:
            continue
        local = datetime.strptime(linea[0:8], '%d%m%Y') + timedelta(hours=int(linea[8:14]))
        obs[(local + HORA_OFICIAL).replace(tzinfo=timezone.utc)] = float(temp)
    return obs


def errores(pronostico: dict[datetime, float], obs: dict[datetime, float], desde: date,
            hasta: date) -> dict[str, float | int | None]:
    """Error medio absoluto y sesgo (pronóstico − observado) de las horas del período con los dos datos."""
    inicio = datetime(desde.year, desde.month, desde.day, tzinfo=timezone.utc)
    fin = datetime(hasta.year, hasta.month, hasta.day, tzinfo=timezone.utc) + timedelta(days=1)
    diferencias = [pronostico[h] - o for h, o in obs.items() if inicio <= h < fin and h in pronostico]
    if not diferencias:
        return {'ema': None, 'sesgo': None, 'casos': 0}
    n = len(diferencias)
    return {'ema': round(sum(abs(d) for d in diferencias) / n, 3), 'sesgo': round(sum(diferencias) / n, 3),
            'casos': n}


def armar(pronosticos: dict[str, dict[int, dict[datetime, float]]], obs: dict[datetime, float], hasta: date,
          calculado: datetime) -> dict:
    """El JSON que publica el trabajo: por ventana, modelo y día de anticipación."""
    ventanas = []
    for dias in VENTANAS:
        desde = hasta - timedelta(days=dias - 1)
        modelos = {}
        for modelo in MODELOS:
            series = pronosticos.get(modelo, {})
            modelos[modelo] = [{'dia': n, **errores(series.get(n, {}), obs, desde, hasta)} for n in HORIZONTES]
        ventanas.append({'dias': dias, 'desde': desde.isoformat(), 'hasta': hasta.isoformat(), 'modelos': modelos})
    return {
        'version': 1,
        'calculado': calculado.astimezone(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'estacion': {'oaci': ESTACION.oaci, 'omm': ESTACION.omm, 'nombre': ESTACION.nombre.title(),
                     'lat': round(ESTACION.lat, 4), 'lon': round(ESTACION.lon, 4), 'alturaM': ESTACION.altura_m},
        'variable': VARIABLE,
        'ventanas': ventanas,
    }


def bajar_pronosticos(cred: r2.Credenciales, modelo: str, dias: list[date], hechas: set[str]) -> None:
    """Pide y guarda los días que faltan de un modelo, un pedido por tramo de días seguidos."""
    faltan = sorted(set(dias) - dias_de_claves(hechas))
    for desde, hasta in tramos(faltan):
        url = url_pronostico(modelo, desde, hasta)
        try:
            cuerpo = red.pedir(url, espera_s=ESPERA_S)
        except urllib.error.HTTPError as e:
            print(f'{modelo} {desde} a {hasta}: HTTP {e.code}, queda para otra corrida', flush=True)
            continue
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            print(f'{modelo} {desde} a {hasta}: {e}, queda para otra corrida', flush=True)
            continue
        if not respuesta_valida(cuerpo, desde, hasta):
            print(f'{modelo} {desde} a {hasta}: respuesta sin datos, queda para otra corrida', flush=True)
            continue
        crudo.guardar(cred, clave_pronostico(modelo, desde, hasta), cuerpo, url, datetime.now(timezone.utc))
        print(f'{modelo} {desde} a {hasta}: guardado', flush=True)


def leer_pronosticos(cred: r2.Credenciales, modelo: str, claves: set[str]) -> dict[int, dict[datetime, float]]:
    """Todas las series guardadas de un modelo, juntas. Si dos claves traen la misma hora, queda la última."""
    series: dict[int, dict[datetime, float]] = {}
    for clave in sorted(claves):
        cuerpo = crudo.leer(cred, clave)
        if cuerpo is None:
            continue
        for n, serie in leer_pronostico(cuerpo).items():
            series.setdefault(n, {}).update(serie)
    return series


def correr(ahora: datetime | None = None) -> None:
    ahora = ahora or datetime.now(timezone.utc)
    cred = r2.Credenciales.del_entorno()
    cerrado = ultimo_dia_cerrado(ahora)
    # Unos días de más: si el SMN se atrasa, la ventana termina antes del último día cerrado.
    dias = [cerrado - timedelta(days=i) for i in range(DIAS_ATRAS + 3)]

    pronosticos = {}
    for modelo in MODELOS:
        prefijo = f'{PREFIJO}{modelo}/{ESTACION.oaci}/'
        bajar_pronosticos(cred, modelo, dias, crudo.existentes(cred, prefijo))
        pronosticos[modelo] = leer_pronosticos(cred, modelo, crudo.existentes(cred, prefijo))

    # La ventana termina en el último día cerrado que ya tiene el dato horario del SMN del
    # día local: la hora UTC 03 a 23 de un día está en el archivo de ese mismo día local.
    smn = crudo.existentes(cred, 'smn/datohorario/')
    hasta = next((d for d in dias if pedidos.clave_smn(d) in smn), None)
    if hasta is None:
        print('sin dato horario del SMN en los últimos días: no se publica', flush=True)
        return
    obs: dict[datetime, float] = {}
    primero = hasta - timedelta(days=DIAS_ATRAS)
    for i in range((hasta - primero).days + 1):
        clave = pedidos.clave_smn(primero + timedelta(days=i))
        if clave in smn:
            obs.update(leer_smn((crudo.leer(cred, clave) or b'').decode('latin-1')))

    datos = armar(pronosticos, obs, hasta, ahora)
    r2.subir(cred, CLAVE, json.dumps(datos, ensure_ascii=False, separators=(',', ':')).encode(),
             'application/json', CACHE)
    corta = datos['ventanas'][0]
    print(f'publicado {CLAVE}: {corta["desde"]} a {corta["hasta"]}, '
          + ', '.join(f'{m} día 1 {v[0]["ema"]} °C ({v[0]["casos"]})' for m, v in corta['modelos'].items()),
          flush=True)


if __name__ == '__main__':
    correr()
