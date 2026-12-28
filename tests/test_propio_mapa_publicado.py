"""Pruebas con red del modelo propio en el mapa (Fase 8, etapa D): `python -m pytest -m red`.

Aceptación de la etapa D:
- Cada modelo de entrada leído en S3 da en Rosario Aero lo mismo que la API para esa corrida.
- La celda de Rosario Aero publicada es la cuenta del panel con los valores de la API para las corridas
  que dice el índice.

La API redondea a 0,1 km/h, y el archivo guarda centésimas de m/s (0,036 km/h): se acepta 0,1 km/h.
"""

import json
import urllib.parse
from datetime import datetime, timedelta, timezone

import pytest

from trabajos import fuentes, propio, propio_mapa as pm, red, wrf

pytestmark = pytest.mark.red

TOLERANCIA_KMH = 0.1


def valor_api(modelo: str, corrida: datetime, hora: datetime) -> float:
    """Viento a 10 m de una corrida en Rosario Aero, según la API de corridas sueltas, en km/h."""
    params = {
        'latitude': f'{propio.ESTACION.lat:.4f}', 'longitude': f'{propio.ESTACION.lon:.4f}',
        'hourly': pm.VARIABLE, 'models': modelo, 'run': corrida.strftime('%Y-%m-%dT%H:%M'),
        'forecast_days': '10', 'elevation': 'nan', 'cell_selection': 'nearest', 'timezone': 'GMT',
    }
    datos = json.loads(red.pedir(f'{fuentes.OPEN_METEO_CORRIDA}?{urllib.parse.urlencode(params)}', espera_s=120))
    horario = datos['hourly']
    valor = horario[pm.VARIABLE][horario['time'].index(hora.strftime('%Y-%m-%dT%H:%M'))]
    assert valor is not None, f'{modelo} {corrida} {hora}: la API no trae valor'
    return float(valor)


@pytest.mark.parametrize('modelo', list(pm.DOMINIOS))
def test_s3_da_lo_mismo_que_la_api_en_rosario_aero(modelo):
    ahora = datetime.now(timezone.utc)
    corrida = pm.buscar_corrida(modelo, ahora)
    assert corrida is not None, f'{modelo}: sin corrida terminada en S3'
    # Una hora que el mapa puede publicar: de las 00, 06, 12 o 18 UTC, a 72 h o más de la corrida.
    horas = sorted(h for h in corrida.horas if h.hour in pm.HORAS_UTC and h - corrida.inicio >= timedelta(hours=72))
    assert horas, f'{modelo}: la corrida no llega a 72 h'
    hora = horas[len(horas) // 2]
    zona = pm.armar_zona()
    grilla = pm.GRILLAS[modelo] or pm.grilla_icon()
    kmh = pm.leer_velocidad(corrida, hora, pm.celdas_de(grilla, zona))[zona.fila, zona.columna]
    assert abs(kmh - valor_api(modelo, corrida.inicio, hora)) <= TOLERANCIA_KMH


def test_la_celda_de_rosario_publicada_es_la_cuenta_del_panel():
    indice = json.loads(red.pedir(f'{fuentes.DESTINO_PUBLICO}/{pm.CLAVE_INDICE}'))
    if not indice['horas']:
        pytest.skip('el índice publicado no tiene horas')
    corridas = {c['modelo']: propio.desde_iso(c['inicio']) for c in indice['corridas']}
    dias = {d['dia']: d for d in indice['dias']}
    elegidas = [indice['horas'][0], indice['horas'][-1]]
    zona = pm.armar_zona()
    for elegida in elegidas:
        hora = propio.desde_iso(elegida['hora'])
        dia = dias[elegida['dia']]
        assert dia['enMapa'] and dia['pasa'] and dia['traslado']['pasa']
        cuerpo = red.pedir(f'{fuentes.DESTINO_PUBLICO}/{pm.clave_archivo(propio.desde_iso(indice["publicado"]), hora)}')
        cabecera, valores = wrf.leer_archivo(cuerpo)
        assert (cabecera['ny'], cabecera['nx']) == (zona.ny, zona.nx)
        assert cabecera['entradas'] == [{'modelo': m, 'corrida': pm.iso(corridas[m])} for m in dia['modelos']]
        publicado_kmh = valores[zona.fila, zona.columna] * pm.KMH_POR_MS
        entradas = {m: valor_api(m, corridas[m], hora) for m in dia['modelos']}
        assert abs(publicado_kmh - propio.valor(*propio.coeficientes_hora(dia, hora), entradas)) <= TOLERANCIA_KMH
