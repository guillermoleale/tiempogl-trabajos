"""Criterio de aceptación de la etapa B de la Fase 8: recalcula un valor publicado desde las fuentes.

Baja `verificacion/rosario.json` del dominio público, vuelve a pedir a Open-Meteo los
pronósticos pasados de ECMWF IFS y al SMN el dato horario de los días de la ventana de
30 días, y recalcula el error del día 1. Lee las fuentes con el código del estudio de la
etapa A (`estudio/leer.py`), no con el del trabajo, y no usa lo guardado en el bucket.

Usa la red y pandas (`requirements-estudio.txt`): corre con `pytest -m red`.
"""

import json
import time
import urllib.parse
from datetime import date, timedelta

import pytest

pd = pytest.importorskip('pandas')

from estudio import leer  # noqa: E402
from trabajos import fuentes, pedidos, red  # noqa: E402
from trabajos.estaciones import POR_OACI  # noqa: E402

MODELO = 'ecmwf_ifs'
DIA = 1


@pytest.mark.red
def test_error_publicado_de_ecmwf_a_un_dia_en_30_dias():
    publicado = json.loads(red.pedir(f'{fuentes.DESTINO_PUBLICO}/verificacion/rosario.json'))
    ventana = next(v for v in publicado['ventanas'] if v['dias'] == 30)
    valor = next(x for x in ventana['modelos'][MODELO] if x['dia'] == DIA)
    desde, hasta = date.fromisoformat(ventana['desde']), date.fromisoformat(ventana['hasta'])
    estacion = POR_OACI[publicado['estacion']['oaci']]

    params = {
        'latitude': f'{estacion.lat:.4f}', 'longitude': f'{estacion.lon:.4f}',
        'hourly': f'temperature_2m_previous_day{DIA}', 'models': MODELO,
        'start_date': desde.isoformat(), 'end_date': hasta.isoformat(), 'timezone': 'GMT',
        'elevation': 'nan', 'cell_selection': 'nearest',
    }
    datos = json.loads(red.pedir(f'{fuentes.OPEN_METEO_ANTERIORES}?{urllib.parse.urlencode(params)}', espera_s=120))
    pronostico = leer.leer_anteriores(datos, MODELO, estacion.oaci).set_index('hora')['valor']

    # La hora UTC 00 a 02 de un día está en el archivo del día local anterior.
    partes = []
    for i in range((hasta - desde).days + 2):
        partes.append(leer.leer_smn(red.pedir(pedidos.url_smn(desde - timedelta(days=1 - i))).decode('latin-1')))
        time.sleep(1)
    smn = pd.concat(partes)
    smn = smn[smn['oaci'] == estacion.oaci].drop_duplicates('hora', keep='last').set_index('hora')['temperatura']
    smn = smn[(smn.index >= pd.Timestamp(desde)) & (smn.index < pd.Timestamp(hasta + timedelta(days=1)))].dropna()

    pares = pd.concat({'pronostico': pronostico, 'observado': smn}, axis=1).dropna()
    diferencia = pares['pronostico'] - pares['observado']
    assert valor['casos'] == len(pares)
    assert valor['ema'] == pytest.approx(diferencia.abs().mean(), abs=6e-4)
    assert valor['sesgo'] == pytest.approx(diferencia.mean(), abs=6e-4)
