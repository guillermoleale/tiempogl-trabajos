import json
from datetime import date, datetime, timedelta, timezone

import pytest

from trabajos import verificacion as v

UTC = timezone.utc


def test_pedido_a_la_api_de_pronosticos_pasados():
    url = v.url_pronostico('ncep_gfs013', date(2026, 12, 1), date(2026, 12, 3))
    assert url.startswith('https://previous-runs-api.open-meteo.com/v1/forecast?')
    assert 'models=ncep_gfs013' in url and 'elevation=nan' in url and 'cell_selection=nearest' in url
    assert 'hourly=temperature_2m_previous_day1,' in url and 'temperature_2m_previous_day7' in url
    assert 'start_date=2026-12-01' in url and 'end_date=2026-12-03' in url and 'timezone=GMT' in url
    assert 'latitude=-32.9000' in url and 'longitude=-60.7667' in url


def test_dias_ya_guardados_y_tramos_que_faltan():
    claves = {'open-meteo/verificacion/dwd_icon/SAAR/2026-12-01_2026-12-03.json.gz',
              'open-meteo/verificacion/dwd_icon/SAAR/2026-12-05_2026-12-05.json.gz'}
    hechos = v.dias_de_claves(claves)
    assert hechos == {date(2026, 12, d) for d in (1, 2, 3, 5)}
    faltan = sorted({date(2026, 12, d) for d in range(1, 9)} - hechos)
    assert v.tramos(faltan) == [(date(2026, 12, 4), date(2026, 12, 4)), (date(2026, 12, 6), date(2026, 12, 8))]


def test_ultimo_dia_cerrado():
    assert v.ultimo_dia_cerrado(datetime(2026, 12, 24, 5, 59, tzinfo=UTC)) == date(2026, 12, 22)
    assert v.ultimo_dia_cerrado(datetime(2026, 12, 24, 6, 0, tzinfo=UTC)) == date(2026, 12, 23)


def respuesta(desde: str, horas: int, valores: dict[int, list]) -> bytes:
    inicio = datetime.fromisoformat(desde)
    horario = {'time': [(inicio + timedelta(hours=i)).strftime('%Y-%m-%dT%H:%M') for i in range(horas)]}
    horario.update({f'temperature_2m_previous_day{n}': lista for n, lista in valores.items()})
    return json.dumps({'hourly': horario}).encode()


def test_respuesta_valida():
    llena = respuesta('2026-12-01T00:00', 24, {1: [20.0] * 24, 7: [None] * 24})
    assert v.respuesta_valida(llena, date(2026, 12, 1), date(2026, 12, 1))
    # Faltan horas del tramo pedido.
    assert not v.respuesta_valida(llena, date(2026, 12, 1), date(2026, 12, 2))
    # Todas las series vacías: el modelo todavía no tiene esos días.
    vacia = respuesta('2026-12-01T00:00', 24, {1: [None] * 24})
    assert not v.respuesta_valida(vacia, date(2026, 12, 1), date(2026, 12, 1))
    assert not v.respuesta_valida(b'{"error":true}', date(2026, 12, 1), date(2026, 12, 1))


def test_lectura_del_pronostico():
    series = v.leer_pronostico(respuesta('2026-12-01T00:00', 24, {1: [20.0] + [None] * 23, 2: [None] * 24}))
    assert series[1] == {datetime(2026, 12, 1, 0, tzinfo=UTC): 20.0}
    assert series[2] == {}


LINEAS_SMN = '\n'.join([
    'FECHA     HORA  TEMP   HUM   PNM    DD    FF     NOMBRE',
    '         [HOA]  [ºC]   [%]  [hPa]  [gr] [km/hr]',
    '23122026     0  27.0   72  1005.2   50   11     AEROPARQUE AERO',
    '23122026     0  24.5   80  1006.0   90    9     ROSARIO AERO',
    '23122026    21  -1.5   80  1006.0   90    9     ROSARIO AERO',
    '23122026    22          80  1006.0   90    9     ROSARIO AERO',
])


def test_lectura_del_dato_horario_del_smn():
    obs = v.leer_smn(LINEAS_SMN)
    # Hora oficial argentina, UTC−3: las 0 son las 03 UTC y las 21 son las 00 UTC del día siguiente.
    assert obs == {datetime(2026, 12, 23, 3, tzinfo=UTC): 24.5, datetime(2026, 12, 24, 0, tzinfo=UTC): -1.5}


def test_errores_y_json_publicado():
    h = lambda d, hh: datetime(2026, 12, d, hh, tzinfo=UTC)  # noqa: E731
    obs = {h(22, 12): 20.0, h(23, 12): 30.0, h(23, 13): 30.0, h(20, 12): 10.0}
    pronosticos = {
        'ecmwf_ifs': {1: {h(22, 12): 21.0, h(23, 12): 27.0, h(23, 13): 31.0, h(20, 12): 15.0}},
        'ncep_gfs013': {1: {h(23, 13): 29.0}},
    }
    # Ventana del 22 al 23: la hora del 20 queda afuera.
    e = v.errores(pronosticos['ecmwf_ifs'][1], obs, date(2026, 12, 22), date(2026, 12, 23))
    assert e == {'ema': pytest.approx(5 / 3, abs=1e-3), 'sesgo': pytest.approx(-1 / 3, abs=1e-3), 'casos': 3}

    datos = v.armar(pronosticos, obs, date(2026, 12, 23), datetime(2026, 12, 24, 7, 12, tzinfo=UTC))
    assert datos['calculado'] == '2026-12-24T07:12:00Z'
    assert datos['estacion']['oaci'] == 'SAAR' and datos['estacion']['nombre'] == 'Rosario Aero'
    corta, larga = datos['ventanas']
    assert (corta['dias'], corta['desde'], corta['hasta']) == (30, '2026-11-24', '2026-12-23')
    assert (larga['dias'], larga['desde']) == (90, '2026-09-25')
    assert list(corta['modelos']) == ['ecmwf_ifs', 'ncep_gfs013', 'dwd_icon']
    ecmwf = corta['modelos']['ecmwf_ifs']
    assert [x['dia'] for x in ecmwf] == list(range(1, 8))
    assert ecmwf[0] == {'dia': 1, 'ema': 2.5, 'sesgo': 1.0, 'casos': 4}
    assert ecmwf[1] == {'dia': 2, 'ema': None, 'sesgo': None, 'casos': 0}
    assert corta['modelos']['ncep_gfs013'][0] == {'dia': 1, 'ema': 1.0, 'sesgo': -1.0, 'casos': 1}
    assert corta['modelos']['dwd_icon'][0]['casos'] == 0
