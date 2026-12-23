from datetime import date, datetime, timezone

from trabajos import crudo, pasado, pedidos
from trabajos.estaciones import ESTACIONES, POR_OACI, grados


def test_estaciones_de_la_lista_del_smn():
    rosario = POR_OACI['SAAR']
    assert (rosario.omm, rosario.lat, round(rosario.lon, 4)) == (87480, -32.9, -60.7667)
    assert grados(-33, 0) == -33
    assert [e.oaci for e in ESTACIONES if e.metar_completo] == ['SAAR', 'SAAV']


def test_tramos_anuales_no_cruzan_de_año():
    assert pasado.tramos_anuales(date(2024, 2, 1), date(2026, 12, 22)) == [
        (date(2024, 2, 1), date(2024, 12, 31)),
        (date(2025, 1, 1), date(2025, 12, 31)),
        (date(2026, 1, 1), date(2026, 12, 22)),
    ]


def test_costo_como_lo_cuenta_open_meteo():
    # Medido con X-RateLimit-Cost: un año de 21 series cuenta 55 llamadas.
    assert round(pasado.costo_open_meteo(21, date(2025, 1, 1), date(2025, 12, 31))) == 55
    assert pasado.costo_open_meteo(1, date(2025, 1, 1), date(2025, 1, 1)) == 1
    assert pasado.costo_open_meteo(5, date(2025, 1, 1), date(2025, 1, 15), lugares=7) == 7 * 15 / 14


def test_variables_por_estacion():
    assert len(pasado.variables(POR_OACI['SAAR'])) == 5 * 7
    assert len(pasado.variables(POR_OACI['SAAP'])) == 3 * 7
    assert pasado.variables(POR_OACI['SAAP'])[:2] == ['temperature_2m_previous_day1', 'temperature_2m_previous_day2']


def test_pedidos_de_open_meteo():
    pedidos = pasado.pedidos_open_meteo()
    claves = [p.clave for p in pedidos]
    assert len(claves) == len(set(claves))
    # ECMWF de 9 km empieza el 01/10/2025: dos tramos por estación.
    assert sum('/ecmwf_ifs/' in c for c in claves) == 2 * len(ESTACIONES)
    total = sum(p.costo for p in pedidos)
    assert 11_000 < total < 13_000
    rosario = next(p for p in pedidos if '/gfs_global/SAAR/2025-01-01_2025-12-31' in p.clave)
    assert 'latitude=-32.9000&longitude=-60.7667' in rosario.url
    assert 'elevation=nan&cell_selection=nearest' in rosario.url
    assert 'wind_gusts_10m_previous_day7' in rosario.url
    assert len(crudo.metadatos(rosario.url, datetime(2026, 12, 23, tzinfo=timezone.utc))['fuente']) < 2000


def test_pedidos_de_observaciones():
    smn = pasado.pedidos_smn()
    assert len(smn) == (pasado.FIN - pasado.INICIO).days + 1
    assert smn[0].clave == 'smn/datohorario/2024/datohorario20240201.txt.gz'
    assert smn[0].url.endswith('file=observaciones/datohorario20240201.txt')
    og = pasado.pedidos_ogimet()
    febrero = next(p for p in og if p.clave == 'ogimet/synop/87480/2024-02.txt.gz')
    assert febrero.url.endswith('block=87480&begin=202402010000&end=202402292359')
    diciembre = next(p for p in og if p.clave == 'ogimet/synop/87480/2026-12.txt.gz')
    assert diciembre.url.endswith('begin=202612010000&end=202612222359')
    iem = pasado.pedidos_iem()
    assert [p.clave for p in iem] == ['iem/metar/2024.csv.gz', 'iem/metar/2025.csv.gz', 'iem/metar/2026.csv.gz']
    assert 'year2=2026&month2=12&day2=23' in iem[-1].url


def test_presupuesto_por_corrida_y_por_dia():
    assert pasado.presupuesto(0) == pasado.LIMITE_CORRIDA
    assert pasado.presupuesto(pasado.LIMITE_DIA - 100) == 100
    assert pasado.presupuesto(pasado.LIMITE_DIA + 5) == 0


def test_respuestas_que_no_sirven():
    assert pedidos.respuesta_valida('open-meteo', b'{"hourly": {}}')
    assert not pedidos.respuesta_valida('open-meteo', b'{"error": true, "reason": "x"}')
    assert pedidos.respuesta_valida('iem', b'station,valid,metar\nSAAR,...')
    assert not pedidos.respuesta_valida('iem', b'<html>')
    assert pedidos.respuesta_valida('ogimet', b'87480,2024,02,01,00,00,AAXX 01004 87480=')
    assert pedidos.respuesta_valida('ogimet', b'')
    assert not pedidos.respuesta_valida('ogimet', b'<HTML><body>Sorry, too many queries</body>')


def test_crudo_comprime_igual_siempre():
    assert crudo.comprimir(b'abc') == crudo.comprimir(b'abc')
    meta = crudo.metadatos('https://ejemplo.test/?a=ñ', datetime(2026, 12, 23, 10, 0, tzinfo=timezone.utc))
    assert meta['bajado'] == '2026-12-23T10:00:00Z'
    assert meta['fuente'].isascii()
