"""Fase 9, etapa A: las bajadas del pasado (ECMWF IFS, GLM y WRF), sin red."""

import json
from datetime import date, datetime, timedelta, timezone
from urllib.parse import parse_qs, urlsplit

from inmediato import ecmwf, glm, s3, wrf
from trabajos import rayos
from trabajos import wrf as trabajos_wrf

UTC = timezone.utc


# --- ECMWF IFS ---------------------------------------------------------------------

def test_corridas_de_ecmwf_dos_por_dia_hasta_el_9_de_agosto_de_2024_y_cuatro_despues():
    lista = ecmwf.corridas(datetime(2027, 1, 5, tzinfo=UTC))
    assert lista[0] == datetime(2024, 3, 15, 0, tzinfo=UTC)
    assert lista[-1] == datetime(2026, 12, 31, 18, tzinfo=UTC)
    assert datetime(2024, 8, 9, 18, tzinfo=UTC) not in lista
    assert datetime(2024, 8, 9, 12, tzinfo=UTC) in lista
    assert datetime(2024, 8, 10, 6, tzinfo=UTC) in lista
    # 148 días con 2 corridas y 874 con 4 (docs/spike.md, punto 20).
    assert len(lista) == 148 * 2 + 874 * 4 == 3792


def test_no_se_piden_corridas_de_menos_de_24_horas():
    ahora = datetime(2026, 12, 28, 15, tzinfo=UTC)
    assert ecmwf.corridas(ahora)[-1] == datetime(2026, 12, 27, 12, tzinfo=UTC)


def test_cada_pedido_cuesta_7_llamadas_y_pide_las_7_estaciones():
    assert ecmwf.costo() == 7.0
    params = parse_qs(urlsplit(ecmwf.url(datetime(2025, 7, 10, 18, tzinfo=UTC))).query)
    assert params['run'] == ['2025-07-10T18:00']
    assert params['hourly'] == ['precipitation,cape']
    assert params['models'] == ['ecmwf_ifs']
    assert params['forecast_days'] == ['2']
    assert len(params['latitude'][0].split(',')) == 7
    assert params['elevation'] == [','.join(['nan'] * 7)]
    assert params['cell_selection'] == ['nearest']


def test_claves_de_ecmwf():
    c = datetime(2024, 3, 15, 0, tzinfo=UTC)
    assert ecmwf.clave(c) == 'open-meteo/corridas/ecmwf_ifs/2024/03/15/00Z.json.gz'
    assert ecmwf.clave_no_disponible(c) == 'open-meteo/corridas/ecmwf_ifs/2024/03/15/00Z-no-disponible.json.gz'


def test_corrida_no_disponible_se_reconoce_por_el_motivo():
    cuerpo = json.dumps({'reason': 'The requested model run is not available. Model: ecmwf_ifs, run: '
                                   '2024-03-14T18:00Z', 'error': True}).encode()
    assert ecmwf.es_no_disponible(cuerpo)
    otro = json.dumps({'reason': "Parameter 'elevation' must have the same number of elements",
                       'error': True}).encode()
    assert not ecmwf.es_no_disponible(otro)
    assert not ecmwf.es_no_disponible(b'<html>')


def test_limites_propio_y_del_registro():
    assert ecmwf.hay_lugar(total=100, propias=6993, gasto=7)
    assert not ecmwf.hay_lugar(total=100, propias=6994, gasto=7)
    assert ecmwf.hay_lugar(total=8993, propias=0, gasto=7)
    assert not ecmwf.hay_lugar(total=8994, propias=0, gasto=7)


# --- GLM ---------------------------------------------------------------------------

def test_satelite_del_dia():
    assert glm.satelite(date(2025, 4, 6))[0] == 'GOES-16'
    assert glm.satelite(date(2025, 4, 7))[0] == 'GOES-19'
    assert 'goes16' in glm.satelite(date(2024, 2, 1))[1]
    assert 'goes19' in glm.satelite(date(2026, 12, 1))[1]


def test_recorte_a_600_km_de_rosario_con_los_segundos_de_la_ventana():
    inicio = datetime(2024, 2, 1, 1, 0, tzinfo=UTC)
    lista = [
        (-32.950004, -60.65, inicio + timedelta(seconds=2.5), 0),      # Rosario
        (-38.0, -60.7, inicio + timedelta(seconds=599.9), 3),          # unos 566 km al sur
        (-39.0, -60.7, inicio + timedelta(seconds=10), 0),             # unos 677 km al sur: afuera
    ]
    salida = glm.recortar(lista, inicio)
    assert salida == [[-32.95, -60.65, 2, 0], [-38.0, -60.7, 599, 3]]


def test_ventana_toma_los_archivos_por_su_hora_de_inicio_y_ordena_como_el_trabajo():
    nombre = 'OR_GLM-L2-LCFA_G16_s2024032{:04d}000_e20240320000200_c20240320000218.nc'
    datos = {'dia': '2024-02-01', 'archivos': [[nombre.format(959), 'x'], [nombre.format(1000), 'x'],
                                               [nombre.format(1009), 'x'], [nombre.format(1010), 'x']],
             'rayos': [[0, -33.0, -60.0, 599, 0], [2, -32.0, -61.0, 590, 0], [1, -32.5, -60.5, 1, 1],
                       [3, -31.0, -60.0, 0, 0], [1, -32.4, -60.5, 1, 0]]}
    assert glm.ventana(datos, datetime(2024, 2, 1, 10, 0, tzinfo=UTC)) == [
        [-32.5, -60.5, 1, 1], [-32.4, -60.5, 1, 0], [-32.0, -61.0, 590, 0]]


def test_dias_del_mes_desde_el_inicio_y_antes_de_hoy():
    assert glm.dias_del_mes('2024-01', date(2026, 12, 28)) == []
    assert len(glm.dias_del_mes('2024-02', date(2026, 12, 28))) == 29
    dias = glm.dias_del_mes('2026-12', date(2026, 12, 28))
    assert dias[0] == date(2026, 12, 1) and dias[-1] == date(2026, 12, 27)


def test_listado_s3_con_fecha_de_llegada():
    xml = ('<ListBucketResult><Contents><Key>GLM-L2-LCFA/2024/032/00/OR_GLM-L2-LCFA_G16_s20240320000000_'
           'e20240320000200_c20240320000218.nc</Key><LastModified>2024-02-01T00:00:46.000Z</LastModified>'
           '<ETag>"x"</ETag><Size>685863</Size></Contents></ListBucketResult>')
    (clave, tam, fecha), = s3.leer_listado(xml)
    assert tam == 685863
    assert fecha == datetime(2024, 2, 1, 0, 0, 46, tzinfo=UTC)
    assert rayos.inicio_de_archivo(clave) == datetime(2024, 2, 1, 0, 0, 0, tzinfo=UTC)


# --- WRF ---------------------------------------------------------------------------

REJILLA = trabajos_wrf.Rejilla(nx=999, ny=1249, x0=-1996000.0, y0=-2496000.0, dx=4000.0, dy=4000.0,
                               paralelos=(-35.0, -35.0), meridiano_central=-65.0,
                               latitud_origen=-34.9999885559082, radio_tierra=6370000.0)


def test_celda_del_wrf_de_cada_estacion():
    # Comprobado el 28/12/2026 contra la latitud y longitud de las celdas del archivo: en las 7
    # estaciones es la celda de centro más cercano, a menos de 2,5 km.
    assert wrf.celda(REJILLA, -32.9, -60.766666) == (598, 680)
    assert wrf.celda(REJILLA, -31.7, -60.8) == (598, 714)
    assert wrf.celda(REJILLA, -33.0, -58.6) == (648, 675)
    assert wrf.celda(REJILLA, 10.0, -60.0) is None


def test_corridas_del_mes_del_wrf():
    ahora = datetime(2026, 12, 28, 15, tzinfo=UTC)
    lista = wrf.corridas_del_mes('2024-02', ahora)
    assert lista[0] == datetime(2024, 2, 1, 0, tzinfo=UTC) and len(lista) == 29 * 4
    assert wrf.corridas_del_mes('2026-12', ahora)[-1] == datetime(2026, 12, 27, 12, tzinfo=UTC)
    assert wrf.clave(datetime(2024, 2, 1, 6, tzinfo=UTC)) == 'smn/wrf/pp-estaciones/2024/02/01/06Z.json.gz'
