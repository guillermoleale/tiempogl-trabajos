import io
from datetime import datetime, timezone

import h5py
import numpy as np

from trabajos import wrf

UTC = timezone.utc
CORRIDA = datetime(2026, 12, 23, 6, tzinfo=UTC)


def archivo_wrf(pp: np.ndarray, t2: np.ndarray) -> h5py.File:
    """Archivo abierto con la misma forma que una salida horaria del WRF del SMN, en chico."""
    ny, nx = pp.shape
    buf = io.BytesIO()
    f = h5py.File(buf, 'w')
    f['x'] = (np.arange(nx, dtype=np.float32) - (nx - 1) / 2) * 4000
    f['y'] = (np.arange(ny, dtype=np.float32) - (ny - 1) / 2) * 4000
    f['PP'] = pp[np.newaxis].astype(np.float32)
    f['T2'] = t2[np.newaxis].astype(np.float32)
    lcc = f.create_dataset('Lambert_Conformal', data=np.int32(0))
    lcc.attrs['grid_mapping_name'] = 'lambert_conformal_conic'
    lcc.attrs['standard_parallel'] = np.array([-35.0, -35.0], dtype=np.float32)
    lcc.attrs['longitude_of_central_meridian'] = np.array([-65.0], dtype=np.float32)
    lcc.attrs['latitude_of_projection_origin'] = np.array([-34.99999], dtype=np.float32)
    lcc.attrs['earth_radius'] = np.array([6370000.0])
    return f


def test_clave_de_archivo_como_open_meteo():
    validez = datetime(2026, 12, 24, 18, tzinfo=UTC)
    assert wrf.clave_archivo(CORRIDA, validez, 'temperature_2m') == \
        'wrf/2026/12/23/0600Z/2026-12-24T1800/temperature_2m.gz'
    assert wrf.prefijo_corrida(CORRIDA) == 'DATA/WRF/DET/2026/12/23/06/WRFDETAR_01H_20261223_06_'


def test_corridas_candidatas_de_la_mas_nueva_a_la_mas_vieja():
    ahora = datetime(2026, 12, 23, 13, 15, tzinfo=UTC)
    assert wrf.corridas_candidatas(ahora) == [
        datetime(2026, 12, 23, 12, tzinfo=UTC), datetime(2026, 12, 23, 6, tzinfo=UTC),
        datetime(2026, 12, 23, 0, tzinfo=UTC), datetime(2026, 12, 22, 18, tzinfo=UTC),
    ]


def test_corrida_completa_solo_con_las_73_salidas_horarias():
    prefijo = wrf.prefijo_corrida(CORRIDA)
    claves = [(f'{prefijo}{h:03d}.nc', 30_000_000) for h in range(73)]
    # Los archivos de 10 min y los diarios tienen otro prefijo y no cuentan.
    claves.append(('DATA/WRF/DET/2026/12/23/06/WRFDETAR_24H_20261223_06_002.nc', 8_000_000))
    salidas = wrf.salidas_de_listado(claves, CORRIDA)
    assert sorted(salidas) == list(range(73))
    assert salidas[12] == (f'{prefijo}012.nc', 30_000_000)
    assert wrf.corrida_completa(salidas)
    del salidas[72]
    assert not wrf.corrida_completa(salidas)


def test_lee_la_grilla_y_la_proyeccion_del_archivo():
    f = archivo_wrf(np.zeros((5, 7)), np.zeros((5, 7)))
    rejilla = wrf.leer_rejilla(f)
    assert (rejilla.nx, rejilla.ny) == (7, 5)
    assert (rejilla.x0, rejilla.y0, rejilla.dx, rejilla.dy) == (-12000.0, -8000.0, 4000.0, 4000.0)
    assert rejilla.paralelos == (-35.0, -35.0)
    assert rejilla.meridiano_central == -65.0
    assert abs(rejilla.latitud_origen + 34.99999) < 1e-5
    assert rejilla.radio_tierra == 6370000.0


def test_el_archivo_publicado_guarda_cada_celda_en_su_lugar():
    # Valores distintos en cada celda: la fila 0 es la del sur, como en el archivo del SMN.
    ny, nx = 5, 7
    t2 = np.arange(ny * nx, dtype=np.float64).reshape(ny, nx) * 1.237 - 13.004
    pp = np.zeros((ny, nx))
    pp[0, 1] = 0.054
    pp[0, 2] = 0.056
    pp[4, 6] = 59.333714
    pp[2, 3] = wrf.RELLENO_SMN
    f = archivo_wrf(pp, t2)
    rejilla = wrf.leer_rejilla(f)
    variables = wrf.leer_variables(f, rejilla)
    validez = datetime(2026, 12, 23, 7, tzinfo=UTC)

    cab_t, t_pub = wrf.leer_archivo(wrf.armar_archivo(
        wrf.armar_cabecera(rejilla, CORRIDA, validez, 'temperature_2m'), variables['temperature_2m']))
    cab_p, p_pub = wrf.leer_archivo(wrf.armar_archivo(
        wrf.armar_cabecera(rejilla, CORRIDA, validez, 'precipitation'), variables['precipitation']))

    assert cab_t['variableSmn'] == 'T2' and cab_t['unidad'] == '°C'
    assert cab_p['variableSmn'] == 'PP' and cab_p['unidad'] == 'mm'
    assert cab_t['corrida'] == '2026-12-23T06:00:00Z' and cab_t['validez'] == '2026-12-23T07:00:00Z'
    assert (cab_t['nx'], cab_t['ny'], cab_t['escala'], cab_t['sinDato']) == (7, 5, 0.01, -32768)
    assert cab_t['fueraDeRango'] == 0
    # Redondeo a centésimas, nada más: cada celda difiere del original en media centésima o menos.
    assert np.max(np.abs(t_pub - t2.astype(np.float32))) <= 0.005 + 1e-6
    assert p_pub[0, 1] == 0.05 and p_pub[0, 2] == 0.06
    assert abs(p_pub[4, 6] - 59.33) < 1e-9
    assert np.isnan(p_pub[2, 3]) and np.isnan(p_pub).sum() == 1


def test_valores_fuera_del_rango_de_16_bits_quedan_sin_dato_y_se_cuentan():
    valores = np.array([[0.0, 400.0, -400.0, 327.67]])
    datos, fuera = wrf.codificar(valores)
    assert fuera == 2
    publicados = wrf.decodificar(datos, 4, 1)
    assert publicados[0, 0] == 0 and abs(publicados[0, 3] - 327.67) < 1e-9
    assert np.isnan(publicados[0, 1]) and np.isnan(publicados[0, 2])


def test_bytes_bajos_primero():
    datos, _ = wrf.codificar(np.array([[2.56, -0.01]]))
    # 256 = 0x0100 y -1 = 0xFFFF: primero los bajos (00, FF), después los altos (01, FF).
    assert datos == bytes([0x00, 0xFF, 0x01, 0xFF])


def test_indice_con_las_horas_1_a_72():
    ahora = datetime(2026, 12, 23, 9, 15, tzinfo=UTC)
    indice = wrf.armar_indice(CORRIDA, ahora)
    assert indice['corrida'] == '2026-12-23T06:00:00Z'
    assert indice['publicada'] == '2026-12-23T09:15:00Z'
    assert indice['horas'][0] == '2026-12-23T07:00:00Z'
    assert indice['horas'][-1] == '2026-12-26T06:00:00Z'
    assert len(indice['horas']) == 72
    assert indice['variables'] == ['precipitation', 'temperature_2m']
    assert indice['licencia'] == 'CC BY 2.5 AR'
    assert wrf.corrida_publicada(None) is None
    assert wrf.corrida_publicada(b'{"corrida":"2026-12-23T06:00:00Z"}') == CORRIDA
