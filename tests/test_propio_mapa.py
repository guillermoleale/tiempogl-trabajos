"""Pruebas sin red del modelo propio en el mapa (Fase 8, etapa D).

La de aceptación sin red es `test_un_dia_que_no_pasa_la_compuerta_de_traslado_no_se_publica`. Las que
comparan con S3 y con la API están en test_propio_mapa_publicado.py.
"""

import json
import math
from datetime import datetime, timedelta, timezone

import numpy as np

from trabajos import propio, propio_mapa as pm, red, wrf
from trabajos.estaciones import ESTACIONES

UTC = timezone.utc
AHORA = datetime(2026, 12, 27, 22, 15, tzinfo=UTC)
CORRIDA = datetime(2026, 12, 27, 12, tzinfo=UTC)


def test_la_zona_cubre_las_7_estaciones_con_margen_y_centra_una_celda_en_rosario():
    zona = pm.armar_zona()
    lat, lon = zona.puntos()
    assert lat.shape == (zona.ny, zona.nx)
    assert lat[zona.fila, zona.columna] == propio.ESTACION.lat
    assert lon[zona.fila, zona.columna] == propio.ESTACION.lon
    b = zona.bordes()
    for e in ESTACIONES:
        km_lat = min(e.lat - b['sur'], b['norte'] - e.lat) * pm.KM_POR_GRADO
        km_lon = min(e.lon - b['oeste'], b['este'] - e.lon) * pm.KM_POR_GRADO * math.cos(math.radians(e.lat))
        assert min(km_lat, km_lon) >= pm.MARGEN_KM, e.oaci
    # Sin margen de más: no sobra una fila ni una columna entera.
    assert (zona.ny, zona.nx) == (35, 43)


def test_celda_de_rosario_aero_en_cada_grilla():
    """Las celdas que la prueba de lectura del 24/12/2026 comparó con la API (docs/spike.md, punto 19)."""
    zona = pm.armar_zona()
    esperadas = {'ecmwf_ifs025': (228, 477), 'ecmwf_ifs': (0, 5269089), 'gfs_global': (487, 1017)}
    for modelo, celda in esperadas.items():
        c = pm.celdas_de(pm.GRILLAS[modelo], zona)
        assert (c.y[zona.fila, zona.columna], c.x[zona.fila, zona.columna]) == celda, modelo
    assert pm.Gaussiana(1280).forma == (1, 6599680)


def test_grilla_nativa_toma_la_celda_de_centro_mas_cercano():
    lat = np.array([-33.0, -32.95, -32.9, 10.0], dtype=np.float32)
    lon = np.array([-60.8, -60.75, -60.7, 0.0], dtype=np.float32)
    nativa = pm.Nativa(lat, lon)
    y, x = nativa.indices(np.array([[-32.91, -32.99]]), np.array([[-60.71, -60.79]]))
    assert y.tolist() == [[0, 0]] and x.tolist() == [[2, 0]]


def test_recorte_lee_solo_el_rectangulo_de_las_celdas():
    pedidos = []

    def leer(rect):
        pedidos.append(rect)
        filas, columnas = rect
        return np.arange(100).reshape(10, 10)[filas, columnas]

    celdas = pm.Celdas((10, 10), np.array([[2, 3], [4, 4]]), np.array([[5, 5], [6, 7]]))
    assert celdas.recortar(leer).tolist() == [[25, 35], [46, 47]]
    assert pedidos == [(slice(2, 5), slice(5, 8))]


def test_lectura_por_rangos_junta_los_bloques_seguidos(monkeypatch):
    contenido = bytes(range(256)) * 2048
    pedidos = []

    def pedir(url, encabezados=None, **_):
        desde, hasta = map(int, encabezados['Range'].removeprefix('bytes=').split('-'))
        pedidos.append((desde, hasta))
        return contenido[desde:hasta + 1]

    monkeypatch.setattr(red, 'pedir', pedir)
    monkeypatch.setattr(red, 'largo', lambda url, **_: len(contenido))
    fs = pm.RangosS3()
    b = fs.BLOQUE
    assert fs.cat_file('x.om', 10, 3 * b + 5) == contenido[10:3 * b + 5]
    assert pedidos == [(0, 4 * b - 1)]
    assert fs.cat_file('x.om', b, 2 * b) == contenido[b:2 * b]
    assert len(pedidos) == 1
    assert fs.cat_file('x.om', -100) == contenido[-100:]
    assert pedidos[-1] == (len(contenido) - b, len(contenido) - 1)


def meta_s3(inicio: datetime, horas: int, completa: bool = True) -> bytes:
    return json.dumps({
        'completed': completa, 'reference_time': inicio.strftime('%Y-%m-%dT%H:%M:%SZ'),
        'valid_times': [(inicio + timedelta(hours=h)).strftime('%Y-%m-%dT%H:%MZ') for h in range(0, horas + 1, 6)],
    }).encode()


def test_corrida_de_s3_sin_terminar_usa_la_anterior(monkeypatch):
    respuestas = {
        'data_spatial/jma_gsm/latest.json': meta_s3(CORRIDA, 132, completa=False),
        'data_spatial/jma_gsm/2026/12/27/0600Z/meta.json': meta_s3(CORRIDA - timedelta(hours=6), 132),
    }
    monkeypatch.setattr(red, 'pedir', lambda url, **_: respuestas[url.split('.com/', 1)[1]])
    c = pm.buscar_corrida('jma_gsm', AHORA)
    assert c.inicio == CORRIDA - timedelta(hours=6) and c.dominio == 'jma_gsm'
    assert max(c.horas) == CORRIDA - timedelta(hours=6) + timedelta(hours=132)
    # Una corrida terminada pero de más de 36 h deja al modelo sin dato.
    assert pm.buscar_corrida('jma_gsm', AHORA + timedelta(days=2)) is None


def ajuste(traslado_pasa=(4, 5, 6, 7), calculado='2026-12-21T09:00:00Z', sin_traslado=False):
    dias = []
    for n in range(1, 8):
        promedio = n >= 4
        d = {'dia': n, 'metodo': 'promedio' if promedio else 'regresion', 'modelos': ['gfs_global', 'icon_global'],
             'constante': 0.0 if promedio else 1.0,
             'pesos': {'gfs_global': 0.5, 'icon_global': 0.5} if promedio else {'gfs_global': 0.7, 'icon_global': 0.2},
             'mejorModelo': 'gfs_global', 'pasa': True, 'motivo': None, 'compuerta': {'pasa': True}}
        if not sin_traslado:
            d['traslado'] = {'pasa': n in traslado_pasa, 'meses': 30, 'ganados': 30 if n in traslado_pasa else 23}
        dias.append(d)
    return {'version': 1, 'calculado': calculado, 'estacion': 'SAAR', 'variable': 'wind_speed_10m',
            'entrenamiento': {'desde': '2026-09-22', 'hasta': '2026-12-20', 'dias': 90}, 'dias': dias}


def corridas(horas_icon=180, horas_gfs=240, inicio_icon=CORRIDA):
    return {
        'gfs_global': pm.CorridaS3('gfs_global', 'ncep_gfs013', CORRIDA,
                                   frozenset(CORRIDA + timedelta(hours=h) for h in range(horas_gfs + 1))),
        'icon_global': pm.CorridaS3('icon_global', 'dwd_icon_global_native', inicio_icon,
                                    frozenset(inicio_icon + timedelta(hours=h) for h in range(horas_icon + 1))),
    }


def test_un_dia_que_no_pasa_la_compuerta_de_traslado_no_se_publica():
    """Los días 1 a 3 pasan la compuerta de Rosario Aero (el panel los muestra) pero no la de traslado."""
    base, horas = pm.horas_del_mapa(ajuste(), corridas(), AHORA)
    assert base == CORRIDA
    assert {n for _, n in horas} == {4, 5, 6, 7}
    assert all(h.hour in pm.HORAS_UTC for h, _ in horas)
    assert horas[0] == (CORRIDA + timedelta(hours=78), 4)
    # Sin el día 5 en la compuerta de traslado, sus horas no van.
    _, horas = pm.horas_del_mapa(ajuste(traslado_pasa=(4, 6, 7)), corridas(), AHORA)
    assert 5 not in {n for _, n in horas}
    # Un ajuste de antes de la etapa D, sin compuerta de traslado, no pone nada en el mapa.
    assert pm.horas_del_mapa(ajuste(sin_traslado=True), corridas(), AHORA)[1] == []
    # Ni un ajuste vencido.
    assert pm.horas_del_mapa(ajuste(calculado='2026-12-01T09:00:00Z'), corridas(), AHORA)[1] == []


def test_una_hora_entra_solo_si_todos_los_modelos_del_dia_la_tienen():
    _, horas = pm.horas_del_mapa(ajuste(), corridas(horas_icon=120), AHORA)
    assert max(h for h, _ in horas) == CORRIDA + timedelta(hours=120)
    assert {n for _, n in horas} == {4, 5}


def test_el_dia_se_cuenta_desde_la_corrida_mas_vieja_de_las_entradas():
    vieja = CORRIDA - timedelta(hours=6)
    base, horas = pm.horas_del_mapa(ajuste(), corridas(inicio_icon=vieja), AHORA)
    assert base == vieja
    assert horas[0] == (vieja + timedelta(hours=78), 4)


def test_combinar_aplica_el_ajuste_a_la_velocidad_de_cada_modelo():
    dia = {'constante': -2.0, 'pesos': {'gfs_global': 0.5, 'icon_global': 0.5}}
    gfs = np.array([[10.0, 1.0, np.nan]])
    icon = np.array([[20.0, 1.0, 5.0]])
    hora = CORRIDA + timedelta(hours=96)
    assert np.allclose(pm.combinar(dia, {'gfs_global': gfs, 'icon_global': icon}, hora), [[13.0, 0.0, np.nan]],
                       equal_nan=True)
    # Es la cuenta del panel: el promedio de las velocidades, no la velocidad del promedio de u y v.
    assert propio.valor(-2.0, dia['pesos'], {'gfs_global': 10.0, 'icon_global': 20.0}) == 13.0


def test_combinar_usa_los_coeficientes_de_la_hora_utc():
    """Ajuste de la versión 2: una constante y un peso por hora UTC."""
    dia = {'constante': [float(h) for h in range(24)],
           'pesos': {'gfs_global': [0.5] * 24, 'icon_global': [0.5 if h != 18 else 0.0 for h in range(24)]}}
    gfs, icon = np.array([[10.0]]), np.array([[20.0]])
    seis = datetime(2026, 12, 28, 6, tzinfo=UTC)
    dieciocho = datetime(2026, 12, 28, 18, tzinfo=UTC)
    assert pm.combinar(dia, {'gfs_global': gfs, 'icon_global': icon}, seis)[0, 0] == 6 + 15
    assert pm.combinar(dia, {'gfs_global': gfs, 'icon_global': icon}, dieciocho)[0, 0] == 18 + 5


def test_archivo_del_mapa_en_grados_y_en_m_por_s():
    zona = pm.armar_zona()
    c = corridas()
    dia = ajuste()['dias'][3]
    kmh = np.full((zona.ny, zona.nx), 36.0)
    kmh[0, 0] = np.nan
    publicado = AHORA
    cuerpo = wrf.armar_archivo(pm.cabecera(zona, dia, CORRIDA + timedelta(hours=78), CORRIDA, c, publicado),
                               kmh / pm.KMH_POR_MS)
    cab, valores = wrf.leer_archivo(cuerpo)
    assert cab['formato'] == wrf.FORMATO and cab['proyeccion'] == {'tipo': 'latlon'}
    assert cab['unidad'] == 'm/s' and cab['variable'] == 'wind_speed_10m'
    assert (cab['nx'], cab['ny'], cab['dx'], cab['dy']) == (43, 35, 0.1, 0.1)
    assert abs(cab['y0'] + cab['dy'] * zona.fila - propio.ESTACION.lat) < 1e-6
    assert abs(cab['x0'] + cab['dx'] * zona.columna - propio.ESTACION.lon) < 1e-6
    assert cab['dia'] == 4 and cab['corrida'] == '2026-12-27T12:00:00Z'
    assert cab['entradas'] == [{'modelo': 'gfs_global', 'corrida': '2026-12-27T12:00:00Z'},
                               {'modelo': 'icon_global', 'corrida': '2026-12-27T12:00:00Z'}]
    assert np.isnan(valores[0, 0]) and valores[zona.fila, zona.columna] == 10.0
    assert pm.clave_archivo(publicado, CORRIDA + timedelta(hours=78)) == \
        'propio/mapa/2026/12/27/2215Z/2026-12-30T1800/wind_speed_10m.gz'


def test_indice_y_sin_cambios():
    zona = pm.armar_zona()
    a, c = ajuste(), corridas()
    base, horas = pm.horas_del_mapa(a, c, AHORA)
    indice = pm.armar_indice(a, c, base, horas, zona, AHORA, AHORA)
    assert indice['carpeta'] == 'propio/mapa/2026/12/27/2215Z'
    assert indice['baseDias'] == '2026-12-27T12:00:00Z'
    assert [d['enMapa'] for d in indice['dias']] == [False, False, False, True, True, True, True]
    assert [d['pasa'] for d in indice['dias']] == [True] * 7
    assert indice['horas'][0] == {'hora': '2026-12-30T18:00:00Z', 'dia': 4}
    texto = json.dumps(indice).encode()
    assert pm.sin_cambios(texto, a, c)
    assert not pm.sin_cambios(texto, ajuste(calculado='2026-12-28T09:00:00Z'), c)
    assert not pm.sin_cambios(texto, a, corridas(inicio_icon=CORRIDA + timedelta(hours=6)))
    assert not pm.sin_cambios(None, a, c)
