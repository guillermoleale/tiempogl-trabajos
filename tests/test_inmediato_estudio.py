"""Fase 9, etapa A: el cálculo de las filas y la compuerta, con datos armados a mano, sin red."""

import gzip
import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from inmediato import calculo, celdas, compuerta, datos, filas, glm, reglas
from trabajos.estaciones import POR_OACI

UTC = timezone.utc
DIA = datetime(2024, 2, 1, tzinfo=UTC)


# --- METAR -------------------------------------------------------------------------

@pytest.mark.parametrize('parte, esperado', [
    ('SAAR 281200Z 36010KT 9999 -RA SCT030 25/20 Q1010', True),
    ('SAAR 281200Z 36010KT 9999 TSRA FEW030CB 25/20 Q1010', True),
    ('SAAR 281200Z 36010KT 9999 +SHRA BKN020 25/20 Q1010', True),
    ('SAAR 281200Z 36010KT 9999 RADZ OVC010 18/17 Q1010', True),
    ('SAAR 281200Z 36010KT 9999 GR SCT030 25/20 Q1010', True),
    ('SAAR 281200Z 36010KT 9999 TS FEW030CB 25/20 Q1010', False),
    ('SAAR 281200Z 36010KT 9999 VCSH SCT030 25/20 Q1010', False),
    ('SAAR 281200Z 36010KT 9999 SCT030 25/20 Q1010 RERA', False),
    ('SAAR 281200Z 36010KT CAVOK 25/20 Q1010 TEMPO TSRA', False),
    ('SAAR 281200Z 36010KT CAVOK 25/20 Q1010 RMK RA', False),
    ('SAAR 281200Z 36010KT 5000 BR SCT030 25/20 Q1010', False),
])
def test_precipitacion_solo_en_el_tiempo_presente_del_cuerpo(parte, esperado):
    assert datos.precipitacion_en_parte(parte) is esperado


def test_el_ultimo_parte_es_anterior_a_t0_y_vence_a_las_2_horas():
    hora = np.array([0, 3600, 7200], dtype=np.int64)
    lluvia = np.array([True, False, True])
    assert calculo.ultimo_parte(hora, lluvia, 3600) == 1.0        # el de las 01 todavía no cuenta en t0 = 01
    assert calculo.ultimo_parte(hora, lluvia, 3601) == 0.0
    assert calculo.ultimo_parte(hora, lluvia, 7200 + 2 * 3600) == 1.0
    assert calculo.ultimo_parte(hora, lluvia, 7200 + 2 * 3600 + 1) == 0.0   # vencido
    assert calculo.ultimo_parte(hora[:0], lluvia[:0], 3600) == 0.0


def test_el_parte_con_demora_entra_cuando_ya_se_podia_leer():
    p = datos.Partes(np.array([0, 3600], dtype=np.int64), np.array([False, True]))
    t0 = np.array([3600 + 600, 3600 + 1200])
    assert filas.partes_leidos(p, t0, 0).tolist() == [1.0, 1.0]
    assert filas.partes_leidos(p, t0, 900).tolist() == [0.0, 1.0]


def test_lluvia_observada_por_ventana_y_sin_partes_no_observada():
    t = datos.INICIO_S
    p = datos.Partes(np.array([t, t + 3600, t + 3 * 3600], dtype=np.int64), np.array([False, True, False]))
    obs = filas.observado_lluvia(p, np.array([t]))
    assert obs[:, 0].tolist() == [0, 1, -1, 0, -1, -1]


# --- GLM y causalidad --------------------------------------------------------------

def nombre_glm(inicio: datetime) -> str:
    fin = inicio + timedelta(seconds=20)
    def sello(t: datetime) -> str:
        return f'{t:%Y}{t.timetuple().tm_yday:03d}{t:%H%M%S}0'
    return f'OR_GLM-L2-LCFA_G16_s{sello(inicio)}_e{sello(fin)}_c{sello(fin)}.nc'


def dia_glm(rayos_por_archivo: dict[int, list[tuple[float, float]]], llegada_extra: dict[int, int] | None = None,
            archivos: int = 4320, fallidos: tuple[int, ...] = ()) -> dict:
    """Un día del GLM: el archivo k empieza a los 20·k s y llega 30 s después de terminar."""
    llegada_extra = llegada_extra or {}
    lista, rayos = [], []
    for k in range(archivos):
        inicio = DIA + timedelta(seconds=20 * k)
        llegada = inicio + timedelta(seconds=50 + llegada_extra.get(k, 0))
        lista.append([nombre_glm(inicio), llegada.strftime('%Y-%m-%dT%H:%M:%SZ')])
        for lat, lon in rayos_por_archivo.get(k, []):
            rayos.append([k, lat, lon, (20 * k) % 600, 1])
    return {'dia': DIA.date().isoformat(), 'satelite': 'GOES-16', 'archivos': lista, 'rayos': rayos,
            'fallidos': list(fallidos)}


def guardar(tmp_path, datos_dia: dict):
    ruta = tmp_path / 'glm' / '2024' / '02' / '01.json.gz'
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_bytes(gzip.compress(json.dumps(datos_dia).encode()))
    return ruta


SAAR = POR_OACI['SAAR']


def test_un_archivo_entra_si_llego_hasta_90_s_despues_de_t0():
    w = np.array([5, 5, 5])
    fin = datos.INICIO_S + 6 * datos.PASO_S
    llegada = np.array([fin + 90, fin + 91, fin + 90 + 600 * 7])
    assert datos.atraso_en_ventanas(w, llegada).tolist() == [0, 1, datos.ATRASO_TOPE]


def test_las_filas_de_t0_no_ven_el_futuro_ni_los_archivos_que_llegan_tarde(tmp_path):
    # Archivo 177 (ventana 5, la última antes de t0 = índice 6) y archivo 180 (ventana 6, futura).
    base = {170: [(SAAR.lat + 0.3, SAAR.lon)], 177: [(SAAR.lat + 0.2, SAAR.lon)]}
    r = datos.leer_rayos([guardar(tmp_path, dia_glm(base))])
    antes = filas.rasgos_en(r, 6)

    con_futuro = {**base, 180: [(SAAR.lat, SAAR.lon)], 181: [(SAAR.lat + 0.01, SAAR.lon)]}
    r2 = datos.leer_rayos([guardar(tmp_path, dia_glm(con_futuro))])
    for n in antes:
        np.testing.assert_array_equal(filas.rasgos_en(r2, 6)[n], antes[n])

    # Un rayo de la ventana 5 en un archivo que llega 200 s tarde (80 s después de t0 + 90 s):
    # no entra en t0 = 6, sí en t0 = 7.
    tarde = {**base, 176: [(SAAR.lat, SAAR.lon)]}
    r3 = datos.leer_rayos([guardar(tmp_path, dia_glm(tarde, llegada_extra={176: 200}))])
    for n in antes:
        np.testing.assert_array_equal(filas.rasgos_en(r3, 6)[n], antes[n])
    assert filas.rasgos_en(r3, 7)['distancia'][0, 0, 0] < np.log1p(1.0)


def test_la_distancia_es_la_del_rayo_mas_cercano_de_la_ultima_hora(tmp_path):
    # Archivo 100: ventana 3. Archivo 175: ventana 5.
    r = datos.leer_rayos([guardar(tmp_path, dia_glm({100: [(SAAR.lat + 0.5, SAAR.lon)],
                                                      175: [(SAAR.lat + 0.2, SAAR.lon)]}))])
    esperado = glm.distancia_km(np.array([SAAR.lat + 0.2]), np.array([SAAR.lon]), SAAR.lat, SAAR.lon)[0]
    for i in (6, 9, 11):
        np.testing.assert_allclose(np.expm1(filas.rasgos_en(r, i)['distancia'][0, :, 0]), esperado)
    # Pasada la hora, ya no está: distancia máxima.
    assert np.expm1(filas.rasgos_en(r, 12)['distancia'][0, 0, 0]) == pytest.approx(reglas.DISTANCIA_MAXIMA_KM)


def test_una_hora_con_archivos_de_menos_no_se_observa(tmp_path):
    # El archivo 190 falla: la ventana 6 queda con 29. El rayo del archivo 200 cae en la ventana 6.
    r = datos.leer_rayos([guardar(tmp_path, dia_glm({200: [(SAAR.lat, SAAR.lon)]}, fallidos=(190,)))])
    i = np.array([6, 12, 30])
    assert filas.observado_rayos(r, i, 180)[0, 0].tolist() == [-1, 0, 0]
    assert filas.observado_rayos(r, i, 179)[0, 0].tolist() == [1, 0, 0]
    assert filas.observado_rayos(r, i, 180)[0, 1].tolist() == [0, 0, 0]   # k = 1: ventanas 12 a 17
    assert filas.persistencia_rayos(r, np.array([12, 18, 24]))[0].tolist() == [1.0, 0.0, 0.0]


# --- Celdas ------------------------------------------------------------------------

def rayos_en(x_km: float, y_km: float, n: int = 20, radio_km: float = 3.0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(abs(int(x_km * 1000 + y_km)) + n)
    x = x_km + rng.uniform(-radio_km, radio_km, n)
    y = y_km + rng.uniform(-radio_km, radio_km, n)
    lat = celdas.CENTRO.lat + np.degrees(y / celdas.RADIO_TIERRA_KM)
    lon = celdas.CENTRO.lon + np.degrees(x / (celdas.RADIO_TIERRA_KM * celdas.COS0))
    return lat, lon


def test_dos_grupos_separados_son_dos_celdas():
    lat1, lon1 = rayos_en(-100, 0)
    lat2, lon2 = rayos_en(100, 0)
    c = celdas.detectar(*celdas.a_plano(np.concatenate([lat1, lat2]), np.concatenate([lon1, lon2])))
    assert len(c) == 2
    assert sorted(c[:, 2].tolist()) == [20.0, 20.0]


def test_una_celda_que_avanza_hacia_la_estacion_se_acerca_con_el_horizonte():
    # 60 km/h hacia el este: 10 km por ventana. La última posición está en x = −100 km.
    ventanas = [rayos_en(-130 + 10 * v, 0) for v in range(4)]
    tabla, tau = celdas.celdas_vigentes(ventanas)
    assert len(tabla) == 1
    assert tabla[0, celdas.VX] == pytest.approx(60, abs=5)
    # Una estación 500 km al este: la celda se acerca en todos los horizontes.
    r = celdas.rasgos(tabla, tau, np.array([[400.0, 0.0]]), calculo.HORIZONTES_H)
    assert np.all(np.diff(r[0, :, 0]) < 0)
    assert r[0, 0, 1] == 20
    # Una 200 km al este: la celda pasa por encima entre las 3 y las 4 h, y después se aleja.
    d = celdas.rasgos(tabla, tau, np.array([[100.0, 0.0]]), calculo.HORIZONTES_H)[0, :, 0]
    assert d[3] == 0 and d[2] > 0 and d[5] > d[4] > 0


def test_una_celda_que_crece_tiene_tendencia_positiva_y_una_que_se_apaga_sigue_un_rato():
    ventanas = [rayos_en(0, 0, 5), rayos_en(5, 0, 5), rayos_en(10, 0, 10), rayos_en(15, 0, 40)]
    tabla, _ = celdas.celdas_vigentes(ventanas)
    assert tabla[-1, celdas.TENDENCIA] == pytest.approx(np.log1p(40) - np.log1p(10))
    # La celda de la ventana anterior que no sigue vale todavía; la de dos ventanas atrás, no.
    ventanas = [rayos_en(-300, 0), rayos_en(0, 0), rayos_en(300, 0), (np.array([]), np.array([]))]
    tabla, tau = celdas.celdas_vigentes(ventanas)
    assert len(tabla) == 1 and tabla[0, celdas.X] == pytest.approx(300, abs=3)
    assert tau[0] == pytest.approx(-0.25)


def test_sin_celdas_la_distancia_es_la_maxima():
    vacias = [(np.array([]), np.array([]))] * calculo.VENTANAS_ENTRADA
    x = calculo.rasgos_de_rayos(vacias, ('SAAR',))
    assert np.expm1(x['celdas'][0, :, 0]) == pytest.approx(reglas.DISTANCIA_MAXIMA_KM)
    assert x['celdas'][0, :, 1:].tolist() == [[0.0, 0.0]] * 6


def test_la_lluvia_suma_el_ultimo_parte_igual_en_el_estudio_y_en_el_calculo():
    vacias = [(np.array([]), np.array([]))] * calculo.VENTANAS_ENTRADA
    de_rayos = calculo.rasgos_de_rayos(vacias, ('SAAR',))
    x = calculo.rasgos_de_lluvia(de_rayos, 1.0)
    assert x['celdas'].shape == (1, 6, 4) and x['distancia'].shape == (1, 6, 2)
    assert x['celdas'][..., -1].tolist() == [[1.0] * 6]


# --- Modelos -----------------------------------------------------------------------

def test_la_referencia_usa_la_corrida_mas_nueva_publicada_y_marca_si_falto_una():
    h = 3600
    corridas = np.array([0, 6 * h, 18 * h], dtype=np.int64)       # falta la de las 12
    demora = {0: 7 * h, 6: 5 * h, 12: 5 * h, 18: 5 * h}
    hasta = np.array([6 * h, 7 * h, 11 * h, 18 * h, 23 * h])
    assert filas.corrida_vista(corridas, demora, hasta).tolist() == [-1, 0, 1, 1, 2]
    c = datos.Corridas('m', corridas, np.zeros((3, 7, 48)), None, np.array([12 * h]))
    _, anterior = filas.rasgos_modelo(c, demora, 0, hasta, False)
    assert anterior.tolist() == [False, False, False, True, False]


def test_la_lluvia_de_la_ventana_pondera_las_horas_del_modelo():
    h = 3600
    lluvia = np.full((1, 7, 10), np.nan)
    lluvia[0, :, 1:] = np.arange(1, 10)                           # hora j: j mm, de j − 1 a j
    cape = np.zeros((1, 7, 10))
    cape[0, :, :] = np.arange(10) * 100
    c = datos.Corridas('m', np.array([0]), lluvia, cape, np.array([], dtype=np.int64))
    t0 = np.array([2 * h, 2 * h + 1200])
    ll, ca = filas.pronostico_de_ventana(c, np.array([0, 0]), t0, 1)
    # [3 h, 4 h): la hora 4 entera. [3 h 20, 4 h 20): 2/3 de la hora 4 y 1/3 de la 5.
    assert ll[0].tolist() == pytest.approx([4.0, 4 * 2 / 3 + 5 / 3])
    assert ca[0].tolist() == [400.0, 500.0]


# --- Compuerta ---------------------------------------------------------------------

def mes(etiqueta: str, b_pers: float, b_mod: float, b_metodo: float) -> dict:
    f = {'variable': 'rayos', 'oaci': 'SAAR', 'horizonte': 0, 'mes': etiqueta,
         'brier:persistencia': b_pers, 'brier:modelo': b_mod}
    for m in compuerta.METODOS:
        f[f'mejora:{m}:persistencia'] = 1 - b_metodo / b_pers if b_pers != 0 else None
        f[f'mejora:{m}:modelo'] = 1 - b_metodo / b_mod if b_mod != 0 else None
    return f


def test_decision_2_el_mes_con_brier_0_no_cuenta_contra_esa_referencia():
    r = compuerta.compuerta([mes('2025-01', 0.1, 0.1, 0.05), mes('2025-07', 0.0, 0.02, 0.01)])[0]
    assert r['pasa'] is True
    assert r['mesesQueCuentan:persistencia'] == 1 and r['mesesQueNoCuentan:persistencia'] == '2025-07'
    assert r['mesesQueCuentan:modelo'] == 2


def test_el_mes_que_no_cuenta_contra_una_referencia_sigue_contando_contra_la_otra():
    r = compuerta.compuerta([mes('2025-01', 0.1, 0.1, 0.05), mes('2025-07', 0.0, 0.005, 0.01)])[0]
    assert r['pasa'] is False
    assert r['pasa:persistencia'] is True and r['pasa:modelo'] is False
    assert r['peorMes:modelo'] == '2025-07'


def test_sin_ningun_mes_que_cuente_no_pasa():
    r = compuerta.compuerta([mes('2025-07', 0.0, 0.02, 0.01)])[0]
    assert r['pasa'] is False and r['pasa:persistencia'] is False


def test_un_mes_sin_medir_no_pasa():
    sin = {'variable': 'rayos', 'oaci': 'SAAR', 'horizonte': 0, 'mes': '2025-02', 'nota': 'sin filas observadas'}
    r = compuerta.compuerta([mes('2025-01', 0.1, 0.1, 0.05), sin])[0]
    assert r['pasa'] is False and r['mesesSinMedir'] == '2025-02'


def test_queda_el_metodo_mas_simple_que_pasa():
    rs = [{'variable': 'rayos', 'oaci': 'SAAR', 'horizonte': 0, 'metodo': 'distancia', 'pasa': True},
          {'variable': 'rayos', 'oaci': 'SAAR', 'horizonte': 0, 'metodo': 'celdas', 'pasa': True}]
    assert compuerta.resultado(rs)[0]['metodo'] == 'distancia'


def test_meses_de_prueba_de_octubre_de_2024_a_diciembre_de_2026():
    meses = compuerta.meses_de_prueba()
    assert meses[0].etiqueta == '2024-10' and meses[-1].etiqueta == '2026-12' and len(meses) == 27


def tabla_sintetica(primera: datetime, sin_filas_en: str | None = None) -> filas.Tabla:
    """Una estación, filas cada hora de 02/2024 a 03/2025; el evento depende de la distancia."""
    inicio = datos.INICIO_S
    t0 = np.arange(inicio, datos.segundos(datetime(2025, 4, 1, tzinfo=UTC)), 3600, dtype=np.int64)
    rng = np.random.default_rng(1)
    d = rng.uniform(0, 6, len(t0))
    y = (rng.uniform(size=len(t0)) < 1 / (1 + np.exp(2 * (d - 2)))).astype(np.int8)
    y[t0 < datos.segundos(primera)] = -1
    if sin_filas_en:
        y[np.array([datos.mes(int(t)) == sin_filas_en for t in t0])] = -1
    nk = len(filas.HORIZONTES)
    obs = np.repeat(y[None, None, :], nk, axis=1)
    x = np.repeat(d[None, None, :, None], nk, axis=1)
    rasgos = {'distancia': x, 'celdas': np.concatenate([x, np.zeros_like(x), np.zeros_like(x)], axis=-1),
              'ecmwf_ifs': x + rng.normal(0, 2, x.shape), 'wrf_smn': x + rng.normal(0, 3, x.shape)}
    return filas.Tabla('rayos', ('SAAR',), t0, obs, (d < 1).astype(np.float64)[None, :], rasgos,
                       {'ecmwf_ifs': np.zeros(len(t0), bool), 'wrf_smn': np.zeros(len(t0), bool)})


def test_los_meses_de_prueba_de_una_estacion_empiezan_con_sus_180_dias_de_datos():
    tabla = tabla_sintetica(datetime(2024, 6, 1, tzinfo=UTC))
    meses = compuerta.meses_de_prueba('2024-10', '2025-03')
    filas_mes, _ = compuerta.medir_serie(tabla, list(compuerta.MODELOS), meses, 0, 0)
    notas = {f['mes']: f.get('nota') for f in filas_mes}
    assert notas['2024-10'] == notas['2024-11'] == compuerta.ANTES_DEL_ENTRENAMIENTO
    assert notas['2024-12'] is None
    diciembre = next(f for f in filas_mes if f['mes'] == '2024-12')
    assert diciembre['diasEntrenamiento'] == 183.0
    assert diciembre['modelo'] == 'ecmwf_ifs'                  # menos ruido: menor Brier en el entrenamiento
    r = next(c for c in compuerta.compuerta(filas_mes) if c['metodo'] == 'distancia')
    assert r['mesesDePrueba'] == 4 and r['primerMesDePrueba'] == '2024-12'
    assert r['pasa'] is True


def test_el_entrenamiento_no_ve_ventanas_que_terminan_dentro_del_mes():
    tabla = tabla_sintetica(datetime(2024, 2, 1, tzinfo=UTC))
    meses = compuerta.meses_de_prueba('2024-10', '2024-10')
    for k in (0, 5):
        f = compuerta.medir_serie(tabla, list(compuerta.MODELOS), meses, 0, k)[0][0]
        ultima = datos.segundos(datetime(2024, 10, 1, tzinfo=UTC)) - (k + 1) * 3600
        esperadas = int(((tabla.t0 >= datos.INICIO_S) & (tabla.t0 <= ultima)).sum())
        assert f['filasEntrenamiento'] == esperadas


def test_un_mes_de_prueba_sin_filas_no_pasa():
    tabla = tabla_sintetica(datetime(2024, 2, 1, tzinfo=UTC), sin_filas_en='2025-01')
    meses = compuerta.meses_de_prueba('2024-10', '2025-03')
    filas_mes, _ = compuerta.medir_serie(tabla, list(compuerta.MODELOS), meses, 0, 0)
    r = next(c for c in compuerta.compuerta(filas_mes) if c['metodo'] == 'distancia')
    assert r['mesesSinMedir'] == '2025-01' and r['pasa'] is False
