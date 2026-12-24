"""Pruebas de la publicación del modelo propio (Fase 8, etapa C). Sin red."""

import json
from datetime import date, datetime, timedelta, timezone

import pytest

from trabajos import propio as p

UTC = timezone.utc
AHORA = datetime(2026, 12, 24, 16, 20, tzinfo=UTC)
CORRIDA = datetime(2026, 12, 24, 6, tzinfo=UTC)


def test_pedido_de_viento_pasado():
    url = p.url_viento('gem_global', p.ESTACION, date(2026, 12, 23), date(2026, 12, 28))
    assert url.startswith('https://previous-runs-api.open-meteo.com/v1/forecast?')
    assert 'models=gem_global' in url and 'elevation=nan' in url and 'cell_selection=nearest' in url
    assert 'hourly=wind_speed_10m_previous_day1,' in url and 'wind_speed_10m_previous_day7' in url
    assert 'start_date=2026-12-23' in url and 'end_date=2026-12-28' in url and 'timezone=GMT' in url
    assert p.clave_viento('gem_global', p.ESTACION, date(2026, 12, 23), date(2026, 12, 28)) == \
        'open-meteo/propio/gem_global/SAAR/2026-12-23_2026-12-28.json.gz'


def test_sin_ukmo_y_con_el_dominio_vigente_de_cada_modelo():
    assert not any(m.startswith('ukmo') for m in p.MODELOS)
    assert len(p.MODELOS) == 9
    assert p.MODELOS['gfs_global'] == 'ncep_gfs013' and p.MODELOS['gem_global'] == 'cmc_gem_gdps_15km'
    assert p.url_meta('dwd_icon') == 'https://api.open-meteo.com/data/dwd_icon/static/meta.json'


def respuesta(horas: int, dia1: list) -> bytes:
    inicio = datetime(2026, 12, 23)
    horario = {'time': [(inicio + timedelta(hours=i)).strftime('%Y-%m-%dT%H:%M') for i in range(horas)]}
    horario.update({f'wind_speed_10m_previous_day{n}': [None] * horas for n in range(2, 8)})
    horario['wind_speed_10m_previous_day1'] = dia1
    return json.dumps({'hourly': horario}).encode()


def test_respuesta_valida_antes_de_guardar_en_lo_crudo():
    d = date(2026, 12, 23)
    assert p.respuesta_valida(respuesta(24, [10.0] * 24), d, d)
    # Las series de días lejanos pueden venir vacías (ARPEGE no llega al día 4), pero el día 1 no.
    assert p.respuesta_valida(respuesta(24, [10.0] * 22 + [None] * 2), d, d)
    assert not p.respuesta_valida(respuesta(24, [10.0] * 20 + [None] * 4), d, d)
    assert not p.respuesta_valida(respuesta(24, [10.0] * 24), d, d + timedelta(days=1))
    sin_serie = json.loads(respuesta(24, [10.0] * 24))
    del sin_serie['hourly']['wind_speed_10m_previous_day7']
    assert not p.respuesta_valida(json.dumps(sin_serie).encode(), d, d)
    assert not p.respuesta_valida(b'{"error":true}', d, d)


def meta(inicio: datetime, horas: int, paso_s: int = 3600, actualiza_s: int = 21600) -> bytes:
    return json.dumps({
        'last_run_initialisation_time': int(inicio.timestamp()),
        'data_end_time': int((inicio + timedelta(hours=horas)).timestamp()) + paso_s,
        'temporal_resolution_seconds': paso_s, 'update_interval_seconds': actualiza_s,
    }).encode()


def test_la_corrida_termina_un_paso_antes_de_data_end_time():
    # ARPEGE 06Z: data_end_time a +103 h con paso de 1 h; la última hora con dato es +102 h.
    c = p.leer_meta('meteofrance_arpege_world', meta(CORRIDA, 102), AHORA)
    assert c == p.Corrida('meteofrance_arpege_world', CORRIDA, CORRIDA + timedelta(hours=102))
    # JMA, paso de 6 h: data_end_time a +138 h, última hora +132 h.
    c = p.leer_meta('jma_gsm', meta(CORRIDA, 132, paso_s=21600), AHORA)
    assert c.fin == CORRIDA + timedelta(hours=132)


def test_una_meta_que_dejo_de_cambiar_deja_al_modelo_sin_dato():
    vieja = datetime(2026, 5, 26, tzinfo=UTC)
    assert p.leer_meta('gem_global', meta(vieja, 240, actualiza_s=43200), AHORA) is None
    # GEM se actualiza cada 12 h: una corrida de 30 h todavía sirve.
    assert p.leer_meta('gem_global', meta(AHORA - timedelta(hours=30), 240, actualiza_s=43200), AHORA)
    assert p.leer_meta('jma_gsm', b'no es json', AHORA) is None


def test_dia_de_anticipacion():
    assert p.dia_de(CORRIDA + timedelta(hours=1), CORRIDA) == 1
    assert p.dia_de(CORRIDA + timedelta(hours=24), CORRIDA) == 1
    assert p.dia_de(CORRIDA + timedelta(hours=25), CORRIDA) == 2
    assert p.dia_de(CORRIDA + timedelta(hours=168), CORRIDA) == 7
    assert p.dia_de(CORRIDA + timedelta(hours=169), CORRIDA) is None


def ajuste(pasan=range(1, 8), calculado='2026-12-21T09:00:00Z', constante=1.0):
    dias = []
    for n in range(1, 8):
        modelos = ['gfs_global', 'icon_global'] if n < 7 else ['gfs_global']
        pesos = {m: 1 / len(modelos) for m in modelos}
        dias.append({'dia': n, 'metodo': 'regresion' if n <= 3 else 'promedio', 'modelos': modelos,
                     'constante': constante if n <= 3 else 0.0, 'pesos': pesos if n in pasan else None,
                     'pasa': n in pasan, 'motivo': None, 'mejorModelo': 'icon_global', 'compuerta': {}})
    return {'version': 1, 'calculado': calculado, 'entrenamiento': {}, 'dias': dias}


def entradas(horas_icon: int = 120, horas_gfs: int = 200, inicio_icon: datetime = CORRIDA):
    corridas = {'gfs_global': p.Corrida('gfs_global', CORRIDA, CORRIDA + timedelta(hours=horas_gfs)),
                'icon_global': p.Corrida('icon_global', inicio_icon, inicio_icon + timedelta(hours=horas_icon))}
    # La API completa ICON con una corrida anterior hasta +168 h: eso no tiene que entrar.
    todas = [CORRIDA + timedelta(hours=h) for h in range(0, 192)]
    series = {'gfs_global': {h: 10.0 for h in todas}, 'icon_global': {h: 20.0 for h in todas}}
    return corridas, series


def test_publicacion_con_corte_de_cada_corrida():
    corridas, series = entradas()
    datos = p.armar(ajuste(), corridas, series, AHORA)
    horas = {p.desde_iso(h['hora']): h for h in datos['horas']}
    assert min(horas) == datetime(2026, 12, 24, 16, tzinfo=UTC)
    primera = horas[min(horas)]
    assert primera['dia'] == 1 and primera['valor'] == 16.0  # 1 + 10/2 + 20/2
    assert primera['entradas'] == [{'modelo': 'gfs_global', 'corrida': '2026-12-24T06:00:00Z', 'valor': 10.0},
                                   {'modelo': 'icon_global', 'corrida': '2026-12-24T06:00:00Z', 'valor': 20.0}]
    # ICON termina a +120 h: después, los días que lo usan quedan sin valor aunque la API traiga datos.
    assert CORRIDA + timedelta(hours=120) in horas and CORRIDA + timedelta(hours=121) not in horas
    # El día 7 usa solo GFS: sigue hasta +168 h y nada después.
    assert horas[CORRIDA + timedelta(hours=168)]['dia'] == 7
    assert max(horas) == CORRIDA + timedelta(hours=168)
    assert [c['modelo'] for c in datos['corridas']] == ['gfs_global', 'icon_global']
    assert datos['ajuste']['vigente'] and datos['sinCorrida'] == []


def test_un_dia_que_no_pasa_la_compuerta_no_se_publica():
    corridas, series = entradas(horas_icon=200)
    datos = p.armar(ajuste(pasan=(1, 2, 3)), corridas, series, AHORA)
    dias = {h['dia'] for h in datos['horas']}
    assert dias == {1, 2, 3}
    assert max(p.desde_iso(h['hora']) for h in datos['horas']) == CORRIDA + timedelta(hours=72)
    assert [d['pasa'] for d in datos['ajuste']['dias']] == [True] * 3 + [False] * 4


def test_el_dia_sale_de_la_corrida_mas_vieja_de_las_entradas():
    # ICON viene de la corrida 00Z: a las 06Z + 20 h ya pasaron 26 h desde su inicio, es día 2.
    corridas, series = entradas(horas_icon=180, inicio_icon=CORRIDA - timedelta(hours=6))
    datos = p.armar(ajuste(), corridas, series, AHORA)
    horas = {p.desde_iso(h['hora']): h for h in datos['horas']}
    assert horas[CORRIDA + timedelta(hours=18)]['dia'] == 1
    assert horas[CORRIDA + timedelta(hours=19)]['dia'] == 2
    assert horas[CORRIDA + timedelta(hours=19)]['entradas'][1]['corrida'] == '2026-12-24T00:00:00Z'


def test_falta_un_modelo_de_entrada():
    corridas, series = entradas(horas_icon=200)
    del corridas['icon_global']
    datos = p.armar(ajuste(), corridas, series, AHORA)
    # Sin ICON solo queda el día 7, que no lo usa.
    assert {h['dia'] for h in datos['horas']} == {7}
    assert datos['sinCorrida'] == ['icon_global']
    hueco = dict(series['gfs_global'])
    del hueco[CORRIDA + timedelta(hours=150)]
    corridas, _ = entradas(horas_icon=200)
    datos = p.armar(ajuste(), corridas, {**series, 'gfs_global': hueco}, AHORA)
    assert CORRIDA + timedelta(hours=150) not in {p.desde_iso(h['hora']) for h in datos['horas']}


def test_ajuste_vencido_sin_valores():
    corridas, series = entradas()
    datos = p.armar(ajuste(calculado='2026-12-01T09:00:00Z'), corridas, series, AHORA)
    assert datos['horas'] == [] and datos['ajuste']['vigente'] is False


def test_el_viento_no_da_negativo():
    assert p.valor(-2.0, {'a': 0.5}, {'a': 1.0}) == 0.0
    assert p.valor(-0.5, {'a': 0.5, 'b': 0.5}, {'a': 4.0, 'b': 6.0}) == pytest.approx(4.5)


def test_lectura_de_la_api():
    horario = {'time': ['2026-12-24T16:00', '2026-12-24T17:00'],
               'wind_speed_10m_gfs_global': [12.5, None], 'wind_speed_10m_icon_global': [None, None]}
    series = p.leer_pronostico(json.dumps({'hourly': horario}).encode())
    assert series['gfs_global'] == {datetime(2026, 12, 24, 16, tzinfo=UTC): 12.5}
    assert series['icon_global'] == {} and series['jma_gsm'] == {}
