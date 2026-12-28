"""Pruebas del ajuste semanal del modelo propio y de la cadena hasta la publicación.

Necesitan requirements-estudio.txt. La de aceptación de la etapa C es
`test_un_dia_que_deja_de_pasar_la_compuerta_no_se_publica`.
"""

from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from estudio import ajuste, coeficientes
from trabajos import propio

UTC = timezone.utc
AHORA = datetime(2026, 11, 2, 9, tzinfo=UTC)


def pares_inventados(semilla=3, sesgo_gfs=0.0, ruido_icon=1.0, corrimiento_dia_2=False, oaci='SAAR'):
    """Pares de viento de 2026 de una estación, con dos modelos, en los días 0 a 7.

    - GFS: ruido 1 y, con `sesgo_gfs`, un sesgo de +sesgo de noche (0 a 11 UTC) y −sesgo de día.
    - ICON: ruido `ruido_icon`, sin sesgo. Con `corrimiento_dia_2`, en agosto se corre +10 km/h en los
      pronósticos del día 2.
    """
    rng = np.random.default_rng(semilla)
    horas = pd.date_range('2026-01-01', '2026-10-31 23:00', freq='h')
    obs = 12 + 6 * np.sin(np.arange(len(horas)) / 24 * 2 * np.pi) + rng.gamma(2, 2, len(horas))
    sesgo = np.where(horas.hour < 12, sesgo_gfs, -sesgo_gfs)
    bloques = []
    for dia in range(0, 8):
        icon = obs + rng.normal(0, ruido_icon, len(horas))
        if dia == 2 and corrimiento_dia_2:
            icon = icon + np.where(horas.month == 8, 10.0, 0.0)
        bloques.append(pd.DataFrame({
            'oaci': oaci, 'hora': horas, 'horizonte': np.int8(dia), 'obs': obs,
            'gfs_global': (obs + sesgo + rng.normal(0, 1.0, len(horas))).astype('float32'),
            'icon_global': icon.astype('float32'),
        }))
    return pd.concat(bloques, ignore_index=True)


def por_dia(datos):
    return {d['dia']: d for d in datos['dias']}


def test_meses_cerrados():
    assert ajuste.fin_meses_cerrados(date(2026, 10, 31)) == pd.Timestamp(2026, 11, 1)
    assert ajuste.fin_meses_cerrados(date(2026, 12, 22)) == pd.Timestamp(2026, 12, 1)


def test_metodos_que_se_prueban_cada_dia():
    assert ajuste.metodos_del_dia(1) == ['sesgo_hora', 'ocf', 'regresion', 'regresion_hora']
    assert ajuste.metodos_del_dia(7) == ['promedio', 'sesgo_hora', 'ocf', 'regresion_hora']


def test_queda_el_metodo_mas_simple_que_pasa():
    datos = ajuste.ajustar(pares_inventados(), AHORA)
    assert datos['version'] == 2
    assert datos['entrenamiento'] == {'desde': '2026-08-03', 'hasta': '2026-10-31', 'dias': 90, 'estaciones': 1,
                                      'cobertura': 0.9}
    dias = por_dia(datos)
    assert all(d['pasa'] for d in dias.values())
    # Sin sesgos, el promedio le gana a cada modelo: es el más simple de los días 4 a 7. En los días 1 a 3
    # no se prueba, y el más simple de los que pasan es el promedio con el sesgo por hora corregido.
    assert [dias[n]['metodo'] for n in range(1, 8)] == ['sesgo_hora'] * 3 + ['promedio'] * 4
    assert dias[5]['constante'] == [0.0] * 24
    assert dias[5]['pesos'] == {'gfs_global': [0.5] * 24, 'icon_global': [0.5] * 24}
    c = dias[1]['compuerta']
    # La compuerta usa los meses cerrados: de abril (el primero con 90 días antes) a octubre, en los dos
    # bordes; el día 1 mide su comienzo con el día 0.
    assert set(c['bordes']) == {'cercano', 'lejano'}
    assert all(b['meses'] == b['ganados'] == 7 and b['desde'] == '2026-04' and b['hasta'] == '2026-10'
               for b in c['bordes'].values())
    assert c['meses'] == c['ganados'] == 7 and c['pasa']
    assert c['mejoraMinima'] == min(b['mejoraMinima'] for b in c['bordes'].values())
    assert [r['metodo'] for r in dias[1]['probados']] == ajuste.metodos_del_dia(1)


def test_el_sesgo_por_hora_pasa_donde_el_metodo_de_la_etapa_a_no():
    datos = ajuste.ajustar(pares_inventados(sesgo_gfs=4.0), AHORA)
    dias = por_dia(datos)
    assert all(dias[n]['pasa'] and dias[n]['metodo'] == 'sesgo_hora' for n in range(1, 8))
    probados = {r['metodo']: r for r in dias[6]['probados']}
    assert not probados['promedio']['pasa']
    # La constante corrige el sesgo de GFS: −2 de noche y +2 de día (la mitad, por el promedio).
    constante = np.array(dias[6]['constante'])
    assert np.allclose(constante[:12], -2.0, atol=0.3) and np.allclose(constante[12:], 2.0, atol=0.3)


def test_los_coeficientes_publicados_son_los_que_mide_la_compuerta():
    tabla = pares_inventados(sesgo_gfs=4.0, ruido_icon=1.3)
    dias = por_dia(ajuste.ajustar(tabla, AHORA))
    dia = dias[2]
    fin = pd.Timestamp('2026-11-01')
    ent = tabla[(tabla['horizonte'] == 2) & (tabla['hora'] >= fin - pd.Timedelta(days=90))].reset_index(drop=True)
    esperado = coeficientes.ajustar(dia['metodo'], ent, dia['modelos'], fin).aplicar(ent)
    publicado = [propio.valor(*propio.coeficientes_hora(dia, h.to_pydatetime().replace(tzinfo=UTC)),
                              {m: float(f[m]) for m in dia['modelos']})
                 for h, (_, f) in zip(ent['hora'], ent.iterrows())]
    assert (esperado > 0).all()
    assert np.allclose(publicado, esperado, atol=1e-3)


def test_un_dia_que_deja_de_pasar_la_compuerta_no_se_publica():
    """Aceptación de la etapa C: el modelo propio no aparece donde no pasó la compuerta.

    En agosto, ICON se corre en los pronósticos del día 2: pierde el día 2, en su final, y el día 3, en su
    comienzo, que se mide con los pronósticos del día 2.
    """
    datos = ajuste.ajustar(pares_inventados(ruido_icon=1.3, corrimiento_dia_2=True), AHORA)
    dias = por_dia(datos)
    assert [n for n in range(1, 8) if dias[n]['pasa']] == [1, 4, 5, 6, 7]
    for n, borde in ((2, 'lejano'), (3, 'cercano')):
        assert dias[n]['pesos'] is None and dias[n]['constante'] is None and dias[n]['motivo'] == ajuste.NO_PASA
        assert not any(r['pasa'] for r in dias[n]['probados'])
        assert dias[n]['compuerta']['bordes'][borde]['ganados'] == 6
    assert dias[2]['metodo'] == dias[3]['metodo'] == 'regresion'

    corrida = datetime(2026, 11, 2, 6, tzinfo=UTC)
    corridas = {m: propio.Corrida(m, corrida, corrida + timedelta(hours=240)) for m in ('gfs_global', 'icon_global')}
    horas = [corrida + timedelta(hours=h) for h in range(0, 200)]
    series = {'gfs_global': {h: 10.0 for h in horas}, 'icon_global': {h: 11.0 for h in horas}}
    publicado = propio.armar(datos, corridas, series, datetime(2026, 11, 2, 9, 30, tzinfo=UTC))

    assert sorted({h['dia'] for h in publicado['horas']}) == [1, 4, 5, 6, 7]
    # Las horas de los días 2 y 3 (de +25 a +72 h desde la corrida) quedan sin valor.
    publicadas = {propio.desde_iso(h['hora']) for h in publicado['horas']}
    assert not any(corrida + timedelta(hours=h) in publicadas for h in range(25, 73))
    assert corrida + timedelta(hours=24) in publicadas and corrida + timedelta(hours=73) in publicadas
    dia_2 = publicado['ajuste']['dias'][1]
    assert dia_2['dia'] == 2 and dia_2['pasa'] is False and dia_2['motivo']


def test_sin_el_dia_0_el_dia_1_no_pasa():
    tabla = pares_inventados()
    dias = por_dia(ajuste.ajustar(tabla[tabla['horizonte'] >= 1], AHORA))
    assert not dias[1]['pasa'] and dias[1]['motivo'] == ajuste.NO_PASA
    assert set(dias[1]['compuerta']['bordes']) == {'lejano'}
    assert all(dias[n]['pasa'] for n in range(2, 8))


def test_los_dos_bordes_tienen_que_tener_los_mismos_meses():
    tabla = pares_inventados()
    sin_abril = (tabla['horizonte'] == 0) & (tabla['hora'].dt.month == 4)
    dia_1 = por_dia(ajuste.ajustar(tabla[~sin_abril], AHORA))[1]
    bordes = dia_1['compuerta']['bordes']
    # El comienzo del día 1 no tiene abril: aunque gane los meses que tiene, el día no pasa.
    assert bordes['cercano']['meses'] == bordes['cercano']['ganados'] == 6
    assert bordes['lejano']['meses'] == bordes['lejano']['ganados'] == 7
    assert not dia_1['pasa'] and not any(r['pasa'] for r in dia_1['probados'])


def test_compuerta_de_traslado():
    """Etapa D: los coeficientes de Rosario Aero, aplicados en otra estación. Es otra compuerta: el panel
    sigue con la de Rosario Aero."""
    saar = pares_inventados()
    otra = pares_inventados(semilla=5, oaci='SAAP')
    otra = otra[otra['horizonte'] >= 1].copy()
    # En Paraná, ICON viene corrido +6 km/h los días 1 a 3: el método de Rosario Aero, que lo usa, pierde
    # ahí contra GFS solo. El promedio de los días 4 a 7 le gana a cada modelo en las dos.
    otra.loc[otra['horizonte'] <= 3, 'icon_global'] += 6
    dias = por_dia(ajuste.ajustar(pd.concat([saar, otra], ignore_index=True), AHORA))
    assert [dias[n]['traslado']['pasa'] for n in range(1, 8)] == [False] * 3 + [True] * 4
    assert all(dias[n]['pasa'] for n in range(1, 8))
    t = dias[1]['traslado']
    assert t['estaciones'] == ['SAAP'] and t['ganados'] == 0 and t['meses'] == 7 and t['mejoraMedia'] < 0
    assert dias[4]['traslado'] | {'mejoraMedia': None, 'mejoraMinima': None} == {
        'pasa': True, 'meses': 7, 'ganados': 7, 'mejoraMedia': None, 'mejoraMinima': None,
        'desde': '2026-04', 'hasta': '2026-10', 'estaciones': ['SAAP']}


def test_sin_datos_para_ajustar():
    tabla = pares_inventados()
    # En los últimos 90 días, ICON falta en el día 6 desde el 15/10: queda un solo modelo y no hay ajuste.
    # La compuerta, con los meses cerrados, sí pasa.
    falta = (tabla['horizonte'] == 6) & (tabla['hora'] >= '2026-10-15')
    tabla.loc[falta, 'icon_global'] = np.nan
    dias = por_dia(ajuste.ajustar(tabla, AHORA))
    assert dias[6]['modelos'] == ['gfs_global'] and not dias[6]['pasa'] and dias[6]['compuerta']['pasa']
    assert dias[6]['motivo'] == ajuste.SIN_DATOS


@pytest.mark.parametrize('prefijo', ['open-meteo/anteriores/', 'open-meteo/propio/'])
def test_lo_que_baja_el_ajuste(prefijo):
    prefijos = ajuste.prefijos_locales()
    assert f'{prefijo}gfs_global/' in prefijos and 'smn/datohorario/' in prefijos
    assert 'open-meteo/dia0/SAAR/' in prefijos
    assert not any('ukmo' in x for x in prefijos)
