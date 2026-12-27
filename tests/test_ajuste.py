"""Pruebas del ajuste semanal del modelo propio y de la cadena hasta la publicación.

Necesitan requirements-estudio.txt. La de aceptación de la etapa C es
`test_un_dia_que_deja_de_pasar_la_compuerta_no_se_publica`.
"""

from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from estudio import ajuste, metodos
from trabajos import propio

UTC = timezone.utc


def pares_inventados(semilla=3, corrimiento_dia_2=True):
    """Pares de viento de Rosario Aero de 2026, con dos modelos.

    - Días 1 a 3: GFS con ruido 1 y ICON con ruido 2; la regresión los combina y le gana a GFS solo.
    - Día 2: en agosto ICON se corre +10 km/h. La regresión, que aprendió a usarlo, pierde ese mes.
    - Días 4 a 7: los dos con ruido 1; el promedio le gana a cada uno.
    """
    rng = np.random.default_rng(semilla)
    horas = pd.date_range('2026-01-01', '2026-10-31 23:00', freq='h')
    obs = 12 + 6 * np.sin(np.arange(len(horas)) / 24 * 2 * np.pi) + rng.gamma(2, 2, len(horas))
    bloques = []
    for dia in range(1, 8):
        ruido_icon = 2.0 if dia <= 3 else 1.0
        icon = obs + rng.normal(0, ruido_icon, len(horas))
        if dia == 2 and corrimiento_dia_2:
            icon = icon + np.where(horas.month == 8, 10.0, 0.0)
        bloques.append(pd.DataFrame({
            'oaci': 'SAAR', 'hora': horas, 'horizonte': np.int8(dia), 'obs': obs,
            'gfs_global': (obs + rng.normal(0, 1.0, len(horas))).astype('float32'),
            'icon_global': icon.astype('float32'),
        }))
    return pd.concat(bloques, ignore_index=True)


AHORA = datetime(2026, 11, 2, 9, tzinfo=UTC)


def test_meses_cerrados():
    assert ajuste.fin_meses_cerrados(date(2026, 10, 31)) == pd.Timestamp(2026, 11, 1)
    assert ajuste.fin_meses_cerrados(date(2026, 12, 22)) == pd.Timestamp(2026, 12, 1)


def test_ajuste_con_compuerta_y_pesos():
    datos = ajuste.ajustar(pares_inventados(corrimiento_dia_2=False), AHORA)
    assert datos['entrenamiento'] == {'desde': '2026-08-03', 'hasta': '2026-10-31', 'dias': 90, 'estaciones': 1,
                                      'cobertura': 0.9}
    dias = {d['dia']: d for d in datos['dias']}
    assert all(d['pasa'] for d in dias.values())
    assert dias[1]['metodo'] == 'regresion' and dias[5]['metodo'] == 'promedio'
    # La compuerta usa los meses cerrados: de abril (el primero con 90 días antes) a octubre.
    assert dias[1]['compuerta']['desde'] == '2026-04' and dias[1]['compuerta']['hasta'] == '2026-10'
    assert dias[1]['compuerta']['meses'] == dias[1]['compuerta']['ganados'] == 7
    # GFS tiene menos ruido: pesa más que ICON y es el mejor modelo solo.
    assert dias[1]['pesos']['gfs_global'] > dias[1]['pesos']['icon_global'] > 0
    assert dias[1]['mejorModelo'] == 'gfs_global'
    assert dias[5]['pesos'] == {'gfs_global': 0.5, 'icon_global': 0.5} and dias[5]['constante'] == 0.0


def test_los_pesos_publicados_reproducen_la_regresion_de_la_compuerta():
    tabla = pares_inventados(corrimiento_dia_2=False)
    parte = tabla[tabla['horizonte'] == 1]
    ent = parte[(parte['hora'] >= '2026-06-01') & (parte['hora'] < '2026-08-30')].reset_index(drop=True)
    pru = parte[parte['hora'] >= '2026-09-01'].reset_index(drop=True)
    modelos = ['gfs_global', 'icon_global']
    pred, _ = metodos.predecir_continua(ent, pru, modelos)
    for metodo in ('regresion', 'promedio'):
        constante, pesos = ajuste.coeficientes(ent, modelos, metodo, 'SAAR')
        propios = [propio.valor(constante, pesos, {m: float(f[m]) for m in modelos}) for _, f in pru.iterrows()]
        # El modelo propio no da viento negativo; acá ninguna predicción lo es.
        assert (pred[metodo] > 0).all()
        assert np.allclose(propios, pred[metodo], atol=1e-4)


def test_un_dia_que_deja_de_pasar_la_compuerta_no_se_publica():
    """Aceptación de la etapa C: el modelo propio no aparece donde no pasó la compuerta."""
    datos = ajuste.ajustar(pares_inventados(), AHORA)
    dias = {d['dia']: d for d in datos['dias']}
    assert not dias[2]['pasa'] and dias[2]['pesos'] is None
    assert dias[2]['compuerta']['ganados'] == dias[2]['compuerta']['meses'] - 1
    assert all(dias[n]['pasa'] for n in (1, 3, 4, 5, 6, 7))

    corrida = datetime(2026, 11, 2, 6, tzinfo=UTC)
    corridas = {m: propio.Corrida(m, corrida, corrida + timedelta(hours=240)) for m in ('gfs_global', 'icon_global')}
    horas = [corrida + timedelta(hours=h) for h in range(0, 200)]
    series = {'gfs_global': {h: 10.0 for h in horas}, 'icon_global': {h: 11.0 for h in horas}}
    publicado = propio.armar(datos, corridas, series, datetime(2026, 11, 2, 9, 30, tzinfo=UTC))

    por_dia = {}
    for h in publicado['horas']:
        por_dia.setdefault(h['dia'], []).append(h)
    assert sorted(por_dia) == [1, 3, 4, 5, 6, 7]
    # Las horas del día 2 (de +24 a +48 h desde la corrida) quedan sin valor.
    publicadas = {propio.desde_iso(h['hora']) for h in publicado['horas']}
    assert not any(corrida + timedelta(hours=h) in publicadas for h in range(25, 49))
    assert corrida + timedelta(hours=24) in publicadas and corrida + timedelta(hours=49) in publicadas
    # El JSON publicado dice qué días pasan y por qué no el 2.
    dia_2 = publicado['ajuste']['dias'][1]
    assert dia_2['dia'] == 2 and dia_2['pasa'] is False and dia_2['motivo']


def test_compuerta_de_traslado():
    """Etapa D: los pesos de Rosario Aero, aplicados en otra estación. Es otra compuerta: el panel sigue
    con la de Rosario Aero."""
    saar = pares_inventados(corrimiento_dia_2=False)
    otra = pares_inventados(semilla=5, corrimiento_dia_2=False).assign(oaci='SAAP')
    # En Paraná, ICON viene corrido +6 km/h los días 1 a 3: los pesos de Rosario Aero, que lo usan,
    # pierden ahí contra GFS solo. El promedio de los días 4 a 7 le gana a cada modelo en las dos.
    otra.loc[otra['horizonte'] <= 3, 'icon_global'] += 6
    datos = ajuste.ajustar(pd.concat([saar, otra], ignore_index=True), AHORA)
    dias = {d['dia']: d for d in datos['dias']}
    assert [dias[n]['traslado']['pasa'] for n in range(1, 8)] == [False] * 3 + [True] * 4
    assert all(dias[n]['pasa'] for n in range(1, 8))
    t = dias[1]['traslado']
    assert t['estaciones'] == ['SAAP'] and t['ganados'] == 0 and t['meses'] == 7 and t['mejoraMedia'] < 0
    assert dias[4]['traslado'] | {'mejoraMedia': None, 'mejoraMinima': None} == {
        'pasa': True, 'meses': 7, 'ganados': 7, 'mejoraMedia': None, 'mejoraMinima': None,
        'desde': '2026-04', 'hasta': '2026-10', 'estaciones': ['SAAP']}


def test_sin_datos_para_ajustar():
    tabla = pares_inventados(corrimiento_dia_2=False)
    # En los últimos 90 días, ICON falta en el día 6: queda un solo modelo y no hay ajuste.
    falta = (tabla['horizonte'] == 6) & (tabla['hora'] >= '2026-08-01')
    tabla.loc[falta, 'icon_global'] = np.nan
    dias = {d['dia']: d for d in ajuste.ajustar(tabla, AHORA)['dias']}
    assert dias[6]['modelos'] == ['gfs_global'] and not dias[6]['pasa']
    assert dias[6]['motivo'] == 'sin datos para ajustar'


@pytest.mark.parametrize('prefijo', ['open-meteo/anteriores/', 'open-meteo/propio/'])
def test_lo_que_baja_el_ajuste(prefijo):
    prefijos = ajuste.prefijos_locales()
    assert f'{prefijo}gfs_global/' in prefijos and 'smn/datohorario/' in prefijos
    assert not any('ukmo' in x for x in prefijos)
