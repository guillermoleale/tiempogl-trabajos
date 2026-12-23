"""Pruebas de los métodos y la compuerta de la etapa A. Necesitan requirements-estudio.txt."""

import numpy as np
import pandas as pd
import pytest

from estudio import evaluar, metodos


def tabla_continua(n_dias=200, semilla=1):
    rng = np.random.default_rng(semilla)
    horas = pd.date_range('2025-01-01', periods=n_dias * 24, freq='h')
    obs = 20 + 5 * np.sin(np.arange(len(horas)) / 24 * 2 * np.pi) + rng.normal(0, 1, len(horas))
    return pd.DataFrame({
        'oaci': 'SAAR', 'hora': horas, 'horizonte': 1, 'obs': obs,
        'a': obs + 4 + rng.normal(0, 1, len(horas)),   # sesgo de +4
        'b': obs + rng.normal(0, 1.5, len(horas)),     # sin sesgo, más ruido
    })


def test_metodos_continuos_sobre_datos_inventados():
    t = tabla_continua()
    ent, pru = t.iloc[:2000].reset_index(drop=True), t.iloc[2000:2400].reset_index(drop=True)
    pred, mejor = metodos.predecir_continua(ent, pru, ['a', 'b'])
    obs = pru['obs'].to_numpy()
    error = {m: metodos.ema(v, obs) for m, v in pred.items()}
    assert mejor == 'b'
    assert error['promedio_corregido'] < error['mejor_solo'] < error['promedio']
    assert error['regresion'] < error['mejor_solo']


def test_logistica_con_pesos_no_negativos():
    rng = np.random.default_rng(2)
    x = rng.uniform(0, 3, (2000, 2))
    y = (rng.uniform(size=2000) < metodos.sigmoide(-3 + 2 * x[:, 0])).astype(float)
    c = metodos.ajustar_logistica(x, y, no_negativos=True)
    assert c[1] == pytest.approx(2, abs=0.4) and c[2] >= 0 and c[2] < 0.3


def test_pliegues_hacia_adelante_y_compuerta():
    t = tabla_continua(n_dias=200)
    ps = evaluar.pliegues(t, 'temperatura')
    # Datos desde el 01/01/2025: el primer mes con 90 días antes es abril.
    assert ps[0].mes == pd.Timestamp('2025-04-01')
    assert all(p.entreno['hora'].max() < p.mes <= p.prueba['hora'].min() for p in ps)
    resultados = evaluar.evaluar(t, 'temperatura', 1)
    puerta = evaluar.compuerta(resultados)
    fila = puerta[puerta['metodo'] == 'promedio_corregido'].iloc[0]
    assert fila['pasa'] and fila['pliegues'] == len(ps)
    # Pasan varios: queda el más simple que pasa.
    elegidos = puerta[puerta['elegido']]['metodo'].tolist()
    assert elegidos == ['promedio_corregido']


def test_estacion_sin_entrenamiento_no_entra_al_mes_de_prueba():
    t = tabla_continua(n_dias=200)
    # Una segunda estación que aparece recién en el último mes: no tiene con qué ajustar
    # su sesgo ni su regresión, así que no entra en ese mes.
    nueva = t[t['hora'] >= '2025-07-01'].assign(oaci='SAFV')
    ps = evaluar.pliegues(pd.concat([t, nueva], ignore_index=True), 'temperatura')
    julio = next(p for p in ps if p.mes == pd.Timestamp('2025-07-01'))
    assert set(julio.prueba['oaci']) == {'SAAR'}
    resultados = evaluar.evaluar(pd.concat([t, nueva], ignore_index=True), 'temperatura', 1)
    assert set(resultados[resultados['mes'] == '2025-07']['metodo']) >= {
        'mejor_solo', 'promedio', 'promedio_corregido', 'pesos_error', 'regresion'}


def test_compuerta_pide_ganar_en_todos_los_pliegues():
    resultados = pd.DataFrame([
        {'variable': 'viento', 'horizonte': 3, 'mes': m, 'metodo': metodo, 'error': e}
        for m, base, otro in (('2025-01', 2.0, 1.9), ('2025-02', 2.0, 2.1))
        for metodo, e in (('mejor_solo', base), ('promedio', otro))
    ])
    fila = evaluar.compuerta(resultados).iloc[0]
    assert not fila['pasa'] and fila['pliegues_ganados'] == 1
    assert fila['mejora_minima'] == pytest.approx(-0.05)


def test_compuerta_cuenta_como_perdido_el_pliegue_sin_resultado():
    resultados = pd.DataFrame([
        {'variable': 'viento', 'horizonte': 3, 'mes': '2025-01', 'metodo': 'mejor_solo', 'error': 2.0},
        {'variable': 'viento', 'horizonte': 3, 'mes': '2025-02', 'metodo': 'mejor_solo', 'error': 2.0},
        {'variable': 'viento', 'horizonte': 3, 'mes': '2025-01', 'metodo': 'regresion', 'error': 1.0},
    ])
    fila = evaluar.compuerta(resultados).iloc[0]
    assert (fila['pliegues'], fila['pliegues_ganados'], fila['pasa']) == (2, 1, False)


def test_errores_por_modelo_y_por_hora():
    horas = pd.to_datetime(['2026-01-01 00:00', '2026-01-01 12:00', '2026-01-02 12:00'])
    t = pd.DataFrame({'oaci': 'SAAR', 'hora': horas,
                      'horizonte': 1, 'obs': [20.0, 30.0, 28.0], 'gfs_global': [21.0, 27.0, 27.0]})
    total = evaluar.errores_por_modelo(t, 'temperatura', 1).iloc[0]
    assert (total['n'], total['ema'], total['sesgo']) == (3, pytest.approx(5 / 3), pytest.approx(-1.0))
    hora = evaluar.errores_por_modelo(t, 'temperatura', 1, por_hora=True).set_index('hora_utc')
    assert hora.loc[12, 'ema'] == 2.0 and hora.loc[12, 'sesgo'] == -2.0 and hora.loc[0, 'sesgo'] == 1.0


def test_tormenta_con_un_modelo_sin_cape():
    t = pd.DataFrame({'oaci': 'SAAR', 'hora': pd.date_range('2026-01-01', periods=4, freq='6h'), 'horizonte': 1,
                      'obs': [0.0, 1.0, 0.0, 1.0], 'gfs_global': [0.0, 900.0, 10.0, 1500.0],
                      'gfs_global:lluvia': [0.0, 3.0, 0.0, 8.0], 'icon_global:lluvia': [0.0, 2.0, 1.0, 5.0]})
    assert evaluar.modelos_de(t) == ['gfs_global', 'icon_global']
    assert evaluar.columnas(['gfs_global', 'icon_global'], 'tormenta6', t.columns) == [
        'gfs_global', 'gfs_global:lluvia', 'icon_global:lluvia']
    assert metodos.rasgos(t, 'icon_global', 'tormenta6').shape == (4, 1)
    assert metodos.rasgos(t, 'gfs_global', 'tormenta6').shape == (4, 2)


def test_tormenta_con_cape_en_parte_del_pliegue_entra_con_su_lluvia():
    horas = pd.date_range('2026-01-01', periods=8, freq='6h')
    t = pd.DataFrame({'oaci': 'SAAR', 'hora': horas, 'horizonte': 1, 'obs': [0.0, 1.0] * 4,
                      'gem_global': [np.nan] * 4 + [100.0, 900.0, 50.0, 1200.0],
                      'gem_global:lluvia': [0.0, 3.0] * 4, 'gfs_global': [10.0, 900.0] * 4,
                      'gfs_global:lluvia': [0.0, 5.0] * 4})
    modelos, sin_cape = evaluar.elegir_modelos(t.iloc[:4], t.iloc[4:], ['gem_global', 'gfs_global'], 'tormenta6')
    assert modelos == ['gem_global', 'gfs_global'] and sin_cape == ['gem_global']
