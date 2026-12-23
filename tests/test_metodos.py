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


def test_compuerta_pide_ganar_en_todos_los_pliegues():
    resultados = pd.DataFrame([
        {'variable': 'viento', 'horizonte': 3, 'mes': m, 'metodo': metodo, 'error': e}
        for m, base, otro in (('2025-01', 2.0, 1.9), ('2025-02', 2.0, 2.1))
        for metodo, e in (('mejor_solo', base), ('promedio', otro))
    ])
    fila = evaluar.compuerta(resultados).iloc[0]
    assert not fila['pasa'] and fila['pliegues_ganados'] == 1
    assert fila['mejora_minima'] == pytest.approx(-0.05)
