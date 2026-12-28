"""Los coeficientes por hora que publica el modelo propio dan lo mismo que los métodos de los que salen.

Necesitan requirements-estudio.txt.
"""

import numpy as np
import pandas as pd
import pytest

from estudio import coeficientes, metodos
from estudio.relevamiento import candidatos, medicion


def pliegue(semilla=1, sin_hora=None):
    """Una estación, tres modelos: `a` con sesgo según la hora, `b` sin sesgo y con más ruido, `c` corrido.

    Con `sin_hora`, el entrenamiento no tiene filas de esa hora UTC: se prueba el respaldo.
    """
    rng = np.random.default_rng(semilla)
    horas = pd.date_range('2025-01-01', periods=150 * 24, freq='h')
    obs = 15 + 5 * np.sin(np.arange(len(horas)) / 24 * 2 * np.pi) + rng.gamma(2, 1, len(horas))
    sesgo = np.where(horas.hour < 12, 3.0, -2.0)
    t = pd.DataFrame({'oaci': 'SAAR', 'hora': horas, 'horizonte': 1, 'obs': obs,
                      'a': obs + sesgo + rng.normal(0, 0.5, len(horas)),
                      'b': obs + rng.normal(0, 2.0, len(horas)),
                      'c': obs + 4 + rng.normal(0, 1.0, len(horas))})
    mes = pd.Timestamp('2025-05-01')
    ent = t[(t['hora'] >= mes - pd.Timedelta(days=90)) & (t['hora'] < mes)]
    if sin_hora is not None:
        ent = ent[ent['hora'].dt.hour != sin_hora]
    ent = ent.reset_index(drop=True)
    pru = t[(t['hora'] >= mes) & (t['hora'] < '2025-05-29')].reset_index(drop=True)
    return medicion.Pliegue(mes, ent, pru, ['a', 'b', 'c'], 0, ent)


@pytest.mark.parametrize('sin_hora', [None, 5])
def test_los_coeficientes_dan_lo_mismo_que_cada_metodo(sin_hora):
    p = pliegue(sin_hora=sin_hora)
    etapa_a, _ = metodos.predecir_continua(p.entreno, p.prueba, p.modelos)
    esperado = {
        'promedio': etapa_a['promedio'],
        'regresion': etapa_a['regresion'],
        'sesgo_hora': candidatos.sesgo_hora(p),
        'ocf': candidatos.ocf(p),
        'regresion_hora': candidatos.regresion_hora(p),
    }
    assert set(esperado) == set(coeficientes.METODOS)
    for metodo, valores in esperado.items():
        c = coeficientes.ajustar(metodo, p.entreno, p.modelos, p.mes)
        assert c.constante.shape == (24,) and c.pesos.shape == (24, 3)
        assert np.allclose(c.aplicar(p.prueba), valores, rtol=0, atol=1e-9), metodo


def test_que_cambia_con_la_hora():
    p = pliegue()
    por_metodo = {m: coeficientes.ajustar(m, p.entreno, p.modelos, p.mes) for m in coeficientes.METODOS}
    for metodo, c in por_metodo.items():
        constante_cambia = np.ptp(c.constante) > 0.5
        pesos_cambian = np.ptp(c.pesos, axis=0).max() > 1e-6
        assert constante_cambia == (metodo in ('sesgo_hora', 'ocf', 'regresion_hora')), metodo
        assert pesos_cambian == (metodo == 'ocf'), metodo
    # En los métodos que promedian, los pesos de cada hora suman 1.
    for metodo in ('promedio', 'sesgo_hora', 'ocf'):
        assert np.allclose(por_metodo[metodo].pesos.sum(axis=1), 1)


def test_redondeo_para_publicar():
    p = pliegue()
    constante, pesos = coeficientes.ajustar('ocf', p.entreno, p.modelos, p.mes).para_publicar()
    assert len(constante) == 24 and sorted(pesos) == ['a', 'b', 'c'] and all(len(w) == 24 for w in pesos.values())


def test_una_sola_estacion():
    p = pliegue()
    dos = pd.concat([p.entreno, p.entreno.assign(oaci='SAAP')], ignore_index=True)
    with pytest.raises(ValueError):
        coeficientes.ajustar('sesgo_hora', dos, p.modelos, p.mes)
