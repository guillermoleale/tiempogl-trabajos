"""Pruebas de los candidatos del relevamiento. Necesitan requirements-estudio.txt; la de boosting, además,
requirements-relevamiento.txt (sin scikit-learn se saltea)."""

import numpy as np
import pandas as pd
import pytest

from estudio import metodos
from estudio.relevamiento import candidatos, medicion


def pliegue_continuo(semilla=1, n_dias=150):
    """`a` con un sesgo que depende de la hora (+3 de noche, −3 de día); `b` sin sesgo y con más ruido."""
    rng = np.random.default_rng(semilla)
    horas = pd.date_range('2025-01-01', periods=n_dias * 24, freq='h')
    obs = 15 + 5 * np.sin(np.arange(len(horas)) / 24 * 2 * np.pi) + rng.normal(0, 1, len(horas))
    sesgo = np.where((horas.hour >= 12) & (horas.hour < 24), -3.0, 3.0)
    t = pd.DataFrame({'oaci': 'SAAR', 'hora': horas, 'horizonte': 1, 'obs': obs,
                      'a': obs + sesgo + rng.normal(0, 0.5, len(horas)),
                      'b': obs + rng.normal(0, 2.0, len(horas))})
    mes = pd.Timestamp('2025-05-01')
    ent = t[(t['hora'] >= mes - pd.Timedelta(days=90)) & (t['hora'] < mes)].reset_index(drop=True)
    pru = t[(t['hora'] >= mes) & (t['hora'] < '2025-05-29')].reset_index(drop=True)
    return medicion.Pliegue(mes, ent, pru, ['a', 'b'], 0, ent, t[t['hora'] < mes].reset_index(drop=True))


def test_sesgo_por_hora_corrige_el_ciclo_diario():
    p = pliegue_continuo()
    obs = p.prueba['obs'].to_numpy()
    sin_hora = metodos.predecir_continua(p.entreno, p.prueba, p.modelos)[0]['promedio_corregido']
    assert metodos.ema(candidatos.sesgo_hora(p), obs) < 0.8 * metodos.ema(sin_hora, obs)


def test_ocf_le_da_mas_peso_al_modelo_con_menos_error():
    p = pliegue_continuo()
    obs = p.prueba['obs'].to_numpy()
    assert metodos.ema(candidatos.ocf(p), obs) < metodos.ema(candidatos.sesgo_hora(p), obs)


def test_ocf_con_decaimiento_sigue_un_cambio_de_sesgo():
    p = pliegue_continuo()
    ent = p.entreno.copy()
    # En los últimos 20 días del entrenamiento, `a` pasa a tener +2 más: el sesgo con decaimiento lo
    # sigue más que el promedio simple de los 90 días.
    ultimos = ent['hora'] >= p.mes - pd.Timedelta(days=20)
    ent.loc[ultimos, 'a'] += 2
    pru = p.prueba.assign(a=p.prueba['a'] + 2)
    q = medicion.Pliegue(p.mes, ent, pru, ['a'], 0, ent)
    obs = pru['obs'].to_numpy()
    assert metodos.ema(candidatos.ocf(q), obs) < metodos.ema(candidatos.sesgo_hora(q), obs)


def test_regresion_hora_con_constante_por_hora():
    p = pliegue_continuo()
    obs = p.prueba['obs'].to_numpy()
    una = metodos.predecir_continua(p.entreno, p.prueba, p.modelos)[0]['regresion']
    assert metodos.ema(candidatos.regresion_hora(p), obs) < 0.8 * metodos.ema(una, obs)


def test_boosting():
    pytest.importorskip('sklearn')
    p = pliegue_continuo()
    with pytest.raises(ValueError):  # sin el entrenamiento largo no cae en silencio al de 90 días
        candidatos.boosting(medicion.Pliegue(p.mes, p.entreno, p.prueba, p.modelos, 0, p.entreno))
    pred = candidatos.boosting(p)
    assert not np.isnan(pred).any()
    assert metodos.ema(pred, p.prueba['obs'].to_numpy()) < metodos.ema(p.prueba['b'].to_numpy(), p.prueba['obs'].to_numpy())


def pliegue_evento(variable='lluvia6', semilla=2):
    rng = np.random.default_rng(semilla)
    horas = pd.date_range('2024-02-01', periods=500 * 4, freq='6h')
    señal = rng.gamma(0.4, 3, len(horas))
    obs = np.where(rng.uniform(size=len(horas)) < 0.7, señal, 0) * rng.uniform(0.5, 1.5, len(horas))
    t = pd.DataFrame({'oaci': 'SAAR', 'hora': horas, 'horizonte': 1, 'obs': obs,
                      'a': señal * rng.uniform(0.6, 1.4, len(horas)),
                      'b': señal * rng.uniform(0.2, 1.8, len(horas))})
    if variable == 'tormenta6':
        t['obs'] = (t['obs'] >= 1).astype(float)
        t = t.rename(columns={'a': 'a:lluvia', 'b': 'b:lluvia'})
        t['a'] = 500 * t['a:lluvia']  # CAPE solo de `a`
    mes = pd.Timestamp('2025-04-01')
    ent = t[t['hora'] < mes].reset_index(drop=True)
    pru = t[(t['hora'] >= mes) & (t['hora'] < '2025-05-01')].reset_index(drop=True)
    otra = ent.assign(oaci='SAAV')
    return medicion.Pliegue(mes, ent, pru, ['a', 'b'], 0, ent, None, pd.concat([ent, otra], ignore_index=True))


@pytest.mark.parametrize('variable', ['lluvia6', 'tormenta6'])
def test_candidatos_de_eventos_dan_probabilidades_que_ganan_a_la_climatologia(variable):
    p = pliegue_evento(variable)
    obs = medicion.objetivo(p.prueba, variable)
    clima = metodos.brier(np.full(len(obs), medicion.objetivo(p.entreno, variable).mean()), obs)
    for nombre in candidatos.EVENTOS:
        prob = getattr(candidatos, nombre)(p, variable)
        assert ((prob >= 0) & (prob <= 1)).all()
        assert metodos.brier(prob, obs) < clima


def test_logistica_media_usa_el_entrenamiento_conjunto():
    p = pliegue_evento()
    # Otra estación con los mismos pronósticos y sin lluvia: el ajuste conjunto da menos probabilidad.
    seca = p.entreno.assign(oaci='SAAV', obs=0.0)
    conjunto = medicion.Pliegue(p.mes, p.entreno, p.prueba, p.modelos, 0, p.entreno, None,
                                pd.concat([p.entreno, seca], ignore_index=True))
    local = medicion.Pliegue(p.mes, p.entreno, p.prueba, p.modelos, 0, p.entreno, None, p.entreno)
    assert candidatos.logistica_media(conjunto, 'lluvia6').mean() < candidatos.logistica_media(local, 'lluvia6').mean()
    # Sin entrenamiento conjunto no cae en silencio al de la estación.
    with pytest.raises(ValueError):
        candidatos.logistica_media(medicion.Pliegue(p.mes, p.entreno, p.prueba, p.modelos, 0, p.entreno), 'lluvia6')
    assert candidatos._rasgos_media(p.prueba, p.modelos, 'lluvia6').shape == (len(p.prueba), 5)


def test_orden_de_simplicidad_cubre_todos_los_metodos():
    assert set(candidatos.CONTINUOS) | set(candidatos.EVENTOS) <= set(candidatos.ORDEN)
    assert set(metodos.METODOS) - {'mejor_solo'} <= set(candidatos.ORDEN)
