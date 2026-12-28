"""Pruebas de la medición corregida del relevamiento. Necesitan requirements-estudio.txt."""

import json

import numpy as np
import pandas as pd
import pytest

from estudio import evaluar
from estudio.relevamiento import dia0, medicion, pares0
from trabajos import fuentes, pasado


def tabla(n_dias=240, semilla=1, estaciones=('SAAR', 'SAFV'), horizontes=(1, 2)):
    """Pares inventados: `a` con sesgo de +2 por día de anticipación, `b` sin sesgo y con más ruido."""
    rng = np.random.default_rng(semilla)
    horas = pd.date_range('2025-01-01', periods=n_dias * 24, freq='h')
    partes = []
    for i, oaci in enumerate(estaciones):
        obs = 20 + i + 5 * np.sin(np.arange(len(horas)) / 24 * 2 * np.pi) + rng.normal(0, 1, len(horas))
        for h in horizontes:
            partes.append(pd.DataFrame({
                'oaci': oaci, 'hora': horas, 'horizonte': np.int8(h), 'obs': obs,
                'a': obs + 2 * h + rng.normal(0, 1, len(horas)),
                'b': obs + rng.normal(0, 1.5 + 0.2 * h, len(horas)),
                'c': obs - 1 + rng.normal(0, 2, len(horas)),
            }))
    return pd.concat(partes, ignore_index=True)


def tabla_evento(n_dias=700, semilla=2):
    rng = np.random.default_rng(semilla)
    horas = pd.date_range('2024-02-01', periods=n_dias * 4, freq='6h')
    señal = rng.gamma(0.4, 3, len(horas))
    obs = np.where(rng.uniform(size=len(horas)) < 0.7, señal, 0) * rng.uniform(0.5, 1.5, len(horas))
    return pd.DataFrame({
        'oaci': 'SAAR', 'hora': horas, 'horizonte': np.int8(1), 'obs': obs, 'origen': 'directo',
        'a': señal * rng.uniform(0.6, 1.4, len(horas)), 'b': señal * rng.uniform(0.2, 1.8, len(horas)),
    })


def iguales(nuevos, viejos):
    assert [p.mes for p in nuevos] == [p.mes for p in viejos]
    for n, v in zip(nuevos, viejos):
        assert n.modelos == v.modelos
        pd.testing.assert_frame_equal(n.entreno, v.entreno)
        pd.testing.assert_frame_equal(n.prueba, v.prueba)
        pd.testing.assert_frame_equal(n.entreno_base, n.entreno)


@pytest.mark.parametrize('variable', ['temperatura', 'viento'])
def test_por_defecto_da_los_pliegues_de_la_etapa_a(variable):
    t = tabla()
    t = t[t['horizonte'] == 1]
    iguales(medicion.pliegues(t, t, variable), evaluar.pliegues(t, variable))


def test_por_defecto_da_los_pliegues_de_la_etapa_a_en_eventos():
    t = tabla_evento()
    iguales(medicion.pliegues(t, t, 'lluvia6'), evaluar.pliegues(t, 'lluvia6'))


@pytest.mark.parametrize('variable,t', [('temperatura', tabla()), ('lluvia6', tabla_evento())])
def test_por_defecto_da_los_errores_de_la_etapa_a(variable, t):
    t = t[t['horizonte'] == 1]
    viejo = evaluar.evaluar(t, variable, 1).set_index(['mes', 'metodo'])['error']
    nuevo = medicion.medir(t, variable, [1], medicion.ETAPA_A).set_index(['mes', 'metodo'])['error']
    comunes = viejo.index.intersection(nuevo.index)
    assert len(comunes) == len(viejo)
    np.testing.assert_allclose(nuevo[comunes].to_numpy(), viejo[comunes].to_numpy(), rtol=1e-12)


def test_bordes_del_dia_publicado():
    assert medicion.bordes(3, 'estudio') == [('estudio', 3)]
    assert medicion.bordes(3, 'publicada') == [('cercano', 2), ('lejano', 3)]
    assert medicion.bordes(1, 'publicada')[0] == ('cercano', 0)


def test_anticipacion_publicada_entrena_con_el_dia_n_y_prueba_con_el_anterior():
    t = tabla(horizontes=(1, 2))
    ps = medicion.pliegues(t[t['horizonte'] == 2], t[t['horizonte'] == 1], 'temperatura')
    assert ps
    for p in ps:
        assert set(p.entreno['horizonte']) == {2}
        assert set(p.prueba['horizonte']) == {1}
        # El mejor modelo solo se elige a la anticipación que se prueba.
        assert set(p.entreno_base['horizonte']) == {1}
        assert p.entreno_base['hora'].max() < p.mes


def test_el_mejor_modelo_solo_se_elige_a_la_anticipacion_probada():
    t = tabla(horizontes=(1, 2))
    # En el día 2, `a` tiene sesgo +4 y no es el mejor; en el día 1, sin sesgo, es el mejor.
    t.loc[t['horizonte'] == 1, 'a'] = t.loc[t['horizonte'] == 1, 'obs'] + 0.1
    res = medicion.medir(t, 'temperatura', [2], medicion.Medicion('publicada', 'juntas', 'entreno'))
    base = res[res['metodo'] == medicion.BASE]
    assert set(base[base['borde'] == 'cercano']['mejor_modelo']) == {'a'}
    assert set(base[base['borde'] == 'lejano']['mejor_modelo']) == {'b'}


def test_estaciones_solas_entrenan_y_miden_cada_una():
    t = tabla()
    t1 = t[t['horizonte'] == 1]
    res = medicion.medir(t1, 'temperatura', [1], medicion.Medicion('estudio', 'solas', 'entreno_y_prueba'))
    assert set(res['entreno']) == {'SAAR', 'SAFV'}
    assert (res['entreno'] == res['estacion']).all()
    # Una estación sola da lo mismo que su tabla sola.
    sola = medicion.medir(t1[t1['oaci'] == 'SAFV'], 'temperatura', [1], medicion.ETAPA_A)
    a = res[res['entreno'] == 'SAFV'].set_index(['mes', 'metodo'])['error']
    b = sola.set_index(['mes', 'metodo'])['error']
    np.testing.assert_allclose(a.sort_index().to_numpy(), b.sort_index().to_numpy())


def test_eleccion_solo_con_el_entrenamiento_deja_filas_sin_valor():
    t = tabla()
    t = t[t['horizonte'] == 1].copy()
    # `c` falta en la mitad de mayo: con la etapa A no entra ese mes; eligiendo con el entrenamiento,
    # entra y las filas sin `c` quedan sin valor.
    hueco = (t['hora'] >= '2025-05-01') & (t['hora'] < '2025-05-16')
    t.loc[hueco, 'c'] = np.nan
    mayo = pd.Timestamp('2025-05-01')
    viejo = next(p for p in medicion.pliegues(t, t, 'temperatura') if p.mes == mayo)
    nuevo = next(p for p in medicion.pliegues(t, t, 'temperatura', eleccion='entreno') if p.mes == mayo)
    assert 'c' not in viejo.modelos and 'c' in nuevo.modelos
    assert nuevo.sin_valor == int(hueco.sum()) and len(nuevo.prueba) == 31 * 24 * 2 - int(hueco.sum())


def test_mes_sin_ningun_valor_cuenta_como_perdido():
    t = tabla()
    t = t[t['horizonte'] == 1].copy()
    t.loc[(t['hora'] >= '2025-05-01') & (t['hora'] < '2025-06-01'), 'c'] = np.nan
    res = medicion.medir(t, 'temperatura', [1], medicion.Medicion('estudio', 'juntas', 'entreno'))
    mayo = res[res['mes'] == '2025-05']
    assert len(mayo) and mayo['error'].isna().all() and (mayo['n'] == 0).all()
    comp = medicion.compuerta(res, ['promedio'])
    assert not comp.iloc[0]['pasa'] and comp.iloc[0]['ganados'] < comp.iloc[0]['meses']


def test_dia_publicado_pasa_solo_si_pasa_en_los_dos_bordes():
    filas = []
    for borde, pasa in (('cercano', False), ('lejano', True)):
        filas.append({'variable': 'viento', 'dia': 4, 'entreno': 'SAAR', 'estacion': 'SAAR', 'metodo': 'promedio',
                      'borde': borde, 'pasa': pasa, 'meses': 30, 'ganados': 29 if not pasa else 30,
                      'mejora_media': 0.05, 'mejora_minima': -0.01 if not pasa else 0.01})
    pub = medicion.compuerta_publicada(pd.DataFrame(filas))
    assert len(pub) == 1 and not pub.iloc[0]['pasa'] and pub.iloc[0]['mejora_minima'] == -0.01


def test_pedidos_del_dia_0():
    pedidos = dia0.pedidos()
    assert all(p.url.startswith(fuentes.OPEN_METEO_ANTERIORES) for p in pedidos)
    assert all('models=' in p.url and p.url.split('models=')[1].split('&')[0].count(',') <= 1 for p in pedidos)
    assert all(p.clave.startswith('open-meteo/dia0/SAAR/') and p.clave.endswith('.json.gz') for p in pedidos)
    # Todos los modelos de la bajada del pasado, de a dos.
    modelos = {m for p in pedidos for m in p.clave.split('/')[3].split('+')}
    assert modelos == set(pasado.MODELOS)
    assert sum(p.costo for p in pedidos) < 400


def test_pares_del_dia_0(tmp_path, monkeypatch):
    monkeypatch.setenv('CRUDO_LOCAL', str(tmp_path))
    horas = pd.date_range('2025-01-01', periods=48, freq='h')
    carpeta = tmp_path / 'open-meteo' / 'dia0' / 'SAAR' / 'gfs_global+icon_global'
    carpeta.mkdir(parents=True)
    hourly = {'time': [h.strftime('%Y-%m-%dT%H:%M') for h in horas]}
    for v in dia0.VARIABLES:
        hourly[f'{v}_gfs_global'] = [1.0] * 48
        hourly[f'{v}_icon_global'] = [2.0] * 48
    import gzip
    (carpeta / '2025-01-01_2025-01-02.json.gz').write_bytes(gzip.compress(json.dumps({'hourly': hourly}).encode()))
    obs = pd.DataFrame({'oaci': 'SAAR', 'hora': horas, 'obs': np.arange(48.0)})
    t = pares0.armar('viento', obs, ['gfs_global', 'icon_global', 'jma_gsm'])
    assert (t['horizonte'] == 0).all() and len(t) == 48
    assert (t['gfs_global'] == 1).all() and (t['icon_global'] == 2).all() and 'jma_gsm' not in t
    lluvia = pares0.armar('lluvia6', obs, ['gfs_global'])
    # Ventanas de 6 h que terminan a las 00, 06, 12 y 18 UTC, con las 6 horas completas.
    assert lluvia['hora'].dt.hour.isin([0, 6, 12, 18]).all() and (lluvia['gfs_global'] == 6).all()
