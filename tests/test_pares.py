"""Pruebas de los pares de la etapa A. Necesitan requirements-estudio.txt."""

from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from estudio import leer, pares

SMN = """FECHA     HORA  TEMP   HUM   PNM    DD    FF     NOMBRE
         [HOA]  [ºC]   [%]  [hPa]  [gr] [km/hr]
21122026     9  24.4   83  1001.6  320   15     ROSARIO AERO
21122026    10  25.0   80          320         ROSARIO AERO
21122026     0  27.0   72  1005.2   50   11     AEROPARQUE AERO
"""


def test_smn_pasa_la_hora_oficial_a_utc_y_respeta_los_blancos():
    t = leer.leer_smn(SMN)
    assert t['oaci'].tolist() == ['SAAR', 'SAAR']  # Aeroparque no es de la región
    assert t['hora'].tolist() == [datetime(2026, 12, 21, 12), datetime(2026, 12, 21, 13)]
    assert t['temperatura'].tolist() == [24.4, 25.0]
    assert t['viento'].iloc[0] == 15 and np.isnan(t['viento'].iloc[1])


@pytest.mark.parametrize('parte, esperado', [
    ('AAXX 21004 87480 12965 60902 10273 20206 30070 40099 50008 60001 81084 333 10333=', (0.0, 6)),
    ('AAXX 21124 87480 32665 60605 10268 20211 30068 40097 50011 81506 333 10273=', (0.0, 6)),
    ('AAXX 21014 87480 42965 60502 10256 20214 30077 40106 50009 80004 333 56006=', None),
    ('AAXX 21064 87468 NIL=', None),
    ('AAXX 21184 87480 12565 60308 10324 20248 30029 40057 57029 60121 81184=', (12.0, 6)),
    ('AAXX 21184 87480 12565 60308 10324 20248 30029 40057 57029 69941 81184=', (0.4, 6)),
    ('AAXX 21184 87480 12565 60308 10324 20248 30029 40057 57029 69901 81184=', (0.0, 6)),
    ('AAXX 21184 87480 22565 60308 10324 20248 333 10330 60071 87070=', (7.0, 6)),
    ('AAXX 21184 87480 12565 69999 00105 10324 20248 60252 81184=', (25.0, 12)),
])
def test_lluvia_de_un_parte_synop(parte, esperado):
    hora = datetime(2026, 12, 21, int(parte[7:9]))  # GG de YYGGi
    assert leer.lluvia_de_parte(parte, hora) == esperado


def test_synop_solo_6_horas_de_las_horas_principales():
    texto = ('87480,2026,12,21,18,00,AAXX 21184 87480 12565 60308 10324 20248 30029 40057 57029 60121 81184=\n'
             '87480,2026,12,21,12,00,AAXX 21124 87480 12665 60605 10268 20211 30068 40097 50011 60124 81506=\n'
             '99999,2026,12,21,18,00,AAXX 21184 99999 12565 60308 60121=\n')
    t = leer.leer_synop(texto)
    assert t.to_dict('records') == [{'oaci': 'SAAR', 'hora': pd.Timestamp('2026-12-21 18:00'), 'lluvia': 12.0}]


@pytest.mark.parametrize('metar, racha, tormenta', [
    ('SAAR 220000Z 01011KT 340V040 9999 -TSRA SCT048 SCT049CB 28/22 Q1003', None, True),
    ('SAAR 220014Z 18014G28KT 9999 TS SCT048 26/22 Q1004', 28 * 1.852, True),
    ('SAAR 220100Z 14010KT 9999 SCT049CB 25/21 Q1003 RETS', None, True),
    ('SAAV 210000Z 15005KT 9999 FEW040TCU BKN200 29/23 Q1010', None, False),
    ('SAAV 210000Z 15005KT 9999 VCTS 29/23 Q1010', None, True),
    ('SAAV 210000Z 15010G20MPS 9999 29/23 Q1010 RMK TS AL NORTE', 72.0, False),
])
def test_metar(metar, racha, tormenta):
    r, t = leer.datos_metar(metar)
    assert t == tormenta
    assert (np.isnan(r) if racha is None else r == pytest.approx(racha))


def test_ventanas_metar():
    horas = [datetime(2026, 12, 21, h, m) for h, m in ((1, 0), (2, 0), (3, 0), (4, 0), (5, 30), (6, 0), (7, 0))]
    metar = pd.DataFrame({'oaci': 'SAAR', 'hora': horas, 'racha': [np.nan, 40, np.nan, np.nan, 55, np.nan, 90],
                          'tormenta': [False, False, False, True, False, False, False]})
    v = pares.ventanas_metar(metar)
    # La ventana (00, 06] tiene 6 partes; la de (06, 12], uno solo: no cuenta.
    assert v.to_dict('records') == [
        {'oaci': 'SAAR', 'hora': pd.Timestamp('2026-12-21 06:00'), 'racha': 55.0, 'tormenta': 1.0}]


def test_par_calculado_a_mano():
    """Lluvia de 6 h que termina a las 12 UTC, pronosticada 2 días antes, y temperatura de las 12 UTC.

    Pronóstico de lluvia de la hora previa, de las 07 a las 12 UTC: 0, 0.5, 1.2, 0, 2.3 y 0.1 mm.
    Suma a mano: 4.1 mm. El SYNOP de las 12 UTC informa 6 mm en 6 h (grupo 60061).
    La temperatura de las 09 hora oficial (12 UTC) es 24.4 °C; el pronóstico, 23.9 °C.
    """
    horas = pd.date_range('2026-12-21 00:00', '2026-12-21 23:00', freq='h')
    lluvia = np.zeros(len(horas))
    lluvia[7:13] = [0, 0.5, 1.2, 0, 2.3, 0.1]
    temp = np.full(len(horas), 20.0)
    temp[12] = 23.9
    tabla = pd.DataFrame({'precipitation_previous_day2': lluvia, 'temperature_2m_previous_day2': temp}, index=horas)

    def leer_pronosticos(modelo, oaci):
        return tabla if oaci == 'SAAR' else pd.DataFrame()

    synop = leer.leer_synop('87480,2026,12,21,12,00,AAXX 21124 87480 12665 60605 10268 20211 60061 81506=')
    obs = synop.rename(columns={'lluvia': 'obs'})
    t = pares.armar('lluvia6', obs, ['gfs_global'], leer_pronosticos)
    fila = t[t['horizonte'] == 2].iloc[0]
    assert fila['hora'] == pd.Timestamp('2026-12-21 12:00')
    assert fila['obs'] == 6.0
    assert fila['gfs_global'] == pytest.approx(4.1, abs=1e-5)
    # En el día 1 no hay pronóstico: la fila no queda.
    assert (t['horizonte'] == 1).sum() == 0

    smn = leer.leer_smn(SMN).rename(columns={'temperatura': 'obs'})[['oaci', 'hora', 'obs']]
    t = pares.armar('temperatura', smn, ['gfs_global'], leer_pronosticos)
    fila = t[(t['horizonte'] == 2) & (t['hora'] == pd.Timestamp('2026-12-21 12:00'))].iloc[0]
    assert (fila['obs'], round(float(fila['gfs_global']), 4)) == (24.4, 23.9)
