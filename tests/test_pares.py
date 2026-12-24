"""Pruebas de los pares de la etapa A. Necesitan requirements-estudio.txt."""

from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from estudio import controles, leer, pares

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
    ('AAXX 21004 87480 12965 60902 10273 20206 30070 40099 50008 60001 81084 333 10333=', ('1', {6: 0.0})),
    ('AAXX 21124 87480 32665 60605 10268 20211 30068 40097 50011 81506 333 10273=', ('3', {})),
    ('AAXX 21014 87480 42965 60502 10256 20214 30077 40106 50009 80004 333 56006=', ('4', {})),
    ('AAXX 21064 87468 NIL=', None),
    ('AAXX 21184 87480 12565 60308 10324 20248 30029 40057 57029 60121 81184=', ('1', {6: 12.0})),
    ('AAXX 21184 87480 12565 60308 10324 20248 30029 40057 57029 69941 81184=', ('1', {6: 0.4})),
    ('AAXX 21184 87480 12565 60308 10324 20248 30029 40057 57029 69901 81184=', ('1', {6: 0.0})),
    ('AAXX 21184 87480 22565 60308 10324 20248 333 10330 60071 87070=', ('2', {6: 7.0})),
    ('AAXX 21184 87480 12565 69999 00105 10324 20248 60252 81184=', ('1', {12: 25.0})),
    # 12 UTC con iR 0: 24 h en la sección 1 y 6 h en la 3 (parte real de Sauce Viejo).
    ('AAXX 22124 87371 01362 73609 10247 20232 30040 40061 53001 60464 70196 83689 '
     '333 10261 20220 56877 69951 83709 84360 86170=', ('0', {6: 0.5, 24: 46.0})),
    # Sección 5 mal marcada (5555): su grupo 61322 no es lluvia (parte real de Sauce Viejo).
    ('AAXX 19124 87371 01962 00000 10259 20171 30090 40100 52010 333 10259 20171 5555 10099 61322 73618=', ('0', {})),
    # Marcos Juárez cierra de noche: a las 12 UTC, 12 h en la sección 3.
    ('AAXX 22124 87467 01970 21403 10244 20226 39926 40057 50011 60544 700// 80005 '
     '333 1//// 20193 32017 56009 60042 82270=', ('0', {12: 4.0, 24: 54.0})),
])
def test_lluvia_de_un_parte_synop(parte, esperado):
    assert leer.lluvia_de_parte(parte) == esperado


def test_synop_solo_6_horas_de_las_horas_principales():
    texto = ('87480,2026,12,21,18,00,AAXX 21184 87480 12565 60308 10324 20248 30029 40057 57029 60121 81184=\n'
             '87480,2026,12,21,19,00,AAXX 21194 87480 42565 60308 10324 20248=\n'
             '87480,2026,12,21,12,00,AAXX 21124 87480 12665 60605 10268 20211 30068 40097 50011 60124 81506=\n'
             '99999,2026,12,21,18,00,AAXX 21184 99999 12565 60308 60121=\n')
    t = leer.lluvia_6_horas(leer.leer_synop(texto))
    # La de las 12 UTC trae solo 24 h y faltan las de 6 h anteriores: queda sin dato.
    assert t.to_dict('records') == [
        {'oaci': 'SAAR', 'hora': pd.Timestamp('2026-12-21 18:00'), 'lluvia': 12.0, 'origen': 'grupo'}]


def _synop(omm, dia, hora, ir, grupo6):
    return f'{omm},2026,12,{dia:02d},{hora:02d},00,AAXX {dia:02d}{hora:02d}4 {omm} {ir}2565 60308 10324 {grupo6}='


def test_synop_12_utc():
    lineas = []
    for omm, g18, g00, g06, g12 in (
        (87480, '60051', '60021', '60001', '60074'),   # 24 h = 5 + 2 + 0: sin grupo de 6 h, vale 0
        (87467, '60121', '60021', '60001', '60154'),   # 15 contra 14, dentro del redondeo: vale 0
        (87371, '60001', '60001', '60001', '60034'),   # 3 contra 0: no cierra, sin dato
        (87374, '60101', '60001', '60001', '60054'),   # 5 contra 10: no cierra, sin dato
        (87548, '60021', '60001', None, '60054'),      # sin la de las 06: sin dato
        (87468, '60001', '60001', '60001', None),      # iR 3: vale 0
        (87497, '60001', '60001', None, None),         # iR 3 sin la de las 06: sin dato, como si lloviera
    ):
        lineas.append(_synop(omm, 21, 18, 1, g18))
        lineas.append(_synop(omm, 22, 0, 1, g00))
        if g06:
            lineas.append(_synop(omm, 22, 6, 1, g06))
        lineas.append(_synop(omm, 22, 12, 1 if g12 else 3, g12 or ''))
    # Con la de las 06 pero sin las de las 18 y las 00 no se puede controlar: vale 0.
    lineas += [_synop(87480, 23, 6, 1, '60001'), _synop(87480, 23, 12, 1, '60024')]
    t = leer.lluvia_6_horas(leer.leer_synop('\n'.join(lineas)))
    doce = t[t['hora'].dt.hour == 12].set_index(['oaci', t.loc[t['hora'].dt.hour == 12, 'hora'].dt.day])
    assert doce['lluvia'].to_dict() == {('SAAR', 22): 0.0, ('SAOM', 22): 0.0, ('SAFV', 22): 0.0, ('SAAR', 23): 0.0}
    assert doce['origen'].to_dict() == {('SAAR', 22): 'sin_grupo', ('SAOM', 22): 'sin_grupo',
                                        ('SAFV', 22): 'ir3', ('SAAR', 23): 'sin_grupo'}


def test_synop_12_utc_con_grupo_de_6_h_pide_la_de_las_06():
    texto = '\n'.join([
        _synop(87480, 22, 12, 0, '60244 333 60061'),
        _synop(87371, 22, 6, 1, '60001'),
        _synop(87371, 22, 12, 0, '60244 333 60061'),
    ])
    t = leer.lluvia_6_horas(leer.leer_synop(texto))
    doce = t[t['hora'] == pd.Timestamp('2026-12-22 12:00')]
    assert doce[['oaci', 'lluvia', 'origen']].to_dict('records') == [{'oaci': 'SAAV', 'lluvia': 6.0, 'origen': 'grupo'}]


@pytest.mark.parametrize('metar, racha, tormenta', [
    ('SAAR 220000Z 01011KT 340V040 9999 -TSRA SCT048 SCT049CB 28/22 Q1003', None, True),
    ('SAAR 220014Z 18014G28KT 9999 TS SCT048 26/22 Q1004', 28 * 1.852, True),
    ('SAAR 220100Z 14010KT 9999 SCT049CB 25/21 Q1003 RETS', None, True),
    ('SAAV 210000Z 15005KT 9999 FEW040TCU BKN200 29/23 Q1010', None, False),
    ('SAAV 210000Z 15005KT 9999 VCTS 29/23 Q1010', None, True),
    ('SAAV 210000Z 15010G20MPS 9999 29/23 Q1010 RMK TS AL NORTE', 72.0, False),
    # Lo que viene después de TEMPO o BECMG es pronóstico, no observación.
    ('SAAR 220000Z 18014G40KT 9999 SCT040 28/22 Q1003 TEMPO 18015G28KT TSRA', 40 * 1.852, False),
])
def test_metar(metar, racha, tormenta):
    r, t = leer.datos_metar(metar)
    assert t == tormenta
    assert (np.isnan(r) if racha is None else r == pytest.approx(racha))


def test_ventanas_metar():
    horas = [datetime(2026, 12, 21, h, m) for h, m in ((1, 0), (2, 0), (3, 0), (4, 0), (5, 30), (6, 0), (7, 0),
                                                         (13, 0), (13, 10), (13, 20), (13, 30), (13, 40))]
    metar = pd.DataFrame({'oaci': 'SAAR', 'hora': horas,
                          'racha': [np.nan, 40, np.nan, np.nan, 55, np.nan, 90, 60, 70, 80, 60, 50],
                          'tormenta': [False, False, False, True, False, False, False, True, True, True, True, True]})
    v = pares.ventanas_metar(metar)
    # La ventana (00, 06] tiene partes en 6 horas; la de (06, 12], en una sola: no cuenta. La de
    # (12, 18] tiene 5 partes, pero todos de la misma hora: tampoco cuenta.
    assert v.to_dict('records') == [
        {'oaci': 'SAAR', 'hora': pd.Timestamp('2026-12-21 06:00'), 'racha': 55.0, 'tormenta': 1.0}]


def test_par_calculado_a_mano():
    """Lluvia de 6 h que termina a las 12 UTC, pronosticada 2 días antes, y temperatura de las 12 UTC.

    Pronóstico de lluvia de la hora previa, de las 07 a las 12 UTC: 0, 0.5, 1.2, 0, 2.3 y 0.1 mm.
    Suma a mano: 4.1 mm. El SYNOP de las 12 UTC informa 6 mm en 6 h (grupo 60061 de la sección 3).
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

    synop = leer.lluvia_6_horas(leer.leer_synop(
        '87480,2026,12,20,18,00,AAXX 20184 87480 12665 60605 10268 60001=\n'
        '87480,2026,12,21,00,00,AAXX 21004 87480 12665 60605 10268 60001=\n'
        '87480,2026,12,21,06,00,AAXX 21064 87480 12665 60605 10268 60001=\n'
        '87480,2026,12,21,12,00,AAXX 21124 87480 02665 60605 10268 20211 60064 81506 333 60061=\n'))
    obs = synop.rename(columns={'lluvia': 'obs'})
    t = pares.armar('lluvia6', obs, ['gfs_global'], leer_pronosticos)
    fila = t[(t['horizonte'] == 2) & (t['hora'] == pd.Timestamp('2026-12-21 12:00'))].iloc[0]
    assert fila['origen'] == 'grupo'
    assert fila['hora'] == pd.Timestamp('2026-12-21 12:00')
    assert fila['obs'] == 6.0
    assert fila['gfs_global'] == pytest.approx(4.1, abs=1e-5)
    # En el día 1 no hay pronóstico: la fila no queda.
    assert (t['horizonte'] == 1).sum() == 0

    smn = leer.leer_smn(SMN).rename(columns={'temperatura': 'obs'})[['oaci', 'hora', 'obs']]
    t = pares.armar('temperatura', smn, ['gfs_global'], leer_pronosticos)
    fila = t[(t['horizonte'] == 2) & (t['hora'] == pd.Timestamp('2026-12-21 12:00'))].iloc[0]
    assert (fila['obs'], round(float(fila['gfs_global']), 4)) == (24.4, 23.9)


def test_control_de_las_12_utc():
    h = pd.Timestamp('2025-03-02 12:00')
    fila = lambda oaci, hora, ir, l6, l24=np.nan: {'oaci': oaci, 'hora': hora, 'ir': ir, 'lluvia6': l6, 'lluvia24': l24}
    synop = pd.DataFrame([
        # SAAR: 2 + 0 + 3 = 5 y la de 24 h dice 5: iguales.
        fila('SAAR', h - pd.Timedelta(hours=18), '1', 2.0), fila('SAAR', h - pd.Timedelta(hours=12), '3', np.nan),
        fila('SAAR', h - pd.Timedelta(hours=6), '1', 3.0), fila('SAAR', h, '1', np.nan, 5.0),
        # SAAV: 0,4 + 0 + 0 contra 1: la diferencia, 0,6, entra en el redondeo (0,5 + 3 × 0,05 = 0,65).
        fila('SAAV', h - pd.Timedelta(hours=18), '1', 0.4), fila('SAAV', h - pd.Timedelta(hours=12), '3', np.nan),
        fila('SAAV', h - pd.Timedelta(hours=6), '3', np.nan), fila('SAAV', h, '1', np.nan, 1.0),
        # SAAP: 10 en 6 h y la de 24 h dice 2: no cierran.
        fila('SAAP', h - pd.Timedelta(hours=18), '1', 10.0), fila('SAAP', h - pd.Timedelta(hours=12), '3', np.nan),
        fila('SAAP', h - pd.Timedelta(hours=6), '3', np.nan), fila('SAAP', h, '1', np.nan, 2.0),
        # SAAJ: falta la de las 00 UTC: no entra al control.
        fila('SAAJ', h - pd.Timedelta(hours=18), '3', np.nan), fila('SAAJ', h - pd.Timedelta(hours=6), '3', np.nan),
        fila('SAAJ', h, '1', np.nan, 1.0),
    ])
    assert controles.control_12_utc(synop) == {
        'candidatos': 4, 'completos': 3, 'iguales': 1, 'dentro_del_redondeo': 2, 'no_cierran': 1}


def test_orden_de_modelos_con_una_serie():
    serie = pd.Series(['jma_gsm', 'gfs_global', 'zz_otro'])
    assert controles._en_orden(serie) == ['gfs_global', 'jma_gsm', 'zz_otro']


def test_temperatura_sin_fuera_de_rango(tmp_path):
    pd.DataFrame({'horizonte': [1, 1, 1, 2], 'obs': [10.0, 10.0, 10.0, 5.0],
                  'm': [11.0, -50.0, 10.0, 7.0]}).to_parquet(tmp_path / 'temperatura.parquet', index=False)
    t = controles.temperatura_sin_fuera_de_rango(tmp_path, 'm')
    assert t.loc[1, 'todos'] == pytest.approx(61 / 3)
    assert t.loc[1, 'sin_fuera'] == pytest.approx(0.5)
    assert t.loc[1, 'pares_fuera'] == 1
    assert t.loc[2, 'pares_fuera'] == 0
