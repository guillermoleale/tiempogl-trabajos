"""Las tres tablas del punto 4.1 de la revisión del 28/12/2026, rehechas con `medicion`.

Sirven de control de la medición corregida: tienen que dar lo mismo que la revisión, que las calculó con
scripts temporales. Viento, los 9 modelos del modelo propio, 7 estaciones, meses cerrados hasta 2026-11.

- a: el método de cada día publicado, medido en su borde cercano (pronósticos del día N−1).
- b: los pliegues de la etapa A (7 estaciones juntas), con el error de las filas de Rosario Aero.
- c: los pliegues de la etapa A, con los modelos elegidos solo con el entrenamiento.
"""

from __future__ import annotations

import pandas as pd

from estudio import ajuste

from . import medicion

HASTA = pd.Timestamp('2026-12-01')
ESTACION = ajuste.ESTACION


def tablas(viento: pd.DataFrame) -> pd.DataFrame:
    salida = []
    casos = (
        ('a', medicion.Medicion('publicada', 'juntas', 'entreno_y_prueba'), range(2, 8), False),
        ('b', medicion.ETAPA_A, range(1, 8), True),
        ('c', medicion.Medicion('estudio', 'juntas', 'entreno'), range(1, 8), False),
    )
    for tabla_id, m, dias, por_estacion in casos:
        res = medicion.medir(viento, 'viento', dias, m, hasta=HASTA, por_estacion=por_estacion)
        comp = medicion.compuerta(res, sorted(set(res['metodo'])))
        for dia, metodo in ajuste.METODO.items():
            fila = comp[(comp['dia'] == dia) & (comp['metodo'] == metodo)
                        & (comp['estacion'] == (ESTACION if tabla_id == 'b' else medicion.TODAS))
                        & (comp['borde'] != 'lejano')]
            if len(fila):
                salida.append({'tabla': tabla_id, **fila.iloc[0].to_dict()})
    return pd.DataFrame(salida)
