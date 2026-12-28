"""Punto de entrada del relevamiento. Ver el texto de `estudio/relevamiento/__init__.py`."""

from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from .. import local, metodos, pares
from . import __doc__ as AYUDA
from . import candidatos, datos, dia0, medicion, pares0, revision


def en_paralelo(tarea, argumentos) -> pd.DataFrame:
    # Un hilo por proceso: los árboles de scikit-learn usan OpenMP y si no se pisan entre procesos.
    os.environ['OMP_NUM_THREADS'] = '1'
    with ProcessPoolExecutor(max_workers=min(len(argumentos), os.cpu_count() or 1)) as procesos:
        return pd.concat(procesos.map(tarea, argumentos), ignore_index=True)


def main(argumentos: list[str]) -> None:
    paso = argumentos[0] if argumentos else ''
    if paso == 'bajar-dia0':
        dia0.correr()
    elif paso == 'pares':
        print(f'{local.sincronizar((dia0.PREFIJO,))} archivos del día 0 bajados a {local.carpeta()}')
        for variable, filas in pares0.armar_todo(datos.carpeta_pares0(), datos.MODELOS).items():
            print(f'{variable}, día 0: {filas} filas')
    elif paso == 'revision':
        resultado = revision.tablas(datos.tabla('viento'))
        datos.RESULTADOS.mkdir(parents=True, exist_ok=True)
        resultado.to_csv(datos.RESULTADOS / 'revision-4-1.csv', index=False, float_format='%.4g')
        print(resultado[['tabla', 'dia', 'metodo', 'estacion', 'borde', 'meses', 'ganados', 'mejora_media',
                         'mejora_minima']].to_string())
    elif paso == 'medir':
        resultados = en_paralelo(datos.medir_etapa_a, pares.VARIABLES)
        publicada = datos.guardar('etapa-a-corregida', resultados, list(metodos.METODOS))
        print(publicada[publicada['pasa']].to_string())
    elif paso == 'control':
        # Con los parámetros por defecto, los 10 modelos y sin el día 0, la medición da la etapa A.
        nuevo = en_paralelo(datos.control_etapa_a, pares.VARIABLES)
        viejo = pd.read_csv(datos.RESULTADOS.parent / 'etapa-a' / 'pliegues.csv')
        viejo = viejo[viejo['variable'].isin(pares.VARIABLES)].rename(columns={'horizonte': 'dia'})
        u = viejo.merge(nuevo, on=['variable', 'dia', 'mes', 'metodo'], how='outer', suffixes=('_a', ''),
                        indicator=True)
        ambos = u[u['_merge'] == 'both']
        control = ambos.groupby('variable').apply(lambda g: pd.Series({
            'filas': len(g), 'solo_etapa_a': int((u[u['variable'] == g.name]['_merge'] == 'left_only').sum()),
            'solo_nueva': int((u[u['variable'] == g.name]['_merge'] == 'right_only').sum()),
            'max_dif_error': float((g['error_a'] - g['error']).abs().max()),
            'n_distintos': int((g['n_a'] != g['n']).sum())}), include_groups=False)
        control.to_csv(datos.RESULTADOS / 'control-etapa-a.csv')
        print(control.to_string())
    elif paso == 'probar':
        tareas = [(v, d, 'probada') for v in pares.VARIABLES for d in datos.DIAS]
        resultados = en_paralelo(datos.probar, sorted(tareas, key=lambda t: t[0] not in ('temperatura', 'viento')))
        publicada = datos.guardar('candidatos', resultados, list(candidatos.ORDEN))
        print(publicada[publicada['pasa']].to_string())
    elif paso == 'sensibilidad':
        eventos = [v for v in pares.VARIABLES if v not in ('temperatura', 'viento')]
        tareas = [(v, d, 'dia') for v in eventos for d in datos.DIAS]
        candidatos_dia = en_paralelo(datos.probar, tareas)
        # El mejor modelo solo ya viene con los métodos de la etapa A: no se repite.
        candidatos_dia = candidatos_dia[candidatos_dia['metodo'] != medicion.BASE]
        etapa_a_dia = en_paralelo(datos.sensibilidad, eventos)
        datos.guardar('sensibilidad-base-dia', pd.concat([etapa_a_dia, candidatos_dia], ignore_index=True),
                      list(candidatos.ORDEN))
    else:
        print(AYUDA)


if __name__ == '__main__':
    main(sys.argv[1:])
