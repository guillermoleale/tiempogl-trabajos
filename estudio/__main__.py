"""Etapa A de la Fase 8, de punta a punta.

    python -m estudio bajar      # copia local de lo crudo (pide las credenciales de R2)
    python -m estudio pares      # arma los pares en Parquet
    python -m estudio evaluar    # pliegues, compuerta y error de cada modelo, en CSV
    python -m estudio informe    # tablas en Markdown para el informe
    python -m estudio controles  # controles de los datos que cita el informe
    python -m estudio ajustar    # ajuste semanal del modelo propio (etapa C; pide las credenciales de R2)

Los pares quedan en la copia local (`pares/`). Los resultados, en `resultados/etapa-a/`.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from . import ajuste, controles, evaluar, informe, local, pares

RESULTADOS = Path(__file__).resolve().parent.parent / 'resultados' / 'etapa-a'
DIRECTA = 'lluvia6_directa'


def carpeta_pares() -> Path:
    return local.carpeta() / 'pares'


def correr_evaluacion() -> None:
    RESULTADOS.mkdir(parents=True, exist_ok=True)
    todos, por_modelo, por_hora = [], [], []
    for variable in pares.VARIABLES:
        tabla = pd.read_parquet(carpeta_pares() / f'{variable}.parquet')
        for horizonte in range(1, 8):
            parte = tabla[tabla['horizonte'] == horizonte]
            todos.append(evaluar.evaluar(parte, variable, horizonte))
            if variable == 'lluvia6':
                # La misma lluvia sin las ventanas de las 12 UTC que valen 0 por no traer el grupo de 6 h.
                directa = evaluar.evaluar(parte[parte['origen'] != 'sin_grupo'], variable, horizonte)
                todos.append(directa.assign(variable=DIRECTA))
            if variable in evaluar.CONTINUAS or variable == 'lluvia6':
                por_modelo.append(evaluar.errores_por_modelo(parte, variable, horizonte))
                por_hora.append(evaluar.errores_por_modelo(parte, variable, horizonte, por_hora=True))
            print(f'{variable} día {horizonte}: listo', flush=True)
    resultados = pd.concat(todos, ignore_index=True)
    resultados.to_csv(RESULTADOS / 'pliegues.csv', index=False, float_format='%.8g')
    evaluar.compuerta(resultados).to_csv(RESULTADOS / 'compuerta.csv', index=False, float_format='%.4g')
    pd.concat(por_modelo, ignore_index=True).to_csv(RESULTADOS / 'modelos.csv', index=False, float_format='%.4g')
    pd.concat(por_hora, ignore_index=True).to_csv(RESULTADOS / 'modelos-por-hora.csv', index=False,
                                                  float_format='%.4g')


def main(argumentos: list[str]) -> None:
    paso = argumentos[0] if argumentos else ''
    if paso == 'bajar':
        print(f'{local.sincronizar()} archivos bajados a {local.carpeta()}')
    elif paso == 'pares':
        for variable, filas in pares.armar_todo(carpeta_pares()).items():
            print(f'{variable}: {filas} filas')
    elif paso == 'evaluar':
        correr_evaluacion()
    elif paso == 'informe':
        print(informe.escribir(RESULTADOS))
    elif paso == 'controles':
        print(controles.escribir(RESULTADOS))
    elif paso == 'ajustar':
        ajuste.correr()
    else:
        print(__doc__)


if __name__ == '__main__':
    main(sys.argv[1:])
