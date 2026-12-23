"""Compara las horas publicadas del WRF con los archivos originales del SMN, celda por celda.

Usa la red: corre con `pytest -m red`. Es la prueba del criterio de aceptación
de la Fase 7 para el WRF.
"""

import json
from datetime import timedelta

import h5py
import numpy as np
import pytest

from trabajos import fuentes, red, wrf


@pytest.mark.red
@pytest.mark.parametrize('posicion', [0, 35, -1])
def test_hora_publicada_coincide_con_el_archivo_del_smn(posicion):
    indice = json.loads(red.pedir(f'{fuentes.DESTINO_PUBLICO}/{wrf.CLAVE_INDICE}'))
    corrida = wrf.de_iso(indice['corrida'])
    validez = wrf.de_iso(indice['horas'][posicion])
    hora = int((validez - corrida) / timedelta(hours=1))

    salidas = wrf.salidas_de_listado(red.listar(fuentes.WRF_BUCKET, wrf.prefijo_corrida(corrida)), corrida)
    with h5py.File(red.ArchivoRemoto(f'{fuentes.WRF_BUCKET}/{salidas[hora][0]}', salidas[hora][1]), 'r') as f:
        rejilla = wrf.leer_rejilla(f)
        originales = wrf.leer_variables(f, rejilla)

    for variable in indice['variables']:
        clave = wrf.clave_archivo(corrida, validez, variable)
        cabecera, publicados = wrf.leer_archivo(red.pedir(f'{fuentes.DESTINO_PUBLICO}/{clave}'))
        original = originales[variable]
        assert cabecera['corrida'] == indice['corrida'] and cabecera['validez'] == indice['horas'][posicion]
        assert (cabecera['nx'], cabecera['ny']) == (rejilla.nx, rejilla.ny)
        assert cabecera['fueraDeRango'] == 0
        # Las mismas celdas sin dato, y en las demás, el mismo valor redondeado a centésimas.
        assert np.array_equal(np.isnan(publicados), np.isnan(original))
        validos = ~np.isnan(original)
        assert np.max(np.abs(publicados[validos] - original[validos])) <= wrf.ESCALA / 2 + 1e-6
        # Rosario, celda [679, 600]: la del sitio y la del SMN son la misma.
        assert abs(publicados[679, 600] - original[679, 600]) <= wrf.ESCALA / 2 + 1e-6
