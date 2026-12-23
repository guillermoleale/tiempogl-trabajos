"""Recuenta los rayos de una ventana publicada desde los archivos originales del GLM.

Usa la red: corre con `pytest -m red`. Es la prueba del criterio de aceptación
de la Fase 7 para los rayos.
"""

import json

import pytest

from trabajos import fuentes, rayos, red


@pytest.mark.red
def test_ventana_publicada_coincide_con_los_archivos_del_glm():
    indice = json.loads(red.pedir(f'{fuentes.DESTINO_PUBLICO}/{rayos.CLAVE_INDICE}'))
    completas = [v for v in indice['ventanas'] if v['archivos'] == rayos.ARCHIVOS_POR_VENTANA]
    assert completas, 'no hay ventanas completas publicadas'
    elegida = rayos.de_iso(completas[-1]['inicio'])
    publicada = json.loads(red.pedir(f'{fuentes.DESTINO_PUBLICO}/{rayos.clave_ventana(elegida)}'))

    claves = rayos.archivos_de_ventana(elegida)
    contenidos = [red.pedir(f'{fuentes.GLM_BUCKET}/{c}') for c in claves]
    recalculada = rayos.armar_ventana(elegida, claves, contenidos)

    assert publicada['archivos'] == recalculada['archivos'] == len(claves)
    assert len(publicada['rayos']) == len(recalculada['rayos']) == completas[-1]['rayos']
    assert publicada['rayos'] == recalculada['rayos']
