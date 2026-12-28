"""Fase 9, etapa A: las ventanas que el estudio arma con el pasado del GLM son las que publicó el
trabajo de rayos. Compara con las que guardó el archivador desde el 23/12/2026, recortadas a
100 km de las estaciones. Usa la red y las credenciales de R2: corre con `pytest -m red`."""

import json
from datetime import datetime, timezone

import pytest

from inmediato import glm, s3
from trabajos import archivo, crudo, fuentes, r2, rayos

UTC = timezone.utc

# Las dos ventanas con más rayos cerca de las estaciones en lo archivado hasta el 28/12/2026, y una
# de un día sin tormentas en la región.
VENTANAS = [
    datetime(2026, 12, 24, 5, 40, tzinfo=UTC),
    datetime(2026, 12, 26, 2, 0, tzinfo=UTC),
    datetime(2026, 12, 27, 15, 0, tzinfo=UTC),
]


@pytest.mark.red
@pytest.mark.parametrize('inicio', VENTANAS)
def test_ventana_armada_con_el_pasado_del_glm_es_la_publicada(inicio):
    cred = r2.Credenciales.del_entorno()
    guardada = json.loads(crudo.leer(cred, archivo.clave_rayos(inicio)))
    _, bucket = glm.satelite(inicio.date())
    prefijo = f'{fuentes.GLM_PRODUCTO}/{inicio:%Y}/{inicio.timetuple().tm_yday:03d}/{inicio:%H}/'
    objetos = [o for o in s3.listar(bucket, prefijo)
               if inicio <= rayos.inicio_de_archivo(o[0]) < inicio + rayos.PASO]
    datos = glm.armar_dia(inicio.date(), objetos)
    assert not datos['fallidos']
    assert len(datos['archivos']) == guardada['archivos']
    armada = [r for r in glm.ventana(datos, inicio) if archivo.cerca_de_estacion(r[0], r[1])]
    assert armada == guardada['rayos']
