"""Estaciones de la región de Rosario que se usan en la Fase 8.

Nombre, número OMM, código OACI, posición y altura salen de la lista de
estaciones del SMN (`observaciones/estaciones_smn.txt` de sus datos abiertos),
leída el 23/12/2026. Ahí la posición está en grados y minutos.

`metar_completo` marca las estaciones con partes METAR las 24 horas en el
archivo del IEM (contados en 2025): solo esas sirven para ráfagas y tormentas.
"""

from __future__ import annotations

from dataclasses import dataclass


def grados(g: int, m: int) -> float:
    """Grados y minutos a grados decimales. El signo lo da `g`."""
    return g - m / 60 if g < 0 else g + m / 60


@dataclass(frozen=True)
class Estacion:
    oaci: str
    omm: int
    nombre: str
    lat: float
    lon: float
    altura_m: int
    metar_completo: bool


ESTACIONES: tuple[Estacion, ...] = (
    Estacion('SAAR', 87480, 'ROSARIO AERO', grados(-32, 54), grados(-60, 46), 25, True),
    Estacion('SAAV', 87371, 'SAUCE VIEJO AERO', grados(-31, 42), grados(-60, 48), 18, True),
    Estacion('SAAP', 87374, 'PARANA AERO', grados(-31, 47), grados(-60, 29), 78, False),
    Estacion('SAFV', 87468, 'VENADO TUERTO AERO', grados(-33, 40), grados(-61, 57), 112, False),
    Estacion('SAOM', 87467, 'MARCOS JUAREZ AERO', grados(-32, 40), grados(-62, 9), 114, False),
    Estacion('SAAJ', 87548, 'JUNIN AERO', grados(-34, 33), grados(-60, 55), 81, False),
    Estacion('SAAG', 87497, 'GUALEGUAYCHU AERO', grados(-33, 0), grados(-58, 36), 23, False),
)

POR_OACI = {e.oaci: e for e in ESTACIONES}
POR_NOMBRE_SMN = {e.nombre: e for e in ESTACIONES}
