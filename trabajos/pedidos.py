"""Pedidos a las fuentes de observaciones y la forma de guardarlos en lo crudo.

Los usan el archivador diario y la bajada del pasado.
"""

from __future__ import annotations

import json
import urllib.parse
from dataclasses import dataclass
from datetime import date, datetime

from . import fuentes
from .estaciones import ESTACIONES

ESTACIONES_IEM = tuple(e.oaci for e in ESTACIONES)


@dataclass(frozen=True)
class Pedido:
    fuente: str
    clave: str
    url: str
    costo: float = 0.0


def url_smn(dia: date) -> str:
    return f'{fuentes.SMN_DATOS_ABIERTOS}?file=observaciones/datohorario{dia:%Y%m%d}.txt'


def clave_smn(dia: date) -> str:
    return f'smn/datohorario/{dia:%Y}/datohorario{dia:%Y%m%d}.txt.gz'


def url_ogimet(omm: int, desde: datetime, hasta: datetime) -> str:
    return f'{fuentes.OGIMET_SYNOP}?block={omm}&begin={desde:%Y%m%d%H%M}&end={hasta:%Y%m%d%H%M}'


def url_iem(estaciones: tuple[str, ...], desde: date, hasta_exclusive: date) -> str:
    params: list[tuple[str, str]] = [('station', e) for e in estaciones]
    params += [
        ('data', 'metar'),
        ('year1', str(desde.year)), ('month1', str(desde.month)), ('day1', str(desde.day)),
        ('year2', str(hasta_exclusive.year)), ('month2', str(hasta_exclusive.month)),
        ('day2', str(hasta_exclusive.day)),
        ('tz', 'Etc/UTC'), ('format', 'onlycomma'), ('latlon', 'no'), ('missing', 'M'),
        ('trace', 'T'), ('direct', 'no'), ('report_type', '3'), ('report_type', '4'),
    ]
    return f'{fuentes.IEM_METAR}?{urllib.parse.urlencode(params)}'


def respuesta_valida(fuente: str, cuerpo: bytes) -> bool:
    """Descarta páginas de error que llegan con 200. Lo demás se guarda tal como vino."""
    if fuente == 'open-meteo':
        try:
            return 'hourly' in json.loads(cuerpo)
        except ValueError:
            return False
    if fuente == 'iem':
        return cuerpo.startswith(b'station,valid,metar')
    if fuente == 'ogimet':
        texto = cuerpo[:2000].lower()
        return b'<html' not in texto and b'sorry' not in texto
    return True
