"""Listados de buckets S3 públicos con la fecha de modificación de cada objeto.

`trabajos.red.listar` da clave y tamaño. Para medir demoras hace falta además la fecha
de modificación, que en los buckets del GLM y del WRF es la hora de llegada del archivo.
"""

from __future__ import annotations

import re
import urllib.parse
from datetime import datetime, timezone

from trabajos import red

_CONTENIDO = re.compile(r'<Contents>(.*?)</Contents>', re.S)


def fecha_s3(texto: str) -> datetime:
    """`2024-02-01T00:00:46.000Z` a datetime en UTC."""
    return datetime.strptime(texto[:19], '%Y-%m-%dT%H:%M:%S').replace(tzinfo=timezone.utc)


def leer_listado(xml: str) -> list[tuple[str, int, datetime]]:
    salida = []
    for bloque in _CONTENIDO.findall(xml):
        clave = re.search(r'<Key>([^<]*)</Key>', bloque)
        tam = re.search(r'<Size>(\d+)</Size>', bloque)
        fecha = re.search(r'<LastModified>([^<]*)</LastModified>', bloque)
        if clave and tam and fecha:
            salida.append((clave.group(1), int(tam.group(1)), fecha_s3(fecha.group(1))))
    return salida


def listar(bucket: str, prefijo: str) -> list[tuple[str, int, datetime]]:
    """Clave, tamaño y fecha de modificación de cada objeto bajo un prefijo, en orden."""
    objetos: list[tuple[str, int, datetime]] = []
    token: str | None = None
    while True:
        params = {'list-type': '2', 'prefix': prefijo}
        if token:
            params['continuation-token'] = token
        xml = red.pedir(f'{bucket}/?{urllib.parse.urlencode(params)}').decode()
        objetos += leer_listado(xml)
        siguiente = re.search(r'<NextContinuationToken>([^<]*)</NextContinuationToken>', xml)
        if '<IsTruncated>true</IsTruncated>' not in xml or not siguiente:
            return objetos
        token = siguiente.group(1)
