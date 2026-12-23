"""Archivo crudo de la Fase 8, en el bucket R2 privado `tiempogl-crudo`.

Cada objeto es la respuesta de una fuente tal como vino, comprimida con gzip.
Sus metadatos guardan la URL pedida y la hora de bajada en UTC. Lo crudo no se
reescribe nunca: si la clave ya existe, no se vuelve a subir. Los pares y los
resultados se regeneran desde acá.
"""

from __future__ import annotations

import gzip
from datetime import datetime, timezone

from . import fuentes, r2

TIPO = 'application/gzip'
CACHE = 'private, no-store'


def comprimir(cuerpo: bytes) -> bytes:
    """gzip sin fecha de modificación: los mismos bytes dan el mismo archivo."""
    return gzip.compress(cuerpo, compresslevel=9, mtime=0)


def metadatos(url: str, bajado: datetime) -> dict[str, str]:
    return {
        'fuente': url.encode('ascii', 'backslashreplace').decode('ascii'),
        'bajado': bajado.astimezone(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
    }


def guardar(cred: r2.Credenciales, clave: str, cuerpo: bytes, url: str, bajado: datetime) -> None:
    """Sube la respuesta tal como vino. La clave termina en `.gz`."""
    if not clave.endswith('.gz'):
        raise ValueError(f'La clave de lo crudo termina en .gz: {clave}')
    r2.subir(cred, clave, comprimir(cuerpo), TIPO, CACHE, bucket=fuentes.R2_BUCKET_CRUDO,
             metadatos=metadatos(url, bajado))


def existentes(cred: r2.Credenciales, prefijo: str) -> set[str]:
    return set(r2.listar(cred, prefijo, bucket=fuentes.R2_BUCKET_CRUDO))


def leer(cred: r2.Credenciales, clave: str) -> bytes | None:
    """La respuesta original, ya descomprimida. None si no existe."""
    datos = r2.leer(cred, clave, bucket=fuentes.R2_BUCKET_CRUDO)
    return None if datos is None else gzip.decompress(datos)
