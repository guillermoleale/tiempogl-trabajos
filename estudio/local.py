"""Copia local de lo crudo, para el estudio. Baja solo lo que falta.

La carpeta se elige con la variable de entorno CRUDO_LOCAL; si no está, se usa
~/.cache/tiempogl-crudo. Los archivos quedan comprimidos, como en el bucket.
"""

from __future__ import annotations

import gzip
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from trabajos import fuentes, r2

PREFIJOS = ('open-meteo/anteriores/', 'smn/', 'ogimet/', 'iem/')


def carpeta() -> Path:
    return Path(os.environ.get('CRUDO_LOCAL', Path.home() / '.cache' / 'tiempogl-crudo'))


def sincronizar(prefijos: tuple[str, ...] = PREFIJOS) -> int:
    """Baja del bucket las claves que faltan en la copia local. Devuelve cuántas bajó."""
    cred = r2.Credenciales.del_entorno()
    base = carpeta()
    faltan = [c for p in prefijos for c in r2.listar(cred, p, bucket=fuentes.R2_BUCKET_CRUDO)
              if not (base / c).exists()]

    def bajar(clave: str) -> None:
        datos = r2.leer(cred, clave, bucket=fuentes.R2_BUCKET_CRUDO)
        if datos is None:
            return
        destino = base / clave
        destino.parent.mkdir(parents=True, exist_ok=True)
        temporal = destino.with_suffix(destino.suffix + '.parcial')
        temporal.write_bytes(datos)
        temporal.rename(destino)

    with ThreadPoolExecutor(max_workers=8) as hilos:
        list(hilos.map(bajar, faltan))
    return len(faltan)


def leer(ruta: Path) -> bytes:
    return gzip.decompress(ruta.read_bytes())


def archivos(prefijo: str) -> list[Path]:
    raiz = carpeta() / prefijo
    return sorted(raiz.rglob('*.gz')) if raiz.exists() else []
