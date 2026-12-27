"""Pedidos HTTP con reintentos, listados de buckets S3 públicos y lectura por rangos."""

from __future__ import annotations

import io
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from email.message import Message

ESPERA_S = 30
REINTENTOS = 3
AGENTE = 'tiempogl-trabajos (+https://github.com/guillermoleale/tiempogl-trabajos)'


def _pedir(url: str, metodo: str, cuerpo: bytes | None, encabezados: dict[str, str] | None,
           espera_s: float, reintentos: int) -> tuple[bytes, Message]:
    enc = {'User-Agent': AGENTE, **(encabezados or {})}
    ultimo: Exception | None = None
    for intento in range(reintentos):
        try:
            req = urllib.request.Request(url, data=cuerpo, method=metodo, headers=enc)
            with urllib.request.urlopen(req, timeout=espera_s) as r:
                return r.read(), r.headers
        except urllib.error.HTTPError as e:
            if e.code < 500:
                raise
            ultimo = e
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            ultimo = e
        time.sleep(2 ** intento)
    assert ultimo is not None
    raise ultimo


def pedir(url: str, metodo: str = 'GET', cuerpo: bytes | None = None,
          encabezados: dict[str, str] | None = None, espera_s: float = ESPERA_S,
          reintentos: int = REINTENTOS) -> bytes:
    """Hace el pedido y devuelve el cuerpo. Reintenta ante errores de red y 5xx."""
    return _pedir(url, metodo, cuerpo, encabezados, espera_s, reintentos)[0]


def largo(url: str, espera_s: float = ESPERA_S) -> int:
    """Tamaño en bytes de un archivo remoto, por la cabecera Content-Length de un pedido HEAD."""
    _, cabeceras = _pedir(url, 'HEAD', None, None, espera_s, REINTENTOS)
    return int(cabeceras['Content-Length'])


def listar(bucket: str, prefijo: str) -> list[tuple[str, int]]:
    """Claves y tamaños bajo un prefijo de un bucket S3 público, en orden."""
    claves: list[tuple[str, int]] = []
    token: str | None = None
    while True:
        params = {'list-type': '2', 'prefix': prefijo}
        if token:
            params['continuation-token'] = token
        xml = pedir(f'{bucket}/?{urllib.parse.urlencode(params)}').decode()
        for bloque in re.findall(r'<Contents>(.*?)</Contents>', xml, re.S):
            clave = re.search(r'<Key>([^<]*)</Key>', bloque)
            tam = re.search(r'<Size>(\d+)</Size>', bloque)
            if clave and tam:
                claves.append((clave.group(1), int(tam.group(1))))
        siguiente = re.search(r'<NextContinuationToken>([^<]*)</NextContinuationToken>', xml)
        if '<IsTruncated>true</IsTruncated>' not in xml or not siguiente:
            return claves
        token = siguiente.group(1)


def prefijos(bucket: str, prefijo: str) -> list[str]:
    """Subcarpetas inmediatas de un prefijo, en orden."""
    params = {'list-type': '2', 'prefix': prefijo, 'delimiter': '/'}
    xml = pedir(f'{bucket}/?{urllib.parse.urlencode(params)}').decode()
    return [p for p in re.findall(r'<Prefix>([^<]+)</Prefix>', xml) if p != prefijo]


class ArchivoRemoto(io.RawIOBase):
    """Archivo de solo lectura sobre HTTP: pide por rangos solo los bloques que se leen.

    h5py lo abre como un archivo común. Sirve para leer una variable de un NetCDF
    grande sin bajarlo entero.
    """

    BLOQUE = 512 * 1024

    def __init__(self, url: str, largo: int):
        super().__init__()
        self.url = url
        self.largo = largo
        self.pos = 0
        self.bloques: dict[int, bytes] = {}
        self.bajados = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, desplazamiento: int, desde: int = io.SEEK_SET) -> int:
        if desde == io.SEEK_SET:
            self.pos = desplazamiento
        elif desde == io.SEEK_CUR:
            self.pos += desplazamiento
        else:
            self.pos = self.largo + desplazamiento
        return self.pos

    def _bloque(self, n: int) -> bytes:
        if n not in self.bloques:
            ini = n * self.BLOQUE
            fin = min(ini + self.BLOQUE, self.largo) - 1
            datos = pedir(self.url, encabezados={'Range': f'bytes={ini}-{fin}'})
            self.bloques[n] = datos
            self.bajados += len(datos)
        return self.bloques[n]

    def readinto(self, destino) -> int:  # type: ignore[override]
        fin = min(self.pos + len(destino), self.largo)
        salida = bytearray()
        p = self.pos
        while p < fin:
            n = p // self.BLOQUE
            bloque = self._bloque(n)
            desde = p - n * self.BLOQUE
            parte = bloque[desde:desde + (fin - p)]
            salida += parte
            p += len(parte)
        destino[:len(salida)] = salida
        self.pos = p
        return len(salida)
