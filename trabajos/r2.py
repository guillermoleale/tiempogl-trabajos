"""Escritura y lectura en el bucket R2 por su API S3, con firma AWS v4.

La firma se arma con la biblioteca estándar para no sumar dependencias. Las
credenciales llegan por el entorno (secretos de GitHub Actions), nunca están
en el código: R2_CUENTA, R2_CLAVE_ID y R2_SECRETO.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import urllib.error
import urllib.parse
from dataclasses import dataclass
from datetime import datetime, timezone

from . import fuentes, red


def _hmac(clave: bytes, texto: str) -> bytes:
    return hmac.new(clave, texto.encode(), hashlib.sha256).digest()


def firmar(metodo: str, url: str, cuerpo: bytes, encabezados: dict[str, str],
           clave_id: str, secreto: str, ahora: datetime,
           region: str = 'auto', servicio: str = 's3') -> dict[str, str]:
    """Devuelve los encabezados del pedido con la firma AWS v4 agregada."""
    partes = urllib.parse.urlsplit(url)
    fecha = ahora.astimezone(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    dia = fecha[:8]
    hash_cuerpo = hashlib.sha256(cuerpo).hexdigest()
    enc = {k.lower(): ' '.join(v.split()) for k, v in encabezados.items()}
    enc['host'] = partes.netloc
    enc['x-amz-date'] = fecha
    enc['x-amz-content-sha256'] = hash_cuerpo
    nombres = sorted(enc)
    firmados = ';'.join(nombres)
    consulta = '&'.join(
        f'{urllib.parse.quote(k, safe="-_.~")}={urllib.parse.quote(v, safe="-_.~")}'
        for k, v in sorted(urllib.parse.parse_qsl(partes.query, keep_blank_values=True))
    )
    canonico = '\n'.join([
        metodo,
        urllib.parse.quote(urllib.parse.unquote(partes.path) or '/', safe='/-_.~'),
        consulta,
        ''.join(f'{k}:{enc[k]}\n' for k in nombres),
        firmados,
        hash_cuerpo,
    ])
    alcance = f'{dia}/{region}/{servicio}/aws4_request'
    a_firmar = '\n'.join([
        'AWS4-HMAC-SHA256', fecha, alcance, hashlib.sha256(canonico.encode()).hexdigest(),
    ])
    clave = _hmac(('AWS4' + secreto).encode(), dia)
    for parte in (region, servicio, 'aws4_request'):
        clave = _hmac(clave, parte)
    firma = hmac.new(clave, a_firmar.encode(), hashlib.sha256).hexdigest()
    enc['authorization'] = (
        f'AWS4-HMAC-SHA256 Credential={clave_id}/{alcance}, '
        f'SignedHeaders={firmados}, Signature={firma}'
    )
    return enc


@dataclass(frozen=True)
class Credenciales:
    cuenta: str
    clave_id: str
    secreto: str

    @staticmethod
    def del_entorno() -> 'Credenciales':
        faltan = [n for n in ('R2_CUENTA', 'R2_CLAVE_ID', 'R2_SECRETO') if not os.environ.get(n)]
        if faltan:
            raise SystemExit(f'Faltan variables de entorno: {", ".join(faltan)}')
        return Credenciales(os.environ['R2_CUENTA'], os.environ['R2_CLAVE_ID'], os.environ['R2_SECRETO'])


def _url(cred: Credenciales, clave: str) -> str:
    return f'{fuentes.endpoint_r2(cred.cuenta)}/{fuentes.R2_BUCKET}/{urllib.parse.quote(clave)}'


def subir(cred: Credenciales, clave: str, cuerpo: bytes, tipo: str, cache: str) -> None:
    """Escribe un objeto en el bucket. `cache` es la cabecera Cache-Control con que se sirve."""
    url = _url(cred, clave)
    enc = firmar('PUT', url, cuerpo, {'Content-Type': tipo, 'Cache-Control': cache},
                 cred.clave_id, cred.secreto, datetime.now(timezone.utc))
    red.pedir(url, 'PUT', cuerpo, enc)


def leer(cred: Credenciales, clave: str) -> bytes | None:
    """Lee un objeto del bucket sin pasar por el caché del dominio público. None si no existe."""
    url = _url(cred, clave)
    enc = firmar('GET', url, b'', {}, cred.clave_id, cred.secreto, datetime.now(timezone.utc))
    try:
        return red.pedir(url, 'GET', None, enc)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise
