"""Direcciones de las fuentes y del destino. Ninguna URL sale de este archivo."""

# Rayos: GLM de GOES-19, datos abiertos de NOAA en AWS. Sin key.
GLM_BUCKET = 'https://noaa-goes19.s3.amazonaws.com'
GLM_PRODUCTO = 'GLM-L2-LCFA'

# Pronóstico WRF del SMN, datos abiertos en AWS. Sin key.
WRF_BUCKET = 'https://smn-ar-wrf.s3.amazonaws.com'

# Destino: bucket R2 «tiempogl», que el sitio lee por su dominio propio.
R2_BUCKET = 'tiempogl'
DESTINO_PUBLICO = 'https://datos-tiempo.guillermoleale.com'


def endpoint_r2(cuenta: str) -> str:
    """API S3 de R2. El ID de cuenta llega por el entorno, nunca está en el código."""
    return f'https://{cuenta}.r2.cloudflarestorage.com'
