"""Direcciones de las fuentes y del destino. Ninguna URL sale de este archivo."""

# Rayos: GLM de GOES-19, datos abiertos de NOAA en AWS. Sin key.
GLM_BUCKET = 'https://noaa-goes19.s3.amazonaws.com'
GLM_PRODUCTO = 'GLM-L2-LCFA'
# GLM de GOES-16, el GOES-East hasta el 06/04/2025. Solo para el estudio de la Fase 9.
GLM_BUCKET_GOES16 = 'https://noaa-goes16.s3.amazonaws.com'

# Pronóstico WRF del SMN, datos abiertos en AWS. Sin key.
WRF_BUCKET = 'https://smn-ar-wrf.s3.amazonaws.com'

# Pronósticos pasados y corridas enteras de Open-Meteo. Sin key; datos bajo CC BY 4.0.
OPEN_METEO_ANTERIORES = 'https://previous-runs-api.open-meteo.com/v1/forecast'
OPEN_METEO_CORRIDA = 'https://single-runs-api.open-meteo.com/v1/forecast'
OPEN_METEO_PRONOSTICO = 'https://api.open-meteo.com/v1/forecast'
OPEN_METEO_DATOS = 'https://api.open-meteo.com/data'
# Archivos de grilla de Open-Meteo en su bucket S3 público (datos abiertos en AWS), los mismos que
# lee el mapa del sitio. Sin key.
OPEN_METEO_S3 = 'https://openmeteo.s3.amazonaws.com'

# Observaciones. SMN: dato horario de sus estaciones (CC BY 2.5 AR). OGIMET: partes
# SYNOP. IEM: archivo de partes METAR (dominio público).
SMN_DATOS_ABIERTOS = 'https://ssl.smn.gob.ar/dpd/descarga_opendata.php'
OGIMET_SYNOP = 'https://www.ogimet.com/cgi-bin/getsynop'
IEM_METAR = 'https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py'
# Fase 9, demoras: hora de recepción de cada METAR en el Aviation Weather Center de NOAA
# (dominio público) e historial de corridas de los trabajos en GitHub.
AWC_METAR = 'https://aviationweather.gov/api/data/metar'
GITHUB_API = 'https://api.github.com'

# Destino: bucket R2 «tiempogl», que el sitio lee por su dominio propio.
R2_BUCKET = 'tiempogl'
# Archivo crudo de la Fase 8: bucket R2 privado, sin dominio público.
R2_BUCKET_CRUDO = 'tiempogl-crudo'
DESTINO_PUBLICO = 'https://datos-tiempo.guillermoleale.com'


def endpoint_r2(cuenta: str) -> str:
    """API S3 de R2. El ID de cuenta llega por el entorno, nunca está en el código."""
    return f'https://{cuenta}.r2.cloudflarestorage.com'
