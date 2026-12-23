# tiempogl-trabajos

Trabajos programados del [Mapa del tiempo](https://tiempo.guillermoleale.com) ([código del sitio](https://github.com/guillermoleale/tiempogl)).

El sitio es estático y no tiene backend. Estos trabajos corren en GitHub Actions, leen fuentes abiertas, arman archivos chicos y los publican en un bucket de Cloudflare R2. El sitio solo los lee desde `https://datos-tiempo.guillermoleale.com`.

## Trabajos

| Trabajo | Cada cuánto | Fuente | Qué publica |
|---|---|---|---|
| Rayos (`trabajos/rayos.py`) | 10 min | GLM de GOES-19, NOAA (`noaa-goes19`, `GLM-L2-LCFA`) | `rayos/AAAAMMDDTHHMMZ.json` por ventana de 10 min y el índice `rayos/ultimo.json` |
| WRF (`trabajos/wrf.py`) | media hora, de 2 a 5 h después de cada corrida | WRF determinístico 4 km del SMN (`smn-ar-wrf`) | `wrf/AAAA/MM/DD/HHMMZ/AAAA-MM-DDTHHMM/{variable}.gz` por hora y variable, y el índice `wrf/ultimo.json` |

### Rayos

Cada ventana guarda los rayos («flashes») del GLM dentro de la región, tal como los da NOAA. No los agrupa, no los cuenta por celda y no los filtra por calidad. Cada rayo es `[latitud, longitud, segundos desde el inicio de la ventana, marca de calidad]`, con latitud y longitud a 4 decimales. El índice lista las ventanas de las últimas 3 horas, con la cantidad de archivos leídos de los 30 esperados y la cantidad de rayos.

Datos de NOAA, abiertos a través de NODD. NOAA pide atribución. Estos archivos son una selección por región: no son el dato original de NOAA.

### WRF del SMN

Publica la última corrida completa (las 73 salidas horarias) del WRF determinístico de 4 km: la lluvia de la hora previa (`PP`) como `precipitation` y la temperatura a 2 m (`T2`, calibrada por el SMN con su método RAFK) como `temperature_2m`, de la hora 1 a la 72. La hora 0 no va: su `PP` es 0 en todo el dominio.

Cada archivo trae la grilla original del SMN, sin reproyectar, interpolar ni promediar: Lambert conforme, 999 × 1249 celdas de 4 km. Cada valor se redondea a centésimas y se guarda como entero de 16 bits. El formato está descrito al comienzo de `trabajos/wrf.py`.

Datos del Servicio Meteorológico Nacional, bajo licencia CC BY 2.5 AR. Estos archivos son una copia reempaquetada: no son el dato original del SMN.

## Reglas

- Ninguna URL de fuente fuera de `trabajos/fuentes.py`.
- Sin claves en el código. Las credenciales de R2 (`R2_CUENTA`, `R2_CLAVE_ID`, `R2_SECRETO`) están en los secretos del repositorio. La clave solo puede leer y escribir en el bucket `tiempogl`.
- No se generan ni se corrigen datos: se recortan y se ordenan.
- Horas en UTC.
- R2 borra solo lo viejo: `rayos/` a 1 día y `wrf/` a 3 días.

## Pruebas

```bash
pip install -r requirements.txt
python -m pytest            # sin red
python -m pytest -m red     # compara lo publicado con los archivos del GLM y del SMN
```

## Licencia

GPL-2.0-or-later, como el sitio.
