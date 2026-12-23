# tiempogl-trabajos

Trabajos programados del [Mapa del tiempo](https://tiempo.guillermoleale.com) ([código del sitio](https://github.com/guillermoleale/tiempogl)).

El sitio es estático y no tiene backend. Estos trabajos corren en GitHub Actions, leen fuentes abiertas, arman archivos chicos y los publican en un bucket de Cloudflare R2. El sitio solo los lee desde `https://datos-tiempo.guillermoleale.com`.

## Trabajos

| Trabajo | Cada cuánto | Fuente | Qué publica |
|---|---|---|---|
| Rayos (`trabajos/rayos.py`) | 10 min | GLM de GOES-19, NOAA (`noaa-goes19`, `GLM-L2-LCFA`) | `rayos/AAAAMMDDTHHMMZ.json` por ventana de 10 min y el índice `rayos/ultimo.json` |

### Rayos

Cada ventana guarda los rayos («flashes») del GLM dentro de la región, tal como los da NOAA. No los agrupa, no los cuenta por celda y no los filtra por calidad. Cada rayo es `[latitud, longitud, segundos desde el inicio de la ventana, marca de calidad]`, con latitud y longitud a 4 decimales. El índice lista las ventanas de las últimas 3 horas, con la cantidad de archivos leídos de los 30 esperados y la cantidad de rayos.

Datos de NOAA, abiertos a través de NODD. NOAA pide atribución. Estos archivos son una selección por región: no son el dato original de NOAA.

## Reglas

- Ninguna URL de fuente fuera de `trabajos/fuentes.py`.
- Sin claves en el código. Las credenciales de R2 (`R2_CUENTA`, `R2_CLAVE_ID`, `R2_SECRETO`) están en los secretos del repositorio. La clave solo puede leer y escribir en el bucket `tiempogl`.
- No se generan ni se corrigen datos: se recortan y se ordenan.
- Horas en UTC.
- R2 borra solo lo viejo: `rayos/` a 1 día.

## Pruebas

```bash
pip install -r requirements.txt
python -m pytest            # sin red
python -m pytest -m red     # recuenta una ventana publicada desde los archivos del GLM
```

## Licencia

GPL-2.0-or-later, como el sitio.
