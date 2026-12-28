# tiempogl-trabajos

Trabajos programados del [Mapa del tiempo](https://tiempo.guillermoleale.com) ([código del sitio](https://github.com/guillermoleale/tiempogl)).

El sitio es estático y no tiene backend. Estos trabajos corren en GitHub Actions, leen fuentes abiertas, arman archivos chicos y los publican en un bucket de Cloudflare R2. El sitio solo los lee desde `https://datos-tiempo.guillermoleale.com`.

Desde la Fase 8, otros trabajos guardan datos de pronósticos y observaciones en un segundo bucket, `tiempogl-crudo`, privado y sin dominio público, para medir cuánto acierta cada modelo.

## Trabajos

| Trabajo | Cada cuánto | Fuente | Qué publica |
|---|---|---|---|
| Rayos (`trabajos/rayos.py`) | 10 min | GLM de GOES-19, NOAA (`noaa-goes19`, `GLM-L2-LCFA`) | `rayos/AAAAMMDDTHHMMZ.json` por ventana de 10 min y el índice `rayos/ultimo.json` |
| WRF (`trabajos/wrf.py`) | media hora, de 2 a 5 h después de cada corrida | WRF determinístico 4 km del SMN (`smn-ar-wrf`) | `wrf/AAAA/MM/DD/HHMMZ/AAAA-MM-DDTHHMM/{variable}.gz` por hora y variable, y el índice `wrf/ultimo.json` |
| Archivo crudo (`trabajos/archivo.py`) | 6 h | Rayos publicados, SMN, OGIMET, IEM y Open-Meteo | En `tiempogl-crudo`: rayos a menos de 100 km de las estaciones, observaciones de cada día, la corrida de GFS de las 00 UTC y la probabilidad de lluvia de ECMWF |
| Bajada del pasado (`trabajos/pasado.py`) | a mano; terminó el 24/12/2026 | Open-Meteo (pronósticos pasados), SMN, OGIMET e IEM | En `tiempogl-crudo`: pronósticos de 1 a 7 días y observaciones desde el 01/02/2024 |
| Verificación en Rosario (`trabajos/verificacion.py`) | 2 veces por día, después del archivador | Open-Meteo (pronósticos pasados) y el dato horario del SMN guardado en `tiempogl-crudo` | `verificacion/rosario.json`: error de la temperatura de los modelos del panel en Rosario Aero |
| Modelo propio (`trabajos/propio.py publicar`) | 6 h | Open-Meteo (pronóstico de 9 modelos y `meta.json` de cada uno) y el último ajuste | `propio/rosario.json`: viento a 10 m del modelo propio en Rosario Aero, con sus entradas |
| Modelo propio en el mapa (`trabajos/propio_mapa.py`) | 6 h, después del anterior | Archivos de grilla de Open-Meteo en S3 (9 modelos) y el último ajuste | `propio/mapa/AAAA/MM/DD/HHMMZ/AAAA-MM-DDTHHMM/wind_speed_10m.gz` por hora y el índice `propio/mapa/ultimo.json` |
| Ajuste del modelo propio (`trabajos/propio.py bajar` y `estudio/ajuste.py`) | los lunes | Open-Meteo (pronósticos pasados) y el dato horario del SMN guardado en `tiempogl-crudo` | En `tiempogl-crudo`: el viento pasado de los días nuevos y el ajuste de la semana |

### Rayos

Cada ventana guarda los rayos («flashes») del GLM dentro de la región, tal como los da NOAA. No los agrupa, no los cuenta por celda y no los filtra por calidad. Cada rayo es `[latitud, longitud, segundos desde el inicio de la ventana, marca de calidad]`, con latitud y longitud a 4 decimales. El índice lista las ventanas de las últimas 3 horas, con la cantidad de archivos leídos de los 30 esperados y la cantidad de rayos.

Datos de NOAA, abiertos a través de NODD. NOAA pide atribución. Estos archivos son una selección por región: no son el dato original de NOAA.

### WRF del SMN

Publica la última corrida completa (las 73 salidas horarias) del WRF determinístico de 4 km: la lluvia de la hora previa (`PP`) como `precipitation` y la temperatura a 2 m (`T2`, calibrada por el SMN con su método RAFK) como `temperature_2m`, de la hora 1 a la 72. La hora 0 no va: su `PP` es 0 en todo el dominio.

Cada archivo trae la grilla original del SMN, sin reproyectar, interpolar ni promediar: Lambert conforme, 999 × 1249 celdas de 4 km. Cada valor se redondea a centésimas y se guarda como entero de 16 bits. El formato está descrito al comienzo de `trabajos/wrf.py`.

Datos del Servicio Meteorológico Nacional, bajo licencia CC BY 2.5 AR. Estos archivos son una copia reempaquetada: no son el dato original del SMN.

### Verificación en Rosario (Fase 8, etapa B)

Mide la temperatura que pronosticaban los modelos del panel del sitio (ECMWF IFS, GFS e ICON, con los nombres de la API que usa el panel: `ecmwf_ifs`, `ncep_gfs013` y `dwd_icon`) contra la observada en la estación Rosario Aero (SAAR) del SMN. Por modelo y día de anticipación (1 a 7) publica el error medio absoluto, el sesgo (pronóstico menos observado) y la cantidad de casos, en los últimos 30 y 90 días cerrados. Día N es lo que el modelo daba 24·N horas antes de la hora válida (`temperature_2m_previous_dayN`). Cada caso es una hora con observación y pronóstico. No genera ni corrige pronósticos.

- Los pronósticos se piden a la API de pronósticos pasados, en la celda más cercana a la estación y sin corregir por altura, y se guardan en `tiempogl-crudo` como `open-meteo/verificacion/{modelo}/SAAR/{desde}_{hasta}.json.gz`. Cada corrida pide solo los días que faltan: unas pocas llamadas por día.
- La temperatura observada es la del dato horario del SMN que guarda el archivador. La ventana termina en el último día UTC cerrado que ya tiene ese dato.
- `tests/test_verificacion_publicada.py` recalcula un valor publicado desde las fuentes, sin el código del trabajo: corre con `pytest -m red` y necesita `requirements-estudio.txt`.

Datos: Open-Meteo (CC BY 4.0) y SMN (CC BY 2.5 AR). El error es un cálculo de este proyecto, no un dato de las fuentes.

### Modelo propio (Fase 8, etapa C)

Un modelo más para el viento a 10 m en Rosario Aero (SAAR), armado con los pronósticos de 9 modelos globales. Es experimental y es un cálculo de este proyecto, no un dato de las fuentes: el sitio lo muestra en una columna aparte, al lado de los modelos de las fuentes, y nunca en su lugar.

- **Entradas:** `ecmwf_ifs025`, `ecmwf_ifs`, `ecmwf_aifs025_single`, `gfs_global`, `icon_global`, `gem_global`, `jma_gsm`, `meteofrance_arpege_world` y `cma_grapes_global`, de Open-Meteo, en la celda más cercana a la estación y sin corregir por altura. UKMO no entra: su licencia (CC BY-SA 4.0) pasaría al resultado.
- **Método de cada día, desde el 28/12/2026:** el más simple que pasa la compuerta de cuatro. Uno es el de la etapa A: regresión con una constante y pesos no negativos en los días 1 a 3, promedio simple en los días 4 a 7. Los otros tres son los del relevamiento (`docs/relevamiento-modelos.md` del sitio): `sesgo_hora` (promedio con el sesgo de cada modelo por hora UTC restado), `ocf` (lo mismo, con pesos 1/EMA² por hora y decaimiento de 5 % por día) y `regresion_hora` (la regresión con una constante por hora). Se ajustan con los últimos 90 días de Rosario Aero, con los modelos que tienen dato en al menos el 90 % de esas filas. Cada día se guarda como una constante y un peso por modelo para cada hora UTC (`estudio/coeficientes.py`). Si la cuenta da negativo, el viento vale 0.
- **Compuerta:** se mide como se publica, en Rosario Aero sola y en los dos bordes de cada día: el comienzo, con los pronósticos del día N − 1 (el día 1, con el día 0), y el final, con los del día N. Un método pasa si los dos bordes tienen los mismos meses cerrados y le gana al mejor modelo solo en todos, en los dos. Hasta el 28/12/2026 se medía con las 7 estaciones juntas y solo con el día N.
- **Ajuste semanal, los lunes:** `python -m trabajos.propio bajar` suma a `tiempogl-crudo` el viento pasado de los días nuevos (unas 63 llamadas a Open-Meteo por semana) y el día 0 de Rosario Aero (una llamada más). `python -m estudio ajustar` arma los pares, vuelve a pasar la compuerta con los meses cerrados y rehace los coeficientes. Un día en el que ningún método le gana al mejor modelo solo en todos los meses deja de publicarse. Cada ajuste queda guardado.
- **Publicación, cada 6 h:** `python -m trabajos.propio publicar` lee en `meta.json` la última corrida de cada modelo y hasta dónde llega (`data_end_time` menos un paso), pide la serie a la API (una llamada) y publica `propio/rosario.json`. Cada modelo entra solo con su última corrida: pasado su fin, la API completa con corridas anteriores, y eso no se usa. Si falta una entrada en una hora, esa hora queda sin valor. El día de anticipación de cada hora es ⌈(hora − corrida más vieja de las entradas) / 24 h⌉, al menos 1; pasado el día 7 no hay valor. Si el último ajuste tiene más de 15 días, no se publican valores.
- **Hasta dónde llega:** después de las corridas de las 06 y las 18 UTC, ICON termina a +120 h y JMA a +132 h, y el modelo propio llega a unos 5 días. Después de las de las 00 y las 12 UTC llega más lejos.
- **Qué trae el archivo:** cada hora lleva su día de anticipación, el valor y, de cada modelo de entrada, su corrida y su valor. Además trae el ajuste (método, modelos, constante y pesos de cada hora UTC en cada día, período de entrenamiento, fecha del ajuste, resultado de la compuerta contra el mejor modelo solo en cada borde y el de cada método probado) y la corrida de cada modelo.
- **Aceptación:** `tests/test_ajuste.py::test_un_dia_que_deja_de_pasar_la_compuerta_no_se_publica` arma un ajuste en el que un día no pasa la compuerta y comprueba que la publicación no tiene valores en ese día.

Los nombres de `meta.json` de cada modelo se revisaron el 24/12/2026 contra la API de corridas sueltas: el viento de `gfs_global` es el de `ncep_gfs013`, `dwd_icon` redirige a `dwd_icon_global_native` y la de GEM vigente es `cmc_gem_gdps_15km` (`cmc_gem_gdps` quedó en mayo de 2026). Una `meta.json` cuya corrida tiene más de 4 pasos de actualización deja a ese modelo sin dato.

Datos: Open-Meteo (CC BY 4.0) y SMN (CC BY 2.5 AR).

### Modelo propio en el mapa (Fase 8, etapa D)

El mismo modelo propio, sobre una grilla de 0,1° que cubre las 7 estaciones con unos 25 km de margen (35 × 43 celdas, con el centro de una en Rosario Aero). Es experimental y es un cálculo de este proyecto: el sitio lo muestra como un modelo más del mapa, rotulado, solo para el viento, y nunca en lugar de las fuentes.

- **Qué días:** los que pasan dos compuertas. La de Rosario Aero es la del panel. La de traslado la suma el ajuste de los lunes: la constante y los pesos de Rosario Aero de cada mes, con el método del día, aplicados en las otras 6 estaciones, tienen que ganarle al mejor modelo solo de esas estaciones en todos los meses cerrados. Se mide como antes, con los pronósticos del día N. Con el control del 28/12/2026 (meses hasta noviembre) pasan los días 4, 5 y 7; el día 6 (`regresion_hora`) gana 29 de 30 meses.
- **Qué horas:** las 00, 06, 12 y 18 UTC, las únicas que tienen los 9 modelos. Las demás no se calculan: no hay interpolación en el tiempo. El día de anticipación se cuenta como en el panel, desde la corrida más vieja de las entradas.
- **Entradas:** los archivos de grilla que Open-Meteo publica en S3 (`data_spatial`), los mismos que lee el mapa del sitio, en la última corrida terminada de cada modelo. No pide nada a la API. Lee por rangos solo el rectángulo de la zona: de 4 a 9 pedidos por archivo. La grilla de ICON sale de `coordinates.om` (18 MB, un pedido por corrida del trabajo).
- **Cuenta:** en cada celda, la celda más cercana de cada modelo, sin interpolar ni mezclar celdas; la velocidad de cada modelo sale de u y v (GEM la trae hecha); después, constante + Σ peso·modelo en km/h, con los de la hora UTC, como en el panel, y 0 si da negativo. Se guarda en m/s, la unidad de la escala de colores del mapa.
- **Archivos:** uno por hora, con la forma de los del WRF y la grilla en grados (ver `trabajos/wrf.py`), en una carpeta por publicación. La cabecera de cada archivo trae el día, el método y la corrida de cada entrada. El índice `propio/mapa/ultimo.json` va al final y trae el ajuste de cada día con sus dos compuertas, las corridas, la zona y las horas. Si el ajuste y las corridas no cambiaron, no se sube nada.
- **Aceptación:** sin red, `tests/test_propio_mapa.py::test_un_dia_que_no_pasa_la_compuerta_de_traslado_no_se_publica`. Con red (`pytest -m red`), `tests/test_propio_mapa_publicado.py`: cada entrada leída en S3 da en Rosario Aero lo mismo que la API de corridas sueltas, y la celda de Rosario Aero publicada es la cuenta del panel con los valores de la API, con 0,1 km/h de tolerancia.

Datos: Open-Meteo (CC BY 4.0) y SMN (CC BY 2.5 AR).

### Archivo crudo (Fase 8)

Lo crudo es lo bajado de cada fuente tal como vino, comprimido con gzip, con la URL pedida y la hora de bajada en los metadatos del objeto. No se reescribe nunca. Las estaciones son las 7 de la región que lista `trabajos/estaciones.py`, con número OMM y código OACI de la lista de estaciones del SMN.

- `open-meteo/anteriores/{modelo}/{OACI}/{desde}_{hasta}.json.gz`: lo que cada modelo pronosticaba de 1 a 7 días antes (`*_previous_dayN`), hora por hora. Temperatura, lluvia y viento en las 7 estaciones; ráfagas y CAPE además en Rosario y Sauce Viejo, las únicas con METAR las 24 horas. Celda más cercana, sin corregir por altura (`elevation=nan`, `cell_selection=nearest`), como el panel del sitio.
- `open-meteo/gfs/AAAA/MM/DD/00Z.json.gz`: la corrida entera de GFS de las 00 UTC, de 16 días.
- `open-meteo/probabilidad/AAAA/MM/DD/HHMMZ.json.gz`: la probabilidad de lluvia de ECMWF que muestra el sitio, con los metadatos de la corrida del ensamble en `-meta.json.gz`.
- `open-meteo/verificacion/{modelo}/SAAR/{desde}_{hasta}.json.gz`: lo que pidió la verificación en Rosario (ver arriba).
- `open-meteo/propio/{modelo}/{OACI}/{desde}_{hasta}.json.gz`: el viento de 1 a 7 días antes (`wind_speed_10m_previous_dayN`) de los modelos del modelo propio en las 7 estaciones, desde el 23/12/2026, el día siguiente al último de la bajada del pasado.
- `open-meteo/dia0/SAAR/{modelos}/{desde}_{hasta}.json.gz`: el día 0 de Rosario Aero, los pronósticos de menos de 24 h (en la API de pronósticos pasados, la variable sin sufijo). Hasta el 22/12/2026, de a dos modelos y con 5 variables (`estudio/relevamiento/dia0.py`); desde el 23/12/2026, el viento de los 9 modelos en un pedido (`trabajos/propio.py`).
- `propio/viento/AAAAMMDDTHHMMZ.json`: cada ajuste semanal del modelo propio. No se reescribe: el que publica es el último. Versión 1 hasta el 28/12/2026; versión 2, con un valor por hora UTC, desde entonces.
- `smn/datohorario/AAAA/datohorarioAAAAMMDD.txt.gz`: el dato horario del SMN de cada día, en hora oficial argentina.
- `ogimet/synop/{OMM}/AAAA-MM.txt.gz` (por mes, del pasado) y `ogimet/synop/{OMM}/diario/AAAA-MM-DD.txt.gz` (por día, desde el archivador): partes SYNOP.
- `iem/metar/AAAA.csv.gz` (por año) e `iem/metar/diario/AAAA-MM-DD.csv.gz` (por día): partes METAR.
- `rayos/AAAA/MM/DD/HHMMZ.json.gz`: cada ventana de rayos publicada, con solo los rayos a menos de 100 km de alguna estación.
- `control/open-meteo/AAAA-MM-DD.json.gz`: llamadas a Open-Meteo que hizo la bajada del pasado ese día UTC. Es lo único que se reescribe.

La bajada del pasado pide como mucho 2.500 llamadas por corrida y 9.000 por día UTC a Open-Meteo, a no más de 400 por minuto, y para si recibe un 429. El plan gratuito pide menos de 10.000 por día, 5.000 por hora y 600 por minuto.

Licencias: Open-Meteo, CC BY 4.0. SMN, CC BY 2.5 AR; los partes SYNOP de OGIMET son de los servicios de cada país, acá el SMN. IEM, dominio público.

### Estudio (Fase 8, etapa A)

La carpeta `estudio/` no es un trabajo programado: corre a mano, en una computadora, sobre una copia local de `tiempogl-crudo`. Mide cuánto acierta cada modelo en las estaciones. No publica nada: sus resultados van al informe de la etapa A, en el repositorio del sitio. Necesita `requirements-estudio.txt`.

- `estudio/local.py`: la copia local de lo crudo, en la carpeta de `CRUDO_LOCAL` o en `~/.cache/tiempogl-crudo`. Baja solo lo que falta.
- `estudio/leer.py`: lee el dato horario del SMN (pasa la hora oficial a UTC), la lluvia de 6 h de los partes SYNOP y las ráfagas y tormentas de los METAR.
- `estudio/pares.py`: arma los pares de pronóstico y observación, una tabla por variable, con las horas en UTC. La lluvia del pronóstico se suma en las mismas ventanas de 6 h del SYNOP.
- `estudio/metodos.py` y `estudio/evaluar.py`: los métodos del plan, del más simple al más complejo (mejor modelo solo, promedio, promedio corregido por sesgo, pesos por error y regresión), la validación mes a mes hacia adelante y la compuerta: un método pasa en una variable y un horizonte solo si le gana al mejor modelo solo en todos los meses de prueba.
- `estudio/informe.py` y `estudio/controles.py`: las tablas del informe y los controles de los datos que cita (lluvia de las 12 UTC, ventanas por estación, qué trae cada modelo y lluvia negativa).

```bash
pip install -r requirements.txt -r requirements-estudio.txt
python -m estudio bajar      # copia local; pide R2_CUENTA, R2_CLAVE_ID y R2_SECRETO en el entorno
python -m estudio pares      # una tabla Parquet por variable, en la copia local
python -m estudio evaluar    # resultados en resultados/etapa-a/
python -m estudio informe    # tablas en Markdown, en resultados/etapa-a/tablas.md
python -m estudio controles  # controles de los datos, en resultados/etapa-a/controles.md
python -m estudio ajustar    # ajuste del modelo propio (etapa C); lo corre el trabajo de los lunes
```

### Estudio del pronóstico inmediato (Fase 9, etapa A)

La carpeta `inmediato/` tampoco es un trabajo programado. Estudia si un pronóstico de las próximas 6 horas, hecho desde lo observado, les gana a la persistencia y al mejor modelo de las fuentes en cada estación, con rayos del GLM y con lluvia en los METAR. No publica nada: el informe está en el repositorio del sitio. Importa de `estudio/` solo `ajustar_logistica`, `sigmoide` y `brier`, y la copia local.

Bajadas del pasado, al crudo:

- `inmediato/glm.py`: los rayos del GLM desde el 01/02/2024, recortados a 600 km de Rosario Aero, con la llegada de cada archivo al bucket. Corre en el flujo `inmediato-pasado.yml`, un trabajo por mes.
- `inmediato/wrf.py`: la lluvia de las horas 1 a 24 de cada corrida del WRF del SMN en la celda de cada estación. Mismo flujo.
- `inmediato/ecmwf.py`: las corridas de ECMWF IFS de la API de corridas sueltas, 7 llamadas por corrida. Antes de cada pedido relee y anota el registro compartido de Open-Meteo, y para en 7.000 llamadas propias, en 9.000 en el registro o con un 429.

El estudio:

- `inmediato/reglas.py`: todo lo que se fija antes de medir la compuerta. Lo que sale de medir las demoras queda en `resultados/fase9-etapa-a/fijado.json`.
- `inmediato/demoras.py`: demoras del GLM, del WRF, de ECMWF IFS y del METAR, y la edad de los rayos que ve quien mira el sitio, con todo el historial del trabajo de rayos.
- `inmediato/calculo.py` y `inmediato/celdas.py`: el cálculo de los métodos en una hora de las observaciones. Es el único camino: el trabajo de la etapa B tiene que usar estas mismas funciones.
- `inmediato/datos.py`, `inmediato/filas.py` y `inmediato/compuerta.py`: las filas de cada estación, horizonte y hora de las observaciones, la validación mes a mes hacia adelante y la compuerta.

```bash
pip install -r requirements.txt -r requirements-estudio.txt
python -m inmediato sincronizar   # copia local; pide R2_CUENTA, R2_CLAVE_ID y R2_SECRETO en el entorno
python -m inmediato demoras       # demoras medidas, en resultados/fase9-etapa-a/demoras/; pide gh con sesión
python -m inmediato controles     # lo pedido que falta y los archivos del GLM por hora
python -m inmediato compuerta     # con fijado.json ya subido; resultados en resultados/fase9-etapa-a/
python -m inmediato informe       # tablas en Markdown, en resultados/fase9-etapa-a/tablas.md
```

## Reglas

- Ninguna URL de fuente fuera de `trabajos/fuentes.py`.
- Sin claves en el código. Las credenciales de R2 (`R2_CUENTA`, `R2_CLAVE_ID`, `R2_SECRETO`) están en los secretos del repositorio. La clave solo puede leer y escribir en los buckets `tiempogl` y `tiempogl-crudo`.
- No se generan ni se corrigen datos de las fuentes: se recortan y se ordenan. Las excepciones son el modelo propio de la Fase 8, que se publica aparte y rotulado como cálculo de este proyecto, y el estudio del pronóstico inmediato de la Fase 9, que todavía no publica nada.
- Horas en UTC.
- R2 borra solo lo viejo: `rayos/` a 1 día, `wrf/` y `propio/mapa/` a 3 días. En `tiempogl-crudo` no se borra nada.

## Pruebas

```bash
pip install -r requirements.txt -r requirements-estudio.txt
python -m pytest            # sin red
python -m pytest -m red     # compara lo publicado con los archivos del GLM y del SMN, y el mapa del modelo propio con la API
```

## Licencia

GPL-2.0-or-later, como el sitio.
