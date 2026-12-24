# Controles de los datos

## Lluvia de las 12 UTC

Partes de las 12 UTC con la lluvia de 24 h y sin la de 6 h, contra la suma de las de 6 h de las 18, 00 y 06 UTC anteriores (grupo, o 0 si iR es 3).

| Partes | Con las tres de 6 h | Iguales | Dentro del redondeo | No cierran |
|---|---|---|---|---|
| 1441 | 639 | 555 | 624 | 15 |

## Ventanas de lluvia de 6 h

23231 ventanas: 19542 con grupo de 6 h, 3057 con iR 3 y 632 de las 12 UTC sin grupo de 6 h. Del 01/02/2024 al 22/12/2026.

| Estación | 00 UTC | 06 UTC | 12 UTC | 18 UTC |
|---|---|---|---|---|
| SAAG | 1045 | 0 | 0 | 1045 |
| SAAJ | 1049 | 1053 | 1044 | 1054 |
| SAAP | 1018 | 1052 | 1038 | 1051 |
| SAAR | 1024 | 1050 | 1040 | 1053 |
| SAAV | 1001 | 1035 | 1004 | 1032 |
| SAFV | 1040 | 0 | 0 | 1036 |
| SAOM | 1054 | 182 | 179 | 1052 |

## Ventanas METAR

Ventanas de 6 h con partes en al menos 5 horas distintas.

| Estación | Desde | Ventanas | Con tormenta | Con ráfaga ≥ 50 km/h |
|---|---|---|---|---|
| SAAR | 01/02/2024 | 4220 | 312 | 149 |
| SAAV | 08/05/2025 | 2368 | 165 | 114 |

## Qué trae cada modelo

Porcentaje de horas con dato en el período pedido de cada modelo, promedio de las estaciones donde se pidió la variable (ráfagas y CAPE, solo en SAAR y SAAV). «Desde»: primera hora con dato del día 1 en alguna estación.

### Temperatura

| Modelo | Día 1 | Día 2 | Día 3 | Día 4 | Día 5 | Día 6 | Día 7 | Desde |
|---|---|---|---|---|---|---|---|---|
| ECMWF IFS 0,25° | 100 | 100 | 100 | 99 | 99 | 99 | 99 | 04/02/2024 |
| ECMWF IFS 9 km | 97 | 96 | 96 | 99 | 95 | 94 | 99 | 01/10/2025 |
| ECMWF AIFS | 93 | 93 | 93 | 91 | 91 | 93 | 91 | 18/02/2025 |
| GFS | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 01/02/2024 |
| ICON | 100 | 100 | 100 | 100 | 100 | 100 | 0 | 01/02/2024 |
| GEM | 100 | 100 | 100 | 100 | 100 | 99 | 100 | 01/02/2024 |
| JMA | 100 | 100 | 99 | 99 | 99 | 100 | 100 | 01/02/2024 |
| ARPEGE | 100 | 100 | 100 | 0 | 0 | 0 | 0 | 01/02/2024 |
| UKMO 10 km | 81 | 90 | 83 | 77 | 81 | 83 | 0 | 03/10/2024 |
| CMA | 93 | 92 | 91 | 90 | 52 | 52 | 51 | 01/02/2024 |

### Viento

| Modelo | Día 1 | Día 2 | Día 3 | Día 4 | Día 5 | Día 6 | Día 7 | Desde |
|---|---|---|---|---|---|---|---|---|
| ECMWF IFS 0,25° | 100 | 100 | 100 | 99 | 99 | 99 | 99 | 04/02/2024 |
| ECMWF IFS 9 km | 98 | 96 | 96 | 93 | 99 | 92 | 94 | 01/10/2025 |
| ECMWF AIFS | 93 | 93 | 93 | 93 | 93 | 93 | 93 | 18/02/2025 |
| GFS | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 01/02/2024 |
| ICON | 100 | 100 | 100 | 100 | 100 | 100 | 0 | 01/02/2024 |
| GEM | 100 | 99 | 100 | 100 | 99 | 100 | 100 | 01/02/2024 |
| JMA | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 01/02/2024 |
| ARPEGE | 13 | 13 | 13 | 0 | 0 | 0 | 0 | 07/08/2026 |
| UKMO 10 km | 78 | 84 | 81 | 80 | 84 | 79 | 0 | 03/10/2024 |
| CMA | 93 | 92 | 91 | 90 | 52 | 52 | 51 | 01/02/2024 |

### Lluvia

| Modelo | Día 1 | Día 2 | Día 3 | Día 4 | Día 5 | Día 6 | Día 7 | Desde |
|---|---|---|---|---|---|---|---|---|
| ECMWF IFS 0,25° | 100 | 100 | 100 | 99 | 99 | 99 | 99 | 03/02/2024 |
| ECMWF IFS 9 km | 100 | 97 | 93 | 99 | 99 | 96 | 99 | 01/10/2025 |
| ECMWF AIFS | 93 | 93 | 93 | 91 | 93 | 93 | 93 | 17/02/2025 |
| GFS | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 01/02/2024 |
| ICON | 100 | 100 | 100 | 100 | 100 | 100 | 0 | 01/02/2024 |
| GEM | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 01/02/2024 |
| JMA | 100 | 99 | 99 | 100 | 99 | 100 | 99 | 01/02/2024 |
| ARPEGE | 100 | 100 | 100 | 0 | 0 | 0 | 0 | 01/02/2024 |
| UKMO 10 km | 86 | 80 | 76 | 79 | 77 | 87 | 0 | 01/10/2024 |
| CMA | 93 | 93 | 91 | 89 | 52 | 52 | 51 | 01/02/2024 |

### Ráfagas

| Modelo | Día 1 | Día 2 | Día 3 | Día 4 | Día 5 | Día 6 | Día 7 | Desde |
|---|---|---|---|---|---|---|---|---|
| ECMWF IFS 0,25° | 0 | 0 | 0 | 0 | 0 | 0 | 0 | — |
| ECMWF IFS 9 km | 0 | 0 | 0 | 0 | 0 | 0 | 0 | — |
| ECMWF AIFS | 0 | 0 | 0 | 0 | 0 | 0 | 0 | — |
| GFS | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 01/02/2024 |
| ICON | 100 | 100 | 100 | 100 | 100 | 100 | 0 | 01/02/2024 |
| GEM | 100 | 100 | 100 | 100 | 98 | 100 | 100 | 01/02/2024 |
| JMA | 0 | 0 | 0 | 0 | 0 | 0 | 0 | — |
| ARPEGE | 13 | 13 | 13 | 0 | 0 | 0 | 0 | 07/08/2026 |
| UKMO 10 km | 80 | 86 | 78 | 79 | 73 | 77 | 0 | 03/10/2024 |
| CMA | 93 | 92 | 91 | 90 | 52 | 52 | 51 | 01/02/2024 |

### Cape

| Modelo | Día 1 | Día 2 | Día 3 | Día 4 | Día 5 | Día 6 | Día 7 | Desde |
|---|---|---|---|---|---|---|---|---|
| ECMWF IFS 0,25° | 0 | 0 | 0 | 0 | 0 | 0 | 0 | — |
| ECMWF IFS 9 km | 0 | 0 | 0 | 0 | 0 | 0 | 0 | — |
| ECMWF AIFS | 0 | 0 | 0 | 0 | 0 | 0 | 0 | — |
| GFS | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 01/02/2024 |
| ICON | 0 | 0 | 0 | 0 | 0 | 0 | 0 | — |
| GEM | 63 | 61 | 59 | 57 | 53 | 45 | 1 | 01/02/2024 |
| JMA | 0 | 0 | 0 | 0 | 0 | 0 | 0 | — |
| ARPEGE | 100 | 100 | 100 | 0 | 0 | 0 | 0 | 01/02/2024 |
| UKMO 10 km | 83 | 82 | 98 | 80 | 80 | 85 | 0 | 01/10/2024 |
| CMA | 93 | 92 | 90 | 90 | 52 | 52 | 51 | 01/02/2024 |

## Pronósticos fuera de rango

Horas pronosticadas fuera de un rango posible en la región: temperatura de −20 a 50 °C, viento de 0 a 150 km/h, ráfagas de 0 a 250 km/h y CAPE de 0 a 10.000 J/kg. La lluvia negativa va en la sección siguiente. El estudio usa estos valores como vienen.

| Modelo | Variable | Día | Estaciones | Horas | Mínimo | Máximo | Desde | Hasta |
|---|---|---|---|---|---|---|---|---|
| CMA | temperatura | 1 | 7 | 2604 | −62,7 | −28,4 | 16/04/2024 23 UTC | 02/05/2024 10 UTC |
| CMA | temperatura | 2 | 7 | 2772 | −61,8 | −21,7 | 16/04/2024 23 UTC | 03/05/2024 10 UTC |
| CMA | temperatura | 3 | 7 | 2940 | −60,2 | −21,3 | 16/04/2024 23 UTC | 04/05/2024 10 UTC |
| CMA | temperatura | 4 | 7 | 3108 | −60,7 | −23,0 | 16/04/2024 23 UTC | 05/05/2024 10 UTC |
| GFS | ráfagas | 5 | 1 | 2 | −1,8 | −0,7 | 02/11/2024 07 UTC | 01/08/2025 13 UTC |
| GFS | ráfagas | 7 | 1 | 1 | −0,7 | −0,7 | 30/04/2024 05 UTC | 30/04/2024 05 UTC |
| ARPEGE | ráfagas | 2 | 1 | 1 | −0,7 | −0,7 | 18/12/2026 01 UTC | 18/12/2026 01 UTC |
| ARPEGE | ráfagas | 3 | 1 | 1 | −1,1 | −1,1 | 17/11/2026 05 UTC | 17/11/2026 05 UTC |

EMA de temperatura de CMA, con todos sus pares y sin los que están fuera de rango, en °C.

| Día | Con todos | Sin los de fuera de rango | Pares fuera de rango |
|---|---|---|---|
| 1 | 3,03 | 1,92 | 2347 |
| 2 | 3,18 | 1,99 | 2499 |
| 3 | 3,35 | 2,09 | 2651 |
| 4 | 3,59 | 2,26 | 2803 |
| 5 | 2,50 | 2,50 | 0 |
| 6 | 2,78 | 2,78 | 0 |
| 7 | 3,11 | 3,11 | 0 |

## Lluvia negativa en los pronósticos

Horas con lluvia negativa en todo lo bajado, y sumas de 6 h negativas en los pares de lluvia6.

| Modelo | Horas negativas | % de las horas | Mínimo por hora (mm) | Sumas de 6 h negativas | Mínimo de 6 h (mm) |
|---|---|---|---|---|---|
| ECMWF IFS 0,25° | 401 | 0,033 | −0,07 | 76 | −0,21 |
| ECMWF IFS 9 km | 0 | 0,000 | 0,00 | 0 | 0,00 |
| ECMWF AIFS | 444 | 0,056 | −0,02 | 57 | −0,12 |
| GFS | 0 | 0,000 | 0,00 | 0 | 0,00 |
| ICON | 0 | 0,000 | 0,00 | 0 | 0,00 |
| GEM | 0 | 0,000 | 0,00 | 0 | 0,00 |
| JMA | 11196 | 0,908 | −0,08 | 1427 | −0,48 |
| ARPEGE | 1 | 0,000 | −0,10 | 0 | 0,00 |
| UKMO 10 km | 0 | 0,000 | 0,00 | 0 | 0,00 |
| CMA | 144 | 0,016 | −9,20 | 35 | −27,60 |
