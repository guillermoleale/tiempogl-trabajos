"""Fase 9, etapa A: todo lo que el estudio fija antes de medir la compuerta.

Estos valores no se ajustan mirando los meses de prueba. Los que salen de medir las
demoras (límite de antigüedad y demora de cada fuente) los calcula `inmediato.demoras` y
quedan en `resultados/fase9-etapa-a/fijado.json` antes de correr la compuerta.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

UTC = timezone.utc

# --- Qué se pronostica -------------------------------------------------------------

# Rayos: al menos un rayo del GLM, de cualquier calidad (como los publica el trabajo de rayos), a
# menos de RADIO_EVENTO_KM de la estación, en un archivo que empieza dentro de la ventana.
RADIO_EVENTO_KM = 20.0
ESTACIONES_RAYOS = ('SAAR', 'SAAV', 'SAAP', 'SAFV', 'SAOM', 'SAAJ', 'SAAG')
# Lluvia: algún METAR de la ventana con precipitación en el cuerpo. Solo donde hay METAR todo el día.
ESTACIONES_LLUVIA = ('SAAR', 'SAAV')
# Ventanas de 1 h, contadas desde la hora de las observaciones (fin de la última ventana de rayos).
HORIZONTES = range(6)
VENTANA = timedelta(hours=1)
PASO = timedelta(minutes=10)
# Una hora de rayos cuenta como observada si tiene sus archivos del GLM (180 de 20 s). Cuántos
# pueden faltar se fija en `fijado.json` midiendo, solo con los archivos del GLM, qué parte de las
# horas deja afuera cada umbral, por mes y por satélite.

# --- Entradas ----------------------------------------------------------------------

# Recorte de los rayos de entrada: el estudio no ve más allá, y el trabajo de la etapa B tampoco.
RECORTE_KM = 600.0
# Un archivo del GLM entra al cálculo de la ventana que termina en t0 solo si llegó al bucket
# antes de t0 + ESPERA_GLM: lo más pronto que el trabajo de rayos arma esa ventana.
ESPERA_GLM = timedelta(seconds=90)
# Un METAR más viejo que esto, a la hora en que se lo puede leer, no cuenta como «el último parte».
METAR_VIGENTE = timedelta(hours=2)

# --- Métodos -----------------------------------------------------------------------

DISTANCIA_MAXIMA_KM = 600.0     # sin rayos o celdas, la distancia vale esto
CELDA_KM = 10.0                 # grilla de las celdas de rayos (PLAN.md: unos 10 km)
UNION_KM = 30.0                 # una celda sigue a la de la ventana anterior a menos de esto (180 km/h)
ENLACES_VELOCIDAD = 3           # la velocidad es el promedio de hasta 3 desplazamientos de 10 min
VENTANAS_CELDAS = 2             # celdas de los últimos 20 min: las de la última ventana y las que se apagaron en la anterior

# --- Validación y compuerta --------------------------------------------------------

# Cada regresión logística (métodos 2 y 3 y los modelos de la referencia) es propia de la
# estación y del horizonte, en el estudio y en lo que se publique.

ENTRENO_MAXIMO = timedelta(days=365)
ENTRENO_MINIMO = timedelta(days=180)
PRIMER_MES_PRUEBA = datetime(2024, 10, 1, tzinfo=UTC)   # 180 días después de la primera corrida de ECMWF IFS
ULTIMO_MES_PRUEBA = datetime(2026, 12, 1, tzinfo=UTC)
# Decisión 2 (sección 7 de PLAN.md, tomada el 28/12/2026): un mes en que una referencia da Brier 0
# no cuenta contra esa referencia y sigue contando contra la otra. Si contra una referencia no
# queda ningún mes, no pasa.

INICIO = datetime(2024, 2, 1, tzinfo=UTC)
