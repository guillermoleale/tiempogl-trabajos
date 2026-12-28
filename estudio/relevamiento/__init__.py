"""Relevamiento de métodos de combinación y posproceso (Fase 8), aparte del ajuste semanal.

Nada de este paquete lo importa `estudio.ajuste` ni el trabajo de cada lunes: la compuerta semanal
y lo que publica el sitio no cambian por este código. Usa las funciones de la etapa A
(`estudio.evaluar`, `estudio.metodos`, `estudio.pares`) sin cambiarlas.

    python -m estudio.relevamiento bajar-dia0   # pronósticos de anticipación corta de Rosario Aero (Open-Meteo)
    python -m estudio.relevamiento pares        # pares del día 0, desde la copia local
    python -m estudio.relevamiento revision     # las tres tablas del punto 4.1, rehechas (control)
    python -m estudio.relevamiento control      # con los parámetros por defecto da la etapa A (control)
    python -m estudio.relevamiento medir        # los métodos de la etapa A con la medición corregida
    python -m estudio.relevamiento probar       # candidatos de la lista corta, con la medición corregida
    python -m estudio.relevamiento sensibilidad # eventos con el mejor modelo solo calibrado con el día N

`probar` necesita además requirements-relevamiento.txt (scikit-learn). Los pares de la etapa A tienen que
estar en la copia local (`python -m estudio bajar` y `python -m estudio pares`). Los resultados quedan en
`resultados/relevamiento/`.
"""
