"""Validación hacia adelante y compuerta de la etapa A.

Cada pliegue prueba un mes calendario y entrena con lo anterior, nunca con datos
del mes probado:

- continuas: los ENTRENO_CONTINUAS días antes del mes;
- eventos: hasta ENTRENO_EVENTOS días antes, con al menos ENTRENO_MINIMO días y
  EVENTOS_MINIMOS casos con evento.

En cada pliegue entran los modelos con pronóstico en al menos COBERTURA de las filas
del entrenamiento y del mes probado, y solo las filas donde todos ellos tienen dato.
Así todos los métodos se miden sobre las mismas filas.

Compuerta (PLAN.md, Fase 8): un método pasa en una variable y un horizonte si le
gana al mejor modelo solo en todos los pliegues. Si pasan varios, queda el más simple.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import metodos

CONTINUAS = ('temperatura', 'viento')
EVENTOS = {'lluvia6': 1.0, 'racha6': 50.0, 'tormenta6': 0.5}
ENTRENO_CONTINUAS = 90
ENTRENO_EVENTOS = 365
ENTRENO_MINIMO = 180
EVENTOS_MINIMOS = 10
COBERTURA = 0.9


@dataclass(frozen=True)
class Pliegue:
    mes: pd.Timestamp
    entreno: pd.DataFrame
    prueba: pd.DataFrame
    modelos: list[str]


FIJAS = ('oaci', 'hora', 'horizonte', 'obs', 'origen')


def modelos_de(tabla: pd.DataFrame) -> list[str]:
    """Modelos de una tabla de pares. En tormenta6, un modelo sin CAPE está solo por su lluvia."""
    nombres = [c.split(':')[0] for c in tabla.columns if c not in FIJAS]
    return list(dict.fromkeys(nombres))


def columnas(modelos: list[str], variable: str, disponibles) -> list[str]:
    """Columnas que usa cada modelo. En tormenta6, CAPE si el modelo la trae y lluvia."""
    if variable != 'tormenta6':
        return list(modelos)
    return [c for m in modelos for c in (m, f'{m}:lluvia') if c in disponibles]


def _cobertura(entreno: pd.DataFrame, prueba: pd.DataFrame, cols: list[str]) -> float:
    if not cols or not len(entreno) or not len(prueba) or not all(c in entreno and c in prueba for c in cols):
        return 0.0
    return min(entreno[cols].notna().all(axis=1).mean(), prueba[cols].notna().all(axis=1).mean())


def elegir_modelos(entreno: pd.DataFrame, prueba: pd.DataFrame, candidatos: list[str],
                   variable: str) -> tuple[list[str], list[str]]:
    """Modelos con cobertura suficiente, y las columnas de CAPE que el pliegue deja de lado.

    En tormenta6, un modelo con CAPE solo en parte del pliegue entra con su lluvia.
    """
    elegidos, sin_cape = [], []
    for m in candidatos:
        if _cobertura(entreno, prueba, columnas([m], variable, entreno.columns)) >= COBERTURA:
            elegidos.append(m)
        elif variable == 'tormenta6' and m in entreno and _cobertura(entreno, prueba, [f'{m}:lluvia']) >= COBERTURA:
            elegidos.append(m)
            sin_cape.append(m)
    return elegidos, sin_cape


def pliegues(tabla: pd.DataFrame, variable: str) -> list[Pliegue]:
    """Pliegues mensuales de una tabla de pares de un solo horizonte."""
    tabla = tabla.dropna(subset=['obs'])
    candidatos = modelos_de(tabla)
    continua = variable in CONTINUAS
    inicio_datos = tabla['hora'].min()
    lista = []
    for mes in pd.date_range(inicio_datos.to_period('M').to_timestamp(), tabla['hora'].max(), freq='MS'):
        dias = ENTRENO_CONTINUAS if continua else ENTRENO_EVENTOS
        desde = mes - pd.Timedelta(days=dias)
        if continua and desde < inicio_datos:
            continue
        if not continua and mes - max(desde, inicio_datos) < pd.Timedelta(days=ENTRENO_MINIMO):
            continue
        entreno = tabla[(tabla['hora'] >= desde) & (tabla['hora'] < mes)]
        prueba = tabla[(tabla['hora'] >= mes) & (tabla['hora'] < mes + pd.offsets.MonthBegin(1))]
        modelos, sin_cape = elegir_modelos(entreno, prueba, candidatos, variable)
        if len(modelos) < 2:
            continue
        entreno, prueba = entreno.drop(columns=sin_cape), prueba.drop(columns=sin_cape)
        cols = columnas(modelos, variable, entreno.columns)
        entreno = entreno.dropna(subset=cols).reset_index(drop=True)
        prueba = prueba.dropna(subset=cols)
        if continua:
            # Una estación entra al mes de prueba solo si tiene entrenamiento para ajustar su
            # sesgo y su regresión: así todos los métodos dan resultado sobre las mismas filas.
            filas = entreno['oaci'].value_counts()
            con_entreno = filas.index[filas >= metodos.filas_minimas_regresion(len(modelos))]
            prueba = prueba[prueba['oaci'].isin(con_entreno)]
        prueba = prueba.reset_index(drop=True)
        if not len(prueba) or not len(entreno):
            continue
        if not continua and (entreno['obs'] >= EVENTOS[variable]).sum() < EVENTOS_MINIMOS:
            continue
        lista.append(Pliegue(mes, entreno, prueba, modelos))
    return lista


def evaluar(tabla: pd.DataFrame, variable: str, horizonte: int) -> pd.DataFrame:
    """Error de cada método en cada pliegue: EMA (continuas) o Brier (eventos)."""
    filas = []
    for p in pliegues(tabla, variable):
        if variable in CONTINUAS:
            pred, mejor = metodos.predecir_continua(p.entreno, p.prueba, p.modelos)
            obs = p.prueba['obs'].to_numpy(dtype=float)
            errores = {m: metodos.ema(v, obs) for m, v in pred.items() if not np.isnan(v).any()}
            extra = {f'modelo:{m}': metodos.ema(p.prueba[m].to_numpy(dtype=float), obs) for m in p.modelos}
        else:
            umbral = EVENTOS[variable]
            y_ent = (p.entreno['obs'].to_numpy(dtype=float) >= umbral).astype(float)
            obs = (p.prueba['obs'].to_numpy(dtype=float) >= umbral).astype(float)
            pred, mejor = metodos.predecir_evento(p.entreno, p.prueba, p.modelos, variable, y_ent)
            errores = {m: metodos.brier(v, obs) for m, v in pred.items()}
            extra = {'climatologia': metodos.brier(np.full(len(obs), y_ent.mean()), obs)}
        for metodo, error in {**errores, **extra}.items():
            filas.append({
                'variable': variable, 'horizonte': horizonte, 'mes': p.mes.strftime('%Y-%m'),
                'metodo': metodo, 'error': error, 'n': len(p.prueba),
                'eventos': int(obs.sum()) if variable not in CONTINUAS else None,
                'mejor_modelo': mejor, 'modelos': ' '.join(p.modelos),
            })
    return pd.DataFrame(filas)


def compuerta(resultados: pd.DataFrame) -> pd.DataFrame:
    """Por variable, horizonte y método: si gana en todos los pliegues y por cuánto."""
    filas = []
    for (variable, horizonte), grupo in resultados.groupby(['variable', 'horizonte']):
        base = grupo[grupo['metodo'] == 'mejor_solo'].set_index('mes')['error']
        for metodo in metodos.METODOS:
            if metodo == 'mejor_solo':
                continue
            serie = grupo[grupo['metodo'] == metodo].set_index('mes')['error']
            if not len(base) or not len(serie):
                continue
            # Un pliegue sin resultado del método cuenta como perdido.
            mejora = 1 - serie.reindex(base.index) / base
            ganados = int((mejora > 0).sum())
            filas.append({
                'variable': variable, 'horizonte': horizonte, 'metodo': metodo, 'pliegues': len(base),
                'pliegues_ganados': ganados, 'pasa': ganados == len(base),
                # La mejora media y la mínima son de los meses con resultado del método.
                'sin_resultado': int(mejora.isna().sum()),
                'mejora_media': float(mejora.mean()), 'mejora_minima': float(mejora.min()),
                'desde': base.index.min(), 'hasta': base.index.max(),
            })
    tabla = pd.DataFrame(filas)
    if tabla.empty:
        return tabla
    tabla['elegido'] = False
    for _, grupo in tabla[tabla['pasa']].groupby(['variable', 'horizonte']):
        elegido = min(grupo.index, key=lambda i: metodos.ORDEN[tabla.at[i, 'metodo']])
        tabla.at[elegido, 'elegido'] = True
    return tabla


def errores_por_modelo(tabla: pd.DataFrame, variable: str, horizonte: int, por_hora: bool = False) -> pd.DataFrame:
    """Error absoluto medio y sesgo (pronóstico menos observado) de cada modelo sin tocar.

    Sobre todos los pares de cada modelo, o por hora UTC del día si `por_hora`.
    """
    filas = []
    for m in modelos_de(tabla):
        t = tabla.dropna(subset=['obs', m])
        if t.empty:
            continue
        grupos = t.groupby(t['hora'].dt.hour) if por_hora else [(None, t)]
        for hora, g in grupos:
            dif = g[m].to_numpy(dtype=float) - g['obs'].to_numpy(dtype=float)
            fila = {'variable': variable, 'horizonte': horizonte, 'modelo': m, 'n': len(g),
                    'ema': float(np.mean(np.abs(dif))), 'sesgo': float(np.mean(dif)),
                    'desde': g['hora'].min().strftime('%Y-%m-%d'), 'hasta': g['hora'].max().strftime('%Y-%m-%d')}
            if por_hora:
                fila = {'hora_utc': int(hora), **fila}
            filas.append(fila)
    return pd.DataFrame(filas)
