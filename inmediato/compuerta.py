"""Fase 9, etapa A: validación hacia adelante y compuerta, por variable, estación y horizonte.

Cada mes de prueba se entrena con las filas cuya ventana pronosticada terminó antes de que
empiece el mes, de hasta ENTRENO_MAXIMO antes y con al menos ENTRENO_MINIMO. Todo se elige
con el entrenamiento: los coeficientes de cada regresión y el modelo de las fuentes que sirve
de referencia, el de menor Brier en el entrenamiento de esa estación y ese horizonte.

Cada regresión es propia de la estación y del horizonte, en los métodos y en los modelos. La
compuerta corre una vez por método, con lo fijado en `reglas` y en `fijado.json`.
"""

from __future__ import annotations

import multiprocessing
from dataclasses import dataclass
from datetime import datetime

import numpy as np

from estudio.metodos import ajustar_logistica, brier, sigmoide

from . import datos, reglas
from .filas import HORIZONTES, Tabla

METODOS = ('distancia', 'celdas')      # 2 y 3, de simple a complejo
MODELOS = ('ecmwf_ifs', 'wrf_smn')
NOMBRE = {'persistencia': 'Persistencia', 'distancia': 'Distancia', 'celdas': 'Extrapolación de celdas',
          'ecmwf_ifs': 'ECMWF IFS', 'wrf_smn': 'WRF del SMN'}
DIA_S = 86400
PROCESOS = 10
BANDAS = np.linspace(0, 1, 11)


@dataclass(frozen=True)
class Mes:
    etiqueta: str
    inicio: int
    fin: int


def meses_de_prueba(primero: str | None = None, ultimo: str | None = None) -> list[Mes]:
    """Los meses de prueba de `reglas`. Con `primero` y `ultimo` (AAAA-MM), otros: los usa solo
    la prueba del código, con meses anteriores a los de prueba."""
    def mes(texto: str) -> datetime:
        return datetime.strptime(texto, '%Y-%m').replace(tzinfo=reglas.UTC)
    desde = mes(primero) if primero else reglas.PRIMER_MES_PRUEBA
    hasta = mes(ultimo) if ultimo else reglas.ULTIMO_MES_PRUEBA
    salida = []
    t = desde
    while t <= hasta:
        siguiente = datetime(t.year + (t.month == 12), t.month % 12 + 1, 1, tzinfo=reglas.UTC)
        salida.append(Mes(f'{t:%Y-%m}', datos.segundos(t), datos.segundos(siguiente)))
        t = siguiente
    return salida


def predecir(x_ent: np.ndarray, y_ent: np.ndarray, *x: np.ndarray) -> list[np.ndarray]:
    c = ajustar_logistica(x_ent, y_ent.astype(np.float64))
    return [sigmoide(c[0] + xi @ c[1:]) for xi in x]


def disponible(x: np.ndarray) -> np.ndarray:
    return ~np.isnan(x).any(axis=-1)


def modelos_con_todos_los_meses(tabla: Tabla, meses: list[Mes]) -> list[str]:
    """Los modelos que tienen corridas en todos los meses de prueba (PLAN.md, compuerta)."""
    salida = []
    for m in MODELOS:
        hay = disponible(tabla.rasgos[m][:, 0]).any(axis=0)
        if all(hay[(tabla.t0 >= mes.inicio) & (tabla.t0 < mes.fin)].any() for mes in meses):
            salida.append(m)
    return salida


_TABLA: Tabla | None = None
_MODELOS: list[str] = []
_MESES: list[Mes] = []


# Notas de un mes. Antes de tener ENTRENO_MINIMO de datos de la estación, el mes no es de prueba
# para ella (como en la Fase 8). Los otros dos son meses de prueba sin medir: no pasan.
ANTES_DEL_ENTRENAMIENTO = 'antes del entrenamiento mínimo'
SIN_FILAS = 'sin filas observadas'
SIN_MODELO = 'sin filas con el modelo elegido'


def medir_serie(tabla: Tabla, modelos: list[str], meses: list[Mes], s: int, k: int) -> tuple[list[dict], list[dict]]:
    """Las filas mensuales de una estación y un horizonte, y los pares (probabilidad, observado)
    de cada método en los meses de prueba, para la confiabilidad."""
    t0 = tabla.t0
    y = tabla.obs[s, k].astype(np.int64)
    vista = y >= 0
    x = {n: tabla.rasgos[n][s, k] for n in (*METODOS, *modelos)}
    disp = {m: disponible(x[m]) for m in modelos}
    pers = tabla.persistencia[s]
    # Los datos de la estación empiezan con su primera ventana observada (en la lluvia de Sauce
    # Viejo, con su primer METAR del IEM).
    observada = (tabla.obs[s] >= 0).any(axis=0)
    primera = int(t0[np.argmax(observada)]) if observada.any() else None
    filas, pares = [], []
    for mes in meses:
        fila = {'variable': tabla.variable, 'oaci': tabla.oaci[s], 'horizonte': int(k), 'mes': mes.etiqueta}
        if primera is None or mes.inicio - primera < reglas.ENTRENO_MINIMO.total_seconds():
            fila['nota'] = ANTES_DEL_ENTRENAMIENTO
            filas.append(fila)
            continue
        desde = max(primera, mes.inicio - int(reglas.ENTRENO_MAXIMO.total_seconds()))
        ent = vista & (t0 + (int(k) + 1) * datos.HORA_S <= mes.inicio) & (t0 >= desde)
        pru = vista & (t0 >= mes.inicio) & (t0 < mes.fin)
        fila.update({'diasEntrenamiento': round((mes.inicio - desde) / DIA_S, 1), 'filasEntrenamiento': int(ent.sum()),
                     'eventosEntrenamiento': int(y[ent].sum())})
        if not pru.any():
            fila['nota'] = SIN_FILAS
            filas.append(fila)
            continue
        # Modelos: cada uno con su regresión; se elige por Brier en el entrenamiento común.
        ent_comun = ent & np.logical_and.reduce([disp[m] for m in modelos])
        if not ent_comun.any():
            raise ValueError(f'{tabla.variable} {tabla.oaci[s]} {k} {mes.etiqueta}: sin entrenamiento común de los modelos')
        prob_mod, brier_ent = {}, {}
        for m in modelos:
            e = ent & disp[m]
            p_ent, p_pru = predecir(x[m][e], y[e], x[m][ent_comun], x[m][pru & disp[m]])
            prob_mod[m] = np.full(len(y), np.nan)
            prob_mod[m][pru & disp[m]] = p_pru
            brier_ent[m] = brier(p_ent, y[ent_comun])
        elegido = min(brier_ent, key=brier_ent.get)
        comun = pru & disp[elegido]
        yc = y[comun]
        fila.update({'modelo': elegido, 'filas': int(comun.sum()), 'eventos': int(yc.sum()),
                     'filasSinModelo': int((pru & ~disp[elegido]).sum()),
                     'filasConCorridaAnterior': int((comun & tabla.corrida_anterior[elegido]).sum())})
        if not comun.any():
            fila['nota'] = SIN_MODELO
            filas.append(fila)
            continue
        for m in modelos:
            fila[f'brierEntrenamiento:{m}'] = brier_ent[m]
            cm = comun & disp[m]
            fila[f'brier:{m}'] = brier(prob_mod[m][cm], y[cm]) if cm.any() else np.nan
        b_pers = brier(pers[comun], yc)
        b_mod = brier(prob_mod[elegido][comun], yc)
        fila['brier:persistencia'] = b_pers
        fila['brier:modelo'] = b_mod
        for metodo in METODOS:
            (p,) = predecir(x[metodo][ent], y[ent], x[metodo][comun])
            b = brier(p, yc)
            fila[f'brier:{metodo}'] = b
            # Decisión 2: con Brier 0 en la referencia la mejora no se puede calcular y el mes no
            # cuenta contra esa referencia.
            fila[f'mejora:{metodo}:persistencia'] = 1 - b / b_pers if b_pers != 0 else None
            fila[f'mejora:{metodo}:modelo'] = 1 - b / b_mod if b_mod != 0 else None
            pares.append({'metodo': metodo, 'variable': tabla.variable, 'horizonte': int(k), 'p': p, 'y': yc})
        filas.append(fila)
    return filas, pares


def medir_estacion_horizonte(tarea: tuple[int, int]) -> tuple[list[dict], list[dict]]:
    return medir_serie(_TABLA, _MODELOS, _MESES, *tarea)


def medir(tablas: dict[str, Tabla], meses: list[Mes] | None = None) -> tuple[list[dict], list[dict], dict[str, list[str]]]:
    global _TABLA, _MODELOS, _MESES
    meses = meses or meses_de_prueba()
    _MESES = meses
    filas, confiabilidad, usados = [], [], {}
    for variable, tabla in tablas.items():
        _TABLA = tabla
        _MODELOS = modelos_con_todos_los_meses(tabla, meses)
        usados[variable] = list(_MODELOS)
        if not _MODELOS:
            raise SystemExit(f'{variable}: ningún modelo tiene corridas en todos los meses de prueba')
        tareas = [(s, int(k)) for s in range(len(tabla.oaci)) for k in HORIZONTES]
        with multiprocessing.get_context('fork').Pool(PROCESOS) as grupo:
            resultados = grupo.map(medir_estacion_horizonte, tareas)
        pares_por = {}
        for f, pares in resultados:
            filas += f
            for par in pares:
                clave = (par['variable'], par['metodo'], par['horizonte'])
                pares_por.setdefault(clave, []).append(par)
        for (var, metodo, k), lista in sorted(pares_por.items()):
            p = np.concatenate([q['p'] for q in lista])
            yy = np.concatenate([q['y'] for q in lista])
            banda = np.clip(np.digitize(p, BANDAS) - 1, 0, len(BANDAS) - 2)
            for b in range(len(BANDAS) - 1):
                sel = banda == b
                if sel.any():
                    confiabilidad.append({'variable': var, 'metodo': metodo, 'horizonte': k,
                                          'desde': BANDAS[b], 'hasta': BANDAS[b + 1], 'filas': int(sel.sum()),
                                          'probabilidadMedia': float(p[sel].mean()),
                                          'frecuenciaObservada': float(yy[sel].mean())})
    return filas, confiabilidad, usados


def compuerta(filas: list[dict]) -> list[dict]:
    """Por variable, estación, horizonte y método: si pasa frente a cada referencia y por cuánto.

    Decisión 2: un mes en que una referencia da Brier 0 no cuenta contra esa referencia y sigue
    contando contra la otra. Si contra una referencia no queda ningún mes, no pasa."""
    grupos: dict[tuple, list[dict]] = {}
    for f in filas:
        grupos.setdefault((f['variable'], f['oaci'], f['horizonte']), []).append(f)
    salida = []
    for (variable, oaci, k), lista in grupos.items():
        medidos = [f for f in lista if 'nota' not in f]
        sin_medir = [f['mes'] for f in lista if f.get('nota') in (SIN_FILAS, SIN_MODELO)]
        antes = [f['mes'] for f in lista if f.get('nota') == ANTES_DEL_ENTRENAMIENTO]
        for metodo in METODOS:
            r = {'variable': variable, 'oaci': oaci, 'horizonte': k, 'metodo': metodo,
                 'mesesDePrueba': len(lista) - len(antes), 'mesesSinMedir': ' '.join(sin_medir),
                 'primerMesDePrueba': next((f['mes'] for f in lista if f.get('nota') != ANTES_DEL_ENTRENAMIENTO), '')}
            # Un mes sin medir (sin filas, sin entrenamiento o sin el modelo) no pasa.
            pasa = not sin_medir
            for ref in ('persistencia', 'modelo'):
                cuentan = [(f[f'mejora:{metodo}:{ref}'], f['mes']) for f in medidos
                           if f[f'mejora:{metodo}:{ref}'] is not None]
                no_cuentan = [f['mes'] for f in medidos if f[f'mejora:{metodo}:{ref}'] is None]
                if any(np.isnan(m) for m, _ in cuentan):
                    raise ValueError(f'{variable} {oaci} {k} {metodo}: mejora NaN')
                gana = bool(cuentan) and all(m > 0 for m, _ in cuentan)
                peor = min(cuentan) if cuentan else (np.nan, '')
                r[f'pasa:{ref}'] = gana
                r[f'mesesQueCuentan:{ref}'] = len(cuentan)
                r[f'mesesQueNoCuentan:{ref}'] = ' '.join(no_cuentan)
                r[f'mesesPerdidos:{ref}'] = sum(m <= 0 for m, _ in cuentan)
                r[f'mejoraMedia:{ref}'] = float(np.mean([m for m, _ in cuentan])) if cuentan else np.nan
                r[f'peorMejora:{ref}'] = float(peor[0])
                r[f'peorMes:{ref}'] = peor[1]
                pasa = pasa and gana
            r['pasa'] = pasa
            salida.append(r)
    return salida


def resultado(compuertas: list[dict]) -> list[dict]:
    """Por variable, estación y horizonte, el método más simple que pasa (o ninguno)."""
    salida = {}
    for r in compuertas:
        clave = (r['variable'], r['oaci'], r['horizonte'])
        salida.setdefault(clave, {'variable': r['variable'], 'oaci': r['oaci'], 'horizonte': r['horizonte'],
                                  'metodo': ''})
        if r['pasa'] and not salida[clave]['metodo']:
            salida[clave]['metodo'] = r['metodo']
    return list(salida.values())
