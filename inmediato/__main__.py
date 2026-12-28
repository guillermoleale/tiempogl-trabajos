"""Fase 9, etapa A: estudio del pronóstico inmediato con datos pasados.

    python -m inmediato sincronizar   baja del crudo lo que falta en la copia local
    python -m inmediato demoras       mide las demoras y la edad de los rayos publicados
    python -m inmediato controles     revisa que esté todo lo pedido y cuenta los archivos del GLM
    python -m inmediato compuerta     arma las filas, corre la compuerta y escribe los resultados
    python -m inmediato informe       tablas en Markdown, en resultados/fase9-etapa-a/tablas.md

`compuerta` necesita `resultados/fase9-etapa-a/fijado.json`, escrito y subido antes de correrla.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from . import compuerta, datos, demoras, filas, informe, reglas

RESULTADOS = Path(__file__).resolve().parent.parent / 'resultados' / 'fase9-etapa-a'
FIJADO = RESULTADOS / 'fijado.json'


def escribir_csv(ruta: Path, filas_: list[dict]) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    columnas: list[str] = []
    for f in filas_:
        columnas += [c for c in f if c not in columnas]
    with ruta.open('w', newline='') as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=columnas)
        escritor.writeheader()
        for f in filas_:
            escritor.writerow({c: ('' if v is None else round(v, 6) if isinstance(v, float) else v)
                               for c, v in f.items()})


def minutos(td: timedelta | float) -> float:
    return round((td.total_seconds() if isinstance(td, timedelta) else td) / 60, 1)


# --- Demoras -----------------------------------------------------------------------

def medir_demoras() -> dict:
    salida: dict = {'medidoEl': datetime.now(reglas.UTC).strftime('%Y-%m-%dT%H:%MZ')}

    # Trabajo de rayos: todo su historial en GitHub.
    historial = demoras.bajar_historial('rayos.yml')
    pubs = demoras.publicaciones_rayos(historial)
    edades = demoras.edades_vistas(pubs)
    escribir_csv(RESULTADOS / 'demoras' / 'rayos-corridas.csv', historial)
    salida['rayos'] = {
        'corridas': len(historial), 'exitosas': len(pubs),
        'desde': pubs[0][0].isoformat() if pubs else None, 'hasta': pubs[-1][0].isoformat() if pubs else None,
        'edadVistaMin': {f'p{p}': round(demoras.percentil(edades, p), 1) for p in (50, 90, 95, 99, 100)},
        'limiteDeAntiguedadMin': demoras.limite_de_antiguedad(edades),
    }

    # ECMWF IFS: meta.json de cada corrida que sigue en S3. La más corta por hora de corrida.
    ecmwf = demoras.llegadas_ecmwf()
    escribir_csv(RESULTADOS / 'demoras' / 'ecmwf.csv',
                 [{'corrida': c.isoformat(), 'metaJson': m.isoformat(), 'demoraMin': minutos(m - c)} for c, m in ecmwf])
    salida['ecmwf_ifs'] = por_hora([(c, m - c) for c, m in ecmwf])

    # WRF: llegada de la corrida completa al bucket, en los últimos 30 días.
    hoy = datetime.now(reglas.UTC).date()
    wrf = demoras.llegadas_wrf(hoy - timedelta(days=30), hoy)
    escribir_csv(RESULTADOS / 'demoras' / 'wrf.csv',
                 [{'corrida': c.isoformat(), 'llegada': ll.isoformat() if ll else '', 'salidas': n,
                   'demoraMin': minutos(ll - c) if ll else ''} for c, ll, n in wrf])
    salida['wrf_smn'] = por_hora([(c, ll - c) for c, ll, _ in wrf if ll])

    # METAR: primera vez que cada parte aparece en el IEM, vigilado cada 2 min. Los partes que ya
    # estaban en la primera vuelta no miden demora.
    vigilado = demoras.carpeta() / 'iem-vigilado.csv'
    with vigilado.open() as f:
        partes = list(csv.DictReader(f))
    primera = min(p['visto'] for p in partes)
    medidos = []
    for p in partes:
        if p['visto'] == primera:
            continue
        valido = datetime.strptime(p['valido'], '%Y-%m-%d %H:%M').replace(tzinfo=reglas.UTC)
        visto = datetime.strptime(p['visto'], '%Y-%m-%dT%H:%M:%SZ').replace(tzinfo=reglas.UTC)
        medidos.append({'estacion': p['estacion'], 'valido': valido.isoformat(), 'visto': visto.isoformat(),
                        'demoraMin': minutos(visto - valido)})
    escribir_csv(RESULTADOS / 'demoras' / 'metar-iem.csv', medidos)
    d = [m['demoraMin'] for m in medidos]
    salida['metar'] = {'partes': len(d), 'minimaMin': min(d, default=None), 'medianaMin': demoras.percentil(d, 50),
                       'p95Min': demoras.percentil(d, 95), 'maximaMin': max(d, default=None),
                       'vigiladoDesde': primera, 'vigiladoHasta': max(p['visto'] for p in partes)}
    awc = demoras.recepciones_awc()
    d_awc = [minutos(datetime.fromisoformat(a['recibido'].replace('Z', '+00:00'))
                     - datetime.fromisoformat(a['valido'].replace('Z', '+00:00'))) for a in awc]
    salida['metarAwc'] = {'partes': len(d_awc), 'medianaMin': demoras.percentil(d_awc, 50),
                          'p95Min': demoras.percentil(d_awc, 95), 'maximaMin': max(d_awc)}

    # GLM: llegada de cada archivo menos su fin, en todo el período bajado.
    salida['glm'] = demoras_glm()
    return salida


def por_hora(pares: list[tuple[datetime, timedelta]]) -> dict:
    salida = {}
    for hora in sorted({c.hour for c, _ in pares}):
        d = sorted(minutos(x) for c, x in pares if c.hour == hora)
        salida[str(hora)] = {'corridas': len(d), 'minimaMin': d[0], 'medianaMin': demoras.percentil(d, 50),
                             'maximaMin': d[-1]}
    return salida


def demoras_glm() -> dict:
    atrasos, tarde = [], Counter()
    for ruta in datos.local.archivos('glm/'):
        dia = datos.leer_json(ruta)
        for nombre, llegada in dia['archivos']:
            s = (datos.de_iso(llegada) - datos.segundos(demoras.fin_de_archivo_glm(nombre)))
            atrasos.append(s)
            mes = dia['dia'][:7]
            tarde[(mes, 'total')] += 1
            # El último archivo de la ventana termina en su fin: después de ESPERA_GLM ya no entra.
            if s > datos.ESPERA_S:
                tarde[(mes, 'despuesDeLaEspera')] += 1
    a = np.array(atrasos)
    return {'archivos': int(len(a)), 'medianaS': float(np.median(a)), 'p99S': float(np.percentile(a, 99)),
            'masDe90S': int((a > datos.ESPERA_S).sum()), 'masDe10Min': int((a > 600).sum())}


# --- Controles ---------------------------------------------------------------------

def controles() -> dict:
    """Lo pedido que falta y cuántas horas deja afuera cada umbral de archivos del GLM."""
    from . import ecmwf, glm, wrf
    hoy = datetime.now(reglas.UTC).date()
    local = datos.local
    faltan = {}
    pedidas = ecmwf.corridas(datetime.now(reglas.UTC))
    hay = {r.relative_to(local.carpeta()).as_posix() for r in local.archivos(ecmwf.PREFIJO)}
    faltan['ecmwf_ifs'] = [c.isoformat() for c in pedidas
                           if ecmwf.clave(c) not in hay and ecmwf.clave_no_disponible(c) not in hay]
    hay = {r.relative_to(local.carpeta()).as_posix() for r in local.archivos(wrf.PREFIJO)}
    meses = sorted({f'{d:%Y-%m}' for d in (glm.INICIO + timedelta(days=n) for n in range((hoy - glm.INICIO).days))})
    faltan['wrf_smn'] = [c.isoformat() for m in meses for c in wrf.corridas_del_mes(m, datetime.now(reglas.UTC))
                         if wrf.clave(c) not in hay]
    hay = {r.relative_to(local.carpeta()).as_posix() for r in local.archivos('glm/')}
    faltan['glm'] = [d.isoformat() for m in meses for d in glm.dias_del_mes(m, hoy) if glm.clave(d) not in hay]
    r = datos.leer_rayos()
    horas = []
    n = (r.ventanas // datos.VENTANAS_POR_HORA) * datos.VENTANAS_POR_HORA
    por_hora = r.archivos[:n].reshape(-1, datos.VENTANAS_POR_HORA).sum(axis=1)
    inicio = datos.INICIO_S + np.arange(len(por_hora)) * datos.HORA_S
    for mes in sorted({datos.mes(int(s)) for s in inicio}):
        sel = np.array([datos.mes(int(s)) == mes for s in inicio])
        fila = {'mes': mes, 'satelite': ' '.join(r.satelite.get(mes, [])), 'horas': int(sel.sum())}
        for umbral in (180, 177, 174, 171, 162):
            fila[f'menosDe{umbral}'] = int((por_hora[sel] < umbral).sum())
        fila['sinArchivos'] = int((por_hora[sel] == 0).sum())
        horas.append(fila)
    escribir_csv(RESULTADOS / 'controles' / 'archivos-glm-por-hora.csv', horas)
    return {'faltan': {k: len(v) for k, v in faltan.items()}, 'detalle': faltan}


# --- Compuerta ---------------------------------------------------------------------

def correr_compuerta(hasta: str | None = None, meses: list[str] | None = None, fijado_en: Path = FIJADO) -> None:
    """Con `hasta` y `meses`, una prueba del código con días y meses anteriores a los de prueba."""
    fijado = filas.leer_fijado(fijado_en)
    if hasta:
        tope = datetime.strptime(hasta, '%Y-%m-%d').replace(tzinfo=reglas.UTC)
        if tope > reglas.PRIMER_MES_PRUEBA - timedelta(days=1):
            raise SystemExit('La prueba del código no puede ver los meses de prueba.')
        dias = [d for d in datos.local.archivos('glm/')
                if datetime.strptime('/'.join(d.with_suffix('').with_suffix('').parts[-3:]), '%Y/%m/%d')
                .replace(tzinfo=reglas.UTC) < tope]
        r = datos.leer_rayos(dias)
        destino = demoras.carpeta() / 'prueba-del-codigo'   # fuera del repositorio
    else:
        falta = controles()['faltan']
        if any(falta.values()):
            raise SystemExit(f'Falta lo pedido: {falta}')
        r = datos.leer_rayos()
        destino = RESULTADOS
    tablas = filas.armar(fijado, r, datos.leer_ecmwf(), datos.leer_wrf(), datos.leer_metar())
    lista = None
    if meses:
        lista = [m for m in compuerta.meses_de_prueba(meses[0], meses[-1])]
    filas_mes, confiabilidad, usados = compuerta.medir(tablas, lista)
    compuertas = compuerta.compuerta(filas_mes)
    escribir_csv(destino / 'meses.csv', filas_mes)
    escribir_csv(destino / 'compuerta.csv', compuertas)
    escribir_csv(destino / 'resultado.csv', compuerta.resultado(compuertas))
    escribir_csv(destino / 'confiabilidad.csv', confiabilidad)
    (destino / 'modelos.json').write_text(json.dumps(
        {'modelosConCorridasEnTodosLosMeses': usados, 'satelitePorMes': r.satelite}, indent=2) + '\n')
    print(f'Resultados en {destino}')


def main() -> None:
    argumentos = argparse.ArgumentParser(description='Fase 9, etapa A')
    argumentos.add_argument('accion', choices=['sincronizar', 'demoras', 'controles', 'compuerta', 'informe'])
    argumentos.add_argument('--hasta', help='solo para probar el código: días del GLM antes de AAAA-MM-DD')
    argumentos.add_argument('--meses', nargs=2, help='solo para probar el código: primer y último mes AAAA-MM')
    argumentos.add_argument('--fijado', type=Path, default=FIJADO, help='solo para probar el código')
    a = argumentos.parse_args()
    if a.accion == 'sincronizar':
        print(f'{datos.sincronizar()} archivos bajados')
    elif a.accion == 'demoras':
        resumen = medir_demoras()
        (RESULTADOS / 'demoras').mkdir(parents=True, exist_ok=True)
        (RESULTADOS / 'demoras' / 'resumen.json').write_text(json.dumps(resumen, indent=2, default=str) + '\n')
        print(json.dumps(resumen, indent=2, default=str))
    elif a.accion == 'controles':
        c = controles()
        print(json.dumps(c['faltan']))
    elif a.accion == 'informe':
        print(informe.escribir(demoras.carpeta() / 'prueba-del-codigo' if a.hasta else RESULTADOS))
    else:
        if bool(a.hasta) != bool(a.meses) or (a.fijado != FIJADO and not a.hasta):
            sys.exit('--hasta, --meses y --fijado son solo para probar el código, y --hasta y --meses van juntos')
        correr_compuerta(a.hasta, a.meses, a.fijado)


if __name__ == '__main__':
    main()
