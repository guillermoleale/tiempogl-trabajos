import io
from datetime import datetime, timedelta, timezone

import h5py
import numpy as np

from trabajos import rayos

UTC = timezone.utc


def archivo_glm(inicio: datetime, lat, lon, desde_s, calidad=None) -> bytes:
    """Archivo con la misma forma que un GLM-L2-LCFA: escala, desplazamiento y _Unsigned."""
    buf = io.BytesIO()
    escala, desplazamiento = 0.00038148, -5.0
    with h5py.File(buf, 'w') as f:
        f['flash_lat'] = np.asarray(lat, dtype=np.float32)
        f['flash_lon'] = np.asarray(lon, dtype=np.float32)
        crudo = np.round((np.asarray(desde_s, dtype=np.float64) - desplazamiento) / escala).astype(np.uint16)
        ds = f.create_dataset('flash_time_offset_of_first_event', data=crudo.view(np.int16))
        ds.attrs['scale_factor'] = np.float32(escala)
        ds.attrs['add_offset'] = np.float32(desplazamiento)
        ds.attrs['_Unsigned'] = 'true'
        f['flash_quality_flag'] = np.asarray(calidad if calidad is not None else [0] * len(lat), dtype=np.int16)
        f['product_time'] = np.float64((inicio - rayos.J2000).total_seconds())
    return buf.getvalue()


def test_inicio_de_archivo_lee_el_nombre():
    clave = 'GLM-L2-LCFA/2026/357/12/OR_GLM-L2-LCFA_G19_s20263571216200_e20263571216400_c20263571216421.nc'
    assert rayos.inicio_de_archivo(clave) == datetime(2026, 12, 23, 12, 16, 20, tzinfo=UTC)


def test_ventanas_pendientes_ultimas_tres_horas_y_ya_terminadas():
    ahora = datetime(2026, 12, 23, 12, 31, 0, tzinfo=UTC)
    pendientes = rayos.ventanas_a_procesar(ahora, {})
    # 12:20 todavía no terminó hace 90 s: la última es 12:10. La primera, 09:30.
    assert pendientes[0] == datetime(2026, 12, 23, 9, 30, tzinfo=UTC)
    assert pendientes[-1] == datetime(2026, 12, 23, 12, 10, tzinfo=UTC)
    assert len(pendientes) == 17
    assert all(b - a == timedelta(minutes=10) for a, b in zip(pendientes, pendientes[1:]))


def test_ventanas_publicadas_no_se_repiten_salvo_incompletas_recientes():
    ahora = datetime(2026, 12, 23, 12, 33, 0, tzinfo=UTC)
    publicadas = {datetime(2026, 12, 23, 9, 30, tzinfo=UTC) + timedelta(minutes=10 * i): 30 for i in range(18)}
    publicadas[datetime(2026, 12, 23, 12, 0, tzinfo=UTC)] = 29   # terminó hace 23 min: se revisa
    publicadas[datetime(2026, 12, 23, 10, 0, tzinfo=UTC)] = 29   # terminó hace más de 1 h: queda
    pendientes = rayos.ventanas_a_procesar(ahora, publicadas)
    assert pendientes == [datetime(2026, 12, 23, 12, 0, tzinfo=UTC)]


def test_rayos_de_archivo_recorta_la_region_y_aplica_la_escala_de_tiempo():
    inicio = datetime(2026, 12, 23, 12, 16, 0, tzinfo=UTC)
    contenido = archivo_glm(inicio, lat=[-32.95, 40.0, -30.0], lon=[-60.65, -100.0, -120.0],
                            desde_s=[1.0, 2.0, 19.5], calidad=[0, 0, 5])
    salida = rayos.rayos_de_archivo(contenido)
    assert len(salida) == 1
    lat, lon, hora, calidad = salida[0]
    assert abs(lat - -32.95) < 1e-4 and abs(lon - -60.65) < 1e-4
    assert abs((hora - inicio).total_seconds() - 1.0) < 0.001
    assert calidad == 0


def test_armar_ventana_guarda_segundos_desde_el_inicio_y_calidad():
    inicio = datetime(2026, 12, 23, 12, 10, 0, tzinfo=UTC)
    a = archivo_glm(inicio + timedelta(seconds=20), [-33.0], [-61.0], [5.0], [3])
    b = archivo_glm(inicio, [-34.123456], [-62.987654], [0.5], [0])
    ventana = rayos.armar_ventana(inicio, ['a', 'b'], [a, b])
    assert ventana['inicio'] == '2026-12-23T12:10:00Z'
    assert ventana['fin'] == '2026-12-23T12:20:00Z'
    assert ventana['archivos'] == 2
    assert ventana['rayos'] == [[-34.1235, -62.9877, 0, 0], [-33.0, -61.0, 25, 3]]


def test_archivo_sin_rayos():
    inicio = datetime(2026, 12, 23, 12, 16, 0, tzinfo=UTC)
    assert rayos.rayos_de_archivo(archivo_glm(inicio, [], [], [])) == []


def test_indice_ida_y_vuelta_y_solo_ultimas_tres_horas():
    ahora = datetime(2026, 12, 23, 12, 33, 0, tzinfo=UTC)
    ventanas = {
        datetime(2026, 12, 23, 8, 0, tzinfo=UTC): {'archivos': 30, 'rayos': 4},
        datetime(2026, 12, 23, 12, 10, tzinfo=UTC): {'archivos': 30, 'rayos': 7},
    }
    indice = rayos.armar_indice(ventanas, ahora)
    assert [v['inicio'] for v in indice['ventanas']] == ['2026-12-23T12:10:00Z']
    assert indice['pasoMin'] == 10 and indice['generado'] == '2026-12-23T12:33:00Z'
    import json
    vuelta = rayos.leer_indice(json.dumps(indice).encode())
    assert vuelta == {datetime(2026, 12, 23, 12, 10, tzinfo=UTC): {'archivos': 30, 'rayos': 7}}
