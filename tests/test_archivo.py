from datetime import date, datetime, timezone

from trabajos import archivo

UTC = timezone.utc


def test_recorte_de_rayos_a_100_km_de_alguna_estacion():
    ventana = {'inicio': '2026-12-23T20:00:00Z', 'archivos': 30, 'rayos': [
        [-32.95, -60.65, 10, 0],   # Rosario
        [-31.0, -60.7, 20, 0],     # unos 80 km al norte de Sauce Viejo
        [-30.0, -60.7, 30, 0],     # unos 190 km al norte de Sauce Viejo
        [-27.0, -55.0, 40, 1],     # Misiones
    ]}
    recorte = archivo.recortar_ventana(ventana)
    assert [r[2] for r in recorte['rayos']] == [10, 20]
    assert recorte['archivos'] == 30 and recorte['recorte']['radioKm'] == 100
    assert len(ventana['rayos']) == 4


def test_distancia():
    # Un grado de latitud son unos 111,2 km.
    assert abs(archivo.distancia_km(-32, -60, -33, -60) - 111.19) < 0.01


def test_solo_se_copian_ventanas_que_ya_no_cambian():
    ahora = datetime(2026, 12, 23, 12, 0, tzinfo=UTC)
    publicadas = ['rayos/ultimo.json', 'rayos/20261223T1040Z.json', 'rayos/20261223T1050Z.json',
                  'rayos/20261223T1030Z.json']
    copiadas = {'rayos/2026/12/23/1030Z.json.gz'}
    # 10:40 terminó a las 10:50, hace 70 min: ya no cambia. 10:50 terminó hace 60 min.
    assert archivo.ventanas_a_copiar(publicadas, copiadas, ahora) == [
        ('rayos/20261223T1040Z.json', datetime(2026, 12, 23, 10, 40, tzinfo=UTC))]


def test_dias_cerrados():
    assert archivo.dias_cerrados(datetime(2026, 12, 24, 5, 0, tzinfo=UTC)) == [
        date(2026, 12, 22), date(2026, 12, 21), date(2026, 12, 20)]
    assert archivo.dias_cerrados(datetime(2026, 12, 24, 6, 40, tzinfo=UTC))[0] == date(2026, 12, 23)


def test_pedidos_de_observaciones_de_un_dia():
    pedidos = archivo.pedidos_observaciones(date(2026, 12, 23))
    claves = [p.clave for p in pedidos]
    assert claves[0] == 'smn/datohorario/2026/datohorario20261223.txt.gz'
    assert 'ogimet/synop/87480/diario/2026-12-23.txt.gz' in claves
    og = next(p for p in pedidos if p.clave == 'ogimet/synop/87480/diario/2026-12-23.txt.gz')
    assert og.url.endswith('block=87480&begin=202612230000&end=202612232359')
    iem = pedidos[-1]
    assert iem.clave == 'iem/metar/diario/2026-12-23.csv.gz'
    assert 'day1=23' in iem.url and 'day2=24' in iem.url


def test_smn_sin_publicar():
    assert not archivo.smn_con_datos(b'El archivo no existe.')
    assert archivo.smn_con_datos(b'FECHA     HORA  TEMP' + b' ' * 20_000)


def test_gfs():
    corrida = datetime(2026, 12, 23, tzinfo=UTC)
    url = archivo.url_gfs(corrida)
    assert 'run=2026-12-23T00:00' in url and 'forecast_days=16' in url and 'models=gfs_global' in url
    assert 'latitude=-32.9000,-31.7000,' in url
    assert archivo.clave_gfs(corrida) == 'open-meteo/gfs/2026/12/23/00Z.json.gz'
    # A las 04:00 la de hoy todavía no está.
    assert archivo.corridas_gfs(datetime(2026, 12, 23, 4, 0, tzinfo=UTC))[0] == datetime(2026, 12, 22, tzinfo=UTC)
    assert archivo.corridas_gfs(datetime(2026, 12, 23, 6, 40, tzinfo=UTC))[0] == corrida


def test_respuestas_de_open_meteo():
    assert archivo.es_json_con_horas(b'[{"hourly": {}}, {"hourly": {}}]')
    assert archivo.es_json_con_horas(b'{"hourly": {}}')
    assert not archivo.es_json_con_horas(b'{"error": true}')
    assert not archivo.es_json_con_horas(b'[]')
