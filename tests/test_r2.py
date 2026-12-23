from datetime import datetime, timezone

from trabajos.r2 import firmar


def test_firma_coincide_con_el_ejemplo_de_aws():
    # Ejemplo «PUT Object» de la documentación de AWS Signature Version 4 para S3,
    # con sus credenciales de ejemplo (no son reales).
    enc = firmar(
        'PUT',
        'https://examplebucket.s3.amazonaws.com/test$file.text',
        b'Welcome to Amazon S3.',
        {'Date': 'Fri, 24 May 2013 00:00:00 GMT', 'x-amz-storage-class': 'REDUCED_REDUNDANCY'},
        'AKIAIOSFODNN7EXAMPLE',
        'wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY',
        datetime(2013, 5, 24, tzinfo=timezone.utc),
        region='us-east-1',
    )
    assert enc['x-amz-content-sha256'] == '44ce7dd67c959e0d3524ffac1771dfbba87d2b6b4b4e99e42034a8b803f8b072'
    assert enc['authorization'] == (
        'AWS4-HMAC-SHA256 Credential=AKIAIOSFODNN7EXAMPLE/20130524/us-east-1/s3/aws4_request, '
        'SignedHeaders=date;host;x-amz-content-sha256;x-amz-date;x-amz-storage-class, '
        'Signature=98ad721746da40c64f1a55b78f14c238d841ea1380cd77a1b5971af0ece108bd'
    )
