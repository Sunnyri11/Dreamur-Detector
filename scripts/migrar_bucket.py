"""Copia todos los objetos de un bucket S3 (p. ej. Cloudflare R2) al bucket de Neon Object Storage.

Las claves (rutas) se conservan tal cual, así que la base de datos no cambia: solo hay que apuntar S3_* al bucket nuevo.
Es seguro repetirlo: lo que ya existe en el destino con el mismo tamaño se omite. NO borra nada del origen.

Origen (el bucket viejo):  OLD_S3_ENDPOINT, OLD_S3_BUCKET, OLD_S3_ACCESS_KEY_ID, OLD_S3_SECRET_ACCESS_KEY [, OLD_S3_REGION]
Destino (Neon):            S3_ENDPOINT, S3_BUCKET, S3_ACCESS_KEY_ID, S3_SECRET_ACCESS_KEY, S3_REGION=us-east-2

  python -m scripts.migrar_bucket            # copia
  python -m scripts.migrar_bucket --simular  # solo cuenta
"""
import argparse
import os
import sys

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError


def _cli(endpoint, region, key, secret, path_style):
    cfg = dict(signature_version="s3v4", retries={"max_attempts": 3, "mode": "standard"},
               connect_timeout=15, read_timeout=60,   # si el servidor no responde, falla en vez de quedarse esperando
               request_checksum_calculation="when_required", response_checksum_validation="when_required")
    if path_style:
        cfg["s3"] = {"addressing_style": "path"}
    return boto3.client("s3", endpoint_url=endpoint, region_name=region, aws_access_key_id=key,
                        aws_secret_access_key=secret, config=Config(**cfg))


def _env(nombre):
    v = os.environ.get(nombre)
    if not v:
        sys.exit(f"Falta la variable {nombre}")
    return v


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--simular", action="store_true")
    ap.add_argument("--prefijo", default="")
    a = ap.parse_args()

    origen = _cli(_env("OLD_S3_ENDPOINT"), os.environ.get("OLD_S3_REGION", "auto"),
                  _env("OLD_S3_ACCESS_KEY_ID"), _env("OLD_S3_SECRET_ACCESS_KEY"), False)
    destino = _cli(_env("S3_ENDPOINT"), os.environ.get("S3_REGION", "us-east-2"),
                   _env("S3_ACCESS_KEY_ID"), _env("S3_SECRET_ACCESS_KEY"), True)
    b_old, b_new = _env("OLD_S3_BUCKET"), _env("S3_BUCKET")

    print(f"Origen : {os.environ['OLD_S3_ENDPOINT']}  bucket '{b_old}'")
    print(f"Destino: {os.environ['S3_ENDPOINT']}  bucket '{b_new}'")
    try:   # prueba de conexión rápida: así un error de claves/endpoint sale ya, con su mensaje
        origen.head_bucket(Bucket=b_old)
        print("  conexión al origen: OK")
        destino.head_bucket(Bucket=b_new)
        print("  conexión al destino: OK")
    except Exception as e:
        sys.exit(f"No se pudo conectar: {e}\n(Revisa endpoint, nombre del bucket y claves; en Neon el bucket debe existir.)")
    revisados = 0

    copiados = omitidos = errores = bytes_ = 0
    for pag in origen.get_paginator("list_objects_v2").paginate(Bucket=b_old, Prefix=a.prefijo):
        for o in pag.get("Contents", []):
            k, tam = o["Key"], o["Size"]
            revisados += 1
            if revisados % 25 == 0:
                print(f"  revisados {revisados} objetos…", flush=True)
            try:
                if destino.head_object(Bucket=b_new, Key=k)["ContentLength"] == tam:
                    omitidos += 1
                    continue
            except ClientError:
                pass  # no existe en destino
            if a.simular:
                copiados += 1
                bytes_ += tam
                continue
            try:
                cuerpo = origen.get_object(Bucket=b_old, Key=k)
                destino.put_object(Bucket=b_new, Key=k, Body=cuerpo["Body"].read(),
                                   ContentType=cuerpo.get("ContentType", "application/octet-stream"))
                copiados += 1
                bytes_ += tam
                if copiados % 100 == 0:
                    print(f"  {copiados} copiados ({bytes_ / 1e6:.0f} MB)…")
            except Exception as e:
                errores += 1
                print(f"  ERROR {k}: {e}")
    verbo = "por copiar" if a.simular else "copiados"
    print(f"Listo: {copiados} {verbo} ({bytes_ / 1e6:.1f} MB), {omitidos} ya estaban, {errores} con error.")
    sys.exit(1 if errores else 0)


if __name__ == "__main__":
    main()
