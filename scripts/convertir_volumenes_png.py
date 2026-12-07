"""Convierte volúmenes NIfTI con máscara (metástasis de Stanford BrainMetShare, BraTS...) en pocas imágenes PNG por caso.

Por qué: subir los volúmenes completos (varios GB) llenaría el almacenamiento de Neon. Aquí, de cada caso se guardan solo
los N cortes donde la máscara muestra MÁS lesión (los que de verdad enseñan el tumor) y se escribe un manifiesto CSV
listo para `scripts.ingest --adaptador manifest`. Cada caso es un `grupo_ref`: el entrenamiento separa por paciente.
Requiere:  pip install nibabel

Ejemplos (PowerShell, una sola línea):
  # 0) Ver qué hay en la carpeta y cómo se llaman los archivos (no convierte nada)
  python -m scripts.convertir_volumenes_png --root "C:\\Users\\ALUMNO\\Downloads\\metastasis" --listar

  # 1) Metástasis (todos los casos son metástasis cerebral)
  python -m scripts.convertir_volumenes_png --root "C:\\Users\\ALUMNO\\Downloads\\metastasis" --destino "C:\\datos\\metastasis_png" --tipo metastasis_cerebral

  # 2) Gliomas con grado (BraTS): CSV con columnas  caso,grado   (LGG/HGG)
  python -m scripts.convertir_volumenes_png --root "C:\\datos\\BraTS2020" --destino "C:\\datos\\brats_png" --tipo glioma --etiquetas-csv "C:\\datos\\grados.csv" --secuencia t1ce

Luego:  python -m scripts.ingest --adaptador manifest --root <destino> --manifest <destino>\\manifiesto.csv --fuente-codigo <brainmetshare|brats>

Diseños de carpeta (--layout):
  auto (por defecto): un caso = una carpeta; dentro, un volumen cuyo nombre contiene la secuencia pedida y otro cuyo
                      nombre contiene seg / mask / label. Funciona con BraTS (<caso>/<caso>_t1ce.nii.gz + _seg) y con
                      carpetas tipo <caso>/image/t1_gd.nii.gz + <caso>/seg/....
  msd               : <root>/imagesTr/<caso>.nii.gz  y  <root>/labelsTr/<caso>.nii.gz
"""
import argparse
import csv
import re
from pathlib import Path

import numpy as np
from PIL import Image

from app import taxonomy as tx

SECUENCIAS_DEFECTO = "t1ce,t1c,t1_gd,t1gd,t1_post,t1post,post,gd,bravo"
TOKENS_SEG = ("seg", "segmentation", "mask", "label", "labels")
GENERICAS = {"image", "images", "img", "nifti", "nii", "seg", "segs", "mask", "masks", "label", "labels", "t1", "t1c",
             "t1ce", "t1_gd", "gd", "pre", "post", "flair", "bravo", "t2", "0", "1", "2", "3"}
SEC_NORMAL = {"flair": "flair", "t1ce": "t1c", "t1c": "t1c", "t1_gd": "t1c", "t1gd": "t1c", "t1_post": "t1c",
              "t1post": "t1c", "post": "t1c", "gd": "t1c", "bravo": "t1c", "t1": "t1", "t2": "t2"}


# ----------------------------------------------------------------------------- utilidades puras (con pruebas)
def _norm(nombre: str) -> str:
    n = nombre.lower()
    for suf in (".nii.gz", ".nii"):
        if n.endswith(suf):
            n = n[: -len(suf)]
    return re.sub(r"[^a-z0-9]+", "_", n).strip("_")


def tiene_token(nombre: str, tokens) -> bool:
    n = f"_{_norm(nombre)}_"
    return any(f"_{t}_" in n for t in tokens)


def prioridad(nombre: str, secuencias: list[str]) -> int | None:
    """Posición (0 = la preferida) de la primera secuencia pedida que aparece en el nombre; None si ninguna."""
    n = f"_{_norm(nombre)}_"
    for i, s in enumerate(secuencias):
        if f"_{s}_" in n:
            return i
    return None


def carpeta_caso(ruta: Path, root: Path) -> Path:
    """Carpeta del caso: la del archivo, subiendo mientras se llame image/seg/t1_gd/... (carpetas 'genéricas')."""
    d = ruta.parent
    while d != root and d.name.lower() in GENERICAS:
        d = d.parent
    return d


def seleccionar_cortes(area: np.ndarray, n: int, min_area: int, separacion: int) -> list[int]:
    """Índices de los n cortes con más lesión (área en píxeles), separados al menos `separacion` cortes entre sí."""
    elegidos: list[int] = []
    for k in np.argsort(-area):
        if area[k] < min_area:
            break
        if all(abs(int(k) - e) >= separacion for e in elegidos):
            elegidos.append(int(k))
            if len(elegidos) == n:
                break
    return sorted(elegidos)


def a_u8(corte: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return (np.clip((corte - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)


def fraccion_anillo(u8: np.ndarray) -> float:
    """Fracción de píxeles 'encendidos' en el anillo exterior de la imagen (donde estarían cráneo y cuero cabelludo).
    ~0 en estudios SIN cráneo (skull-stripped); notablemente mayor en estudios con la cabeza completa."""
    h, w = u8.shape
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2)
    anillo = (r > 0.72) & (r < 0.95)
    return float((u8[anillo] > 25).mean())


# ----------------------------------------------------------------------------- descubrimiento de casos
def _volumenes(root: Path):
    return sorted(p for p in root.rglob("*") if p.is_file() and p.name.lower().endswith((".nii", ".nii.gz"))
                  and not p.name.startswith("."))


def descubrir_auto(root: Path, secuencias: list[str]):
    """[(caso, volumen_imagen, volumen_mascara|None, secuencia_encontrada)] con el diseño 'auto'."""
    vols = _volumenes(root)
    segs = [v for v in vols if tiene_token(v.name, TOKENS_SEG)]
    imgs = [v for v in vols if v not in segs and prioridad(v.name, secuencias) is not None]
    por_caso: dict[Path, list[Path]] = {}
    for v in imgs:
        por_caso.setdefault(carpeta_caso(v, root), []).append(v)
    out = []
    for cdir, lista in sorted(por_caso.items()):
        mejor = min(lista, key=lambda v: (prioridad(v.name, secuencias), -v.stat().st_size))
        seg = [s for s in segs if cdir in s.parents or s.parent == cdir]
        seg = sorted(seg, key=lambda s: len(s.parts))[0] if seg else None
        rel = cdir.relative_to(root) if cdir != root else Path(root.name)
        out.append(("_".join(rel.parts), mejor, seg, secuencias[prioridad(mejor.name, secuencias)]))
    return out


def descubrir_msd(root: Path, secuencia: str):
    for img in sorted((root / "imagesTr").glob("*.nii*")):
        seg = root / "labelsTr" / img.name
        if not img.name.startswith(".") and seg.exists():
            yield img.name.split(".")[0], img, seg, secuencia


def listar(root: Path):
    todos = [p for p in root.rglob("*") if p.is_file()]
    print(f"{len(todos)} archivos en {root}")
    ext: dict[str, int] = {}
    for p in todos:
        n = p.name.lower()
        e = ".nii.gz" if n.endswith(".nii.gz") else (p.suffix.lower() or "(sin extensión)")
        ext[e] = ext.get(e, 0) + 1
    print("Por extensión:", dict(sorted(ext.items(), key=lambda kv: -kv[1])))
    print("Primeros 25 archivos:")
    for p in sorted(todos)[:25]:
        print("   ", p.relative_to(root))
    vols = _volumenes(root)
    print(f"Volúmenes NIfTI: {len(vols)} · con 'seg/mask/label' en el nombre: {sum(tiene_token(v.name, TOKENS_SEG) for v in vols)}")
    if not vols:
        print("No hay NIfTI. Si ves .dcm, .png u otra cosa, copia esta salida y cámbiame el conversor.")


# ----------------------------------------------------------------------------- conversión
def _cargar(path: Path) -> np.ndarray:
    try:
        import nibabel as nib
    except ImportError:
        raise SystemExit("Falta nibabel:  pip install nibabel")
    from app import readers
    return readers.nifti_a_array(nib.load(str(path)))   # (X, Y, Z) orientación canónica, igual que en el servidor


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="carpeta del dataset descargado")
    ap.add_argument("--destino", help="carpeta de salida (PNG + manifiesto.csv)")
    ap.add_argument("--listar", action="store_true", help="solo muestra qué hay en --root (no convierte)")
    ap.add_argument("--layout", choices=["auto", "msd"], default="auto")
    ap.add_argument("--tipo", help="tipo de TODOS los casos (p. ej. metastasis_cerebral, glioma); o columna `tipo` en el CSV")
    ap.add_argument("--secuencia", default=SECUENCIAS_DEFECTO,
                    help="nombres de la secuencia a usar, por orden de preferencia, separados por comas")
    ap.add_argument("--etiquetas-csv", help="CSV por caso: caso[,tipo,grado,grado_oms,malignidad]")
    ap.add_argument("--cortes", type=int, default=3, help="cortes por caso (los de más lesión)")
    ap.add_argument("--min-area", type=int, default=30, help="píxeles mínimos de máscara para usar un corte")
    ap.add_argument("--separacion", type=int, default=4, help="cortes mínimos entre dos elegidos del mismo caso")
    ap.add_argument("--max-lado", type=int, default=512, help="si la imagen es mayor, se reduce a este lado máximo")
    ap.add_argument("--limite", type=int, help="procesar solo los primeros N casos (para probar)")
    a = ap.parse_args()
    root = Path(a.root)
    if not root.exists():
        raise SystemExit(f"No existe la carpeta {root}")
    if a.listar:
        return listar(root)
    if not a.destino:
        raise SystemExit("Falta --destino (o usa --listar)")
    if a.tipo:
        tx.validar_etiqueta(a.tipo)

    secs = [s.strip().lower() for s in a.secuencia.split(",") if s.strip()]
    casos = list(descubrir_msd(root, secs[0]) if a.layout == "msd" else descubrir_auto(root, secs))
    if not casos:
        raise SystemExit("No encontré casos. Ejecuta con --listar para ver los nombres de archivo y ajusta --secuencia.")

    extra = {}
    if a.etiquetas_csv:
        with open(a.etiquetas_csv, encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                extra[r["caso"].strip()] = {
                    "tipo": (r.get("tipo") or "").strip(),
                    "grado": tx.normalizar_grado(r.get("grado")) or "",
                    "grado_oms": tx.normalizar_grado_oms(r.get("grado_oms")) or "",
                    "malignidad": (r.get("malignidad") or "").strip()}
        casos = [c for c in casos if c[0] in extra or c[1].parent.name in extra]
        print(f"{len(casos)} casos coinciden con {a.etiquetas_csv}")
    if a.limite:
        casos = casos[: a.limite]

    dest = Path(a.destino)
    (dest / "imagenes").mkdir(parents=True, exist_ok=True)
    cols = ["ruta", "tipo", "modalidad", "secuencia", "malignidad", "grado", "grado_oms", "grupo_ref"]
    n_img = n_ok = 0
    omitidos = {"sin_mascara": 0, "forma_distinta": 0, "mascara_vacia": 0, "sin_tipo": 0}
    anillos = []
    with open(dest / "manifiesto.csv", "w", encoding="utf-8", newline="") as out:
        w = csv.DictWriter(out, fieldnames=cols)
        w.writeheader()
        for i, (caso, img_p, seg_p, sec) in enumerate(casos, 1):
            e = extra.get(caso) or extra.get(img_p.parent.name) or {}
            tipo = e.get("tipo") or a.tipo
            if not tipo:
                omitidos["sin_tipo"] += 1
                continue
            tx.validar_etiqueta(tipo)
            if seg_p is None:
                omitidos["sin_mascara"] += 1
                continue
            vol, seg = _cargar(img_p), _cargar(seg_p) > 0
            if vol.shape != seg.shape:
                omitidos["forma_distinta"] += 1
                continue
            k = seleccionar_cortes(seg.sum(axis=(0, 1)), a.cortes, a.min_area, a.separacion)
            if not k:
                omitidos["mascara_vacia"] += 1
                continue
            util = vol[vol > 0]
            lo, hi = (np.percentile(util, (1, 99.5)) if util.size else (0.0, 1.0))
            for z in k:
                u8 = a_u8(np.rot90(vol[:, :, z]), lo, hi)   # misma orientación que usa el servidor con NIfTI
                im = Image.fromarray(u8, mode="L")
                if max(im.size) > a.max_lado:
                    im.thumbnail((a.max_lado, a.max_lado))
                    u8 = np.asarray(im)
                anillos.append(fraccion_anillo(u8))
                nombre = f"imagenes/{caso}_c{z}.png"
                im.save(dest / nombre, optimize=True)
                w.writerow({"ruta": nombre, "tipo": tipo, "modalidad": "mri", "secuencia": SEC_NORMAL.get(sec, "otra"),
                            "malignidad": e.get("malignidad", ""), "grado": e.get("grado", ""),
                            "grado_oms": e.get("grado_oms", ""), "grupo_ref": f"{caso}"})
                n_img += 1
            n_ok += 1
            if i % 10 == 0:
                print(f"  {i}/{len(casos)} casos…")
    mb = sum(p.stat().st_size for p in (dest / "imagenes").glob("*.png")) / 1e6
    print(f"\n{n_img} imágenes de {n_ok} casos en {dest} (≈ {mb:.1f} MB). Manifiesto: {dest / 'manifiesto.csv'}")
    if any(omitidos.values()):
        print("Casos omitidos:", {k: v for k, v in omitidos.items() if v})
    if anillos:
        m = float(np.mean(anillos))
        print(f"Cráneo: fracción media en el anillo exterior = {m:.3f} -> "
              + ("parece SIN cráneo (skull-stripped): vigila que el modelo no aprenda «sin cráneo = esta clase»."
                 if m < 0.03 else "parece CON cráneo/cabeza completa."))


if __name__ == "__main__":
    main()
