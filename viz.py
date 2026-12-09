"""Zonas y dibujo sobre la imagen (solo numpy + Pillow + scipy; sin PyTorch)."""
import base64
import io

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage


def cam_to_boxes(cam: np.ndarray, umbral: float = 0.5, max_zonas: int = 3, area_min: float = 0.01) -> list[dict]:
    """Convierte un mapa de calor [0,1] (HxW) en cajas normalizadas (0-1) para detecciones_zonas.

    Son regiones de ATENCIÓN del modelo (Grad-CAM), no una segmentación exacta del tumor.
    """
    h, w = cam.shape
    etiquetas, n = ndimage.label(cam >= umbral)
    zonas = []
    for i in range(1, n + 1):
        ys, xs = np.where(etiquetas == i)
        if len(ys) / (h * w) < area_min:
            continue
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        zonas.append({
            "x": x0 / w,
            "y": y0 / h,
            "ancho": (x1 - x0) / w,
            "alto": (y1 - y0) / h,
            "puntaje": float(cam[etiquetas == i].mean()),
        })
    zonas.sort(key=lambda z: z["puntaje"] * z["ancho"] * z["alto"], reverse=True)
    return zonas[:max_zonas]


def _jet(v: np.ndarray) -> np.ndarray:
    r = np.clip(1.5 - np.abs(4 * v - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * v - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * v - 1), 0, 1)
    return np.stack([r, g, b], axis=-1) * 255


MODOS_VISUALES = ("calor", "caja", "infrarrojo")

# Paleta "infrarroja / térmica" (tipo ironbow): negro → violeta → rojo → naranja → amarillo → blanco.
_IRON = np.array([[0, 0, 0], [40, 0, 90], [150, 0, 120], [230, 40, 40], [255, 140, 0], [255, 220, 40], [255, 255, 255]],
                 dtype=np.float32)


def _termico(v: np.ndarray) -> np.ndarray:
    """v en [0,1] (HxW) -> RGB (HxWx3) con la paleta térmica."""
    xs = np.linspace(0, 1, len(_IRON))
    return np.stack([np.interp(v, xs, _IRON[:, k]) for k in range(3)], axis=-1)


def _fuente(tam: int):
    from PIL import ImageFont
    try:
        return ImageFont.load_default(size=tam)
    except TypeError:  # Pillow antiguo: fuente fija
        return ImageFont.load_default()


def overlay_png(img: Image.Image, cam: np.ndarray, zonas: list[dict], etiqueta: str = "", max_lado: int = 768,
                modo: str = "calor") -> bytes:
    """Dibuja el resultado sobre la imagen. Solo cambia cómo SE VE: no altera el diagnóstico.

    modo="calor"      : mapa de calor translúcido (jet) + rectángulos amarillos (por defecto).
    modo="caja"       : estilo de la memoria (YOLO): relleno cian translúcido de la zona + caja cian + etiqueta.
    modo="infrarrojo" : TODA la imagen en falso color térmico (realza contrastes) + la zona resaltada en caja.
    El falso color es solo una ayuda visual: la imagen original no tiene información infrarroja.
    """
    if modo not in MODOS_VISUALES:
        modo = "calor"
    img = img.convert("RGB")
    if max(img.size) > max_lado:
        k = max_lado / max(img.size)
        img = img.resize((max(1, int(img.width * k)), max(1, int(img.height * k))), Image.BICUBIC)
    w, h = img.size

    base = np.asarray(img).astype(np.float32)
    if modo == "infrarrojo":
        gris = np.asarray(img.convert("L")).astype(np.float32) / 255.0
        lo, hi = np.percentile(gris, [1, 99])   # estira el contraste para que el falso color se note
        base = _termico(np.clip((gris - lo) / max(hi - lo, 1e-6), 0, 1))
    if modo == "caja":
        if zonas:
            cam_img = Image.fromarray((np.clip(cam, 0, 1) * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR)
            mascara = (np.asarray(cam_img).astype(np.float32) / 255.0 >= 0.5)[..., None]
            base = np.where(mascara, base * 0.55 + np.array([0, 220, 240], dtype=np.float32) * 0.45, base)
    elif zonas and modo == "calor":  # sin zonas (p. ej. "sin tumor") no se pinta calor
        cam_img = Image.fromarray((np.clip(cam, 0, 1) * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR)
        c = np.asarray(cam_img).astype(np.float32) / 255.0
        alpha = (c * 0.55)[..., None]
        base = base * (1 - alpha) + _jet(c) * alpha
    out = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))

    d = ImageDraw.Draw(out)
    grosor = max(2, w // 200)
    color = (0, 220, 240) if modo == "caja" else (255, 235, 0)
    for i, z in enumerate(zonas, 1):
        x0, y0 = z["x"] * w, z["y"] * h
        x1, y1 = (z["x"] + z["ancho"]) * w, (z["y"] + z["alto"]) * h
        d.rectangle([x0, y0, x1, y1], outline=color, width=grosor)
        if modo == "caja" and etiqueta:   # como en la memoria: la etiqueta pegada a la caja
            f = _fuente(max(11, w // 40))
            ancho_txt = d.textlength(etiqueta, font=f)
            d.rectangle([x0, max(0, y0 - w // 32), x0 + ancho_txt + 6, max(0, y0 - w // 32) + w // 32], fill=color)
            d.text((x0 + 3, max(0, y0 - w // 32)), etiqueta, fill=(0, 0, 0), font=f)
        else:
            d.text((x0 + 4, max(0, y0 - 12)), f"Z{i}", fill=color)
    if etiqueta and not (modo == "caja" and zonas):
        d.rectangle([0, 0, w, 18], fill=(0, 0, 0))
        d.text((6, 3), etiqueta, fill=(255, 255, 255))

    buf = io.BytesIO()
    out.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def imagen_png(img: Image.Image, max_lado: int = 768) -> bytes:
    """El corte tal cual (sin calor ni cajas), al mismo tamaño que usa overlay_png, para poder alternar entre ambos."""
    img = img.convert("RGB")
    if max(img.size) > max_lado:
        k = max_lado / max(img.size)
        img = img.resize((max(1, int(img.width * k)), max(1, int(img.height * k))), Image.BICUBIC)
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def miniatura_jpeg(img: Image.Image, lado: int = 384, calidad: int = 80) -> bytes:
    """Miniatura JPEG de un corte (para mostrar la tira de cortes analizados)."""
    t = img.convert("RGB")
    t.thumbnail((lado, lado))
    buf = io.BytesIO()
    t.save(buf, format="JPEG", quality=calidad)
    return buf.getvalue()


def vistas_estudio(cortes: list, indices: list[int], rep: int) -> tuple[str, list[dict]]:
    """(corte representativo sin calor en base64, miniaturas de cada corte analizado).
    Las miniaturas solo se devuelven si hay más de un corte; `indices` son los índices dentro del archivo original."""
    corte_b64 = a_base64(imagen_png(cortes[rep]))
    minis = []
    if len(cortes) > 1:
        for pos, c in enumerate(cortes):
            minis.append({"indice": indices[min(pos, len(indices) - 1)], "base64": a_base64(miniatura_jpeg(c))})
    return corte_b64, minis


def area_total(zonas: list[dict]) -> float:
    """Suma de áreas normalizadas (0-1) de las zonas: sirve para seguir si crece o se reduce entre estudios."""
    return float(min(1.0, sum(z["ancho"] * z["alto"] for z in zonas)))


def a_base64(png: bytes) -> str:
    return base64.b64encode(png).decode("ascii")
