"""Aumento de datos «cráneo sí / cráneo no» para que el modelo no use el cráneo como pista.

Problema que resuelve: las fuentes nuevas (BraTS, BraTS-MEN, BrainMetShare) vienen SIN cráneo y Kaggle CON cráneo. Si cada clase
viene de una fuente distinta, la red aprende «con/sin cráneo» en vez de la patología. Aquí se mezclan los dos dominios:
  · imagen CON cráneo  -> con probabilidad p se le quita el cráneo de forma aproximada,
  · imagen SIN cráneo  -> con probabilidad p se le añade un anillo que imita el cráneo/cuero cabelludo.
Son aproximaciones (no un skull-stripping real): sirven para que el cráneo deje de ser una señal fiable, no para ser realistas.
"""
import numpy as np
from PIL import Image, ImageFilter
from scipy import ndimage as ndi

UMBRAL_FONDO = 20      # sobre 255: por debajo es fondo
UMBRAL_CRANEO = 0.05   # fracción de borde no negro a partir de la cual se considera «con cráneo»


def fraccion_borde(a: np.ndarray, margen=0.06, umbral=UMBRAL_FONDO) -> float:
    """Fracción de píxeles no negros en el borde de la imagen (≈0 si no hay cráneo)."""
    h, w = a.shape[:2]
    m = max(2, int(margen * min(h, w)))
    mask = np.ones((h, w), dtype=bool)
    mask[m:h - m, m:w - m] = False
    return float((a[mask] > umbral).mean())


def _gris(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert("L"))


def tiene_craneo(img: Image.Image) -> bool:
    return fraccion_borde(_gris(img)) > UMBRAL_CRANEO


def _mascara_cabeza(g: np.ndarray) -> np.ndarray:
    """Máscara de lo que no es fondo: relleno de huecos y componente conexa más grande."""
    m = ndi.binary_fill_holes(g > UMBRAL_FONDO)
    lab, n = ndi.label(m)
    if n <= 1:
        return m
    tam = ndi.sum(m, lab, index=range(1, n + 1))
    return lab == (1 + int(np.argmax(tam)))


def _ancho(m: np.ndarray) -> float:
    ys, xs = np.where(m)
    return float(min(ys.max() - ys.min() + 1, xs.max() - xs.min() + 1)) if len(ys) else 0.0


def quitar_craneo(img: Image.Image, grosor: float = 0.09) -> Image.Image:
    """Borra una franja de `grosor` × ancho de la cabeza, siguiendo su contorno (imita quitar cuero cabelludo y cráneo)."""
    img = img.convert("RGB")
    g = _gris(img)
    m = _mascara_cabeza(g)
    ancho = _ancho(m)
    if m.sum() < 0.05 * m.size or ancho < 32:
        return img
    dist = ndi.distance_transform_edt(m)
    d = grosor * ancho
    while d > 1 and (dist > d).sum() < 0.25 * m.sum():   # no borrar el cerebro: si queda muy poco, se reduce la franja
        d *= 0.7
    keep = np.clip((dist - d) / (0.02 * ancho + 1.0), 0.0, 1.0)
    return Image.fromarray((np.asarray(img).astype(np.float32) * keep[..., None]).astype(np.uint8))


def anadir_craneo(img: Image.Image, grosor: float = 0.06, brillo: float = 0.6) -> Image.Image:
    """Añade alrededor del cerebro un hueco oscuro fino y un anillo brillante (imita hueso y cuero cabelludo)."""
    img = img.convert("RGB")
    a = np.asarray(img)
    g = a.max(axis=2)
    m = _mascara_cabeza(g)
    ancho = _ancho(m)
    if m.sum() < 0.05 * m.size or ancho < 32:
        return img
    fuera = ndi.distance_transform_edt(~m)
    hueco, esp = 0.02 * ancho, grosor * ancho
    anillo = ((fuera > hueco) & (fuera <= hueco + esp)).astype(np.float32)
    anillo = np.asarray(Image.fromarray((anillo * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(max(1.0, 0.01 * ancho)))) / 255.0
    nivel = brillo * float(np.percentile(g[m], 99))
    capa = (anillo * nivel)[..., None]
    salida = np.maximum(a.astype(np.float32), capa)
    salida[m] = a[m]       # el interior (el cerebro) queda idéntico
    return Image.fromarray(np.clip(salida, 0, 255).astype(np.uint8))


def variar_craneo(img: Image.Image, p: float = 0.5, rng=None) -> Image.Image:
    """Aumento ALEATORIO para entrenar: con probabilidad p cambia el dominio de la imagen."""
    rng = rng or np.random.default_rng()
    if rng.random() >= p:
        return img
    if tiene_craneo(img):
        return quitar_craneo(img, grosor=float(rng.uniform(0.06, 0.12)))
    return anadir_craneo(img, grosor=float(rng.uniform(0.04, 0.08)), brillo=float(rng.uniform(0.4, 0.8)))


def invertir_craneo(img: Image.Image) -> Image.Image:
    """Versión DETERMINISTA para evaluar robustez: siempre cambia el dominio (quita el cráneo o lo añade)."""
    return quitar_craneo(img, 0.09) if tiene_craneo(img) else anadir_craneo(img, 0.06, 0.6)


# --- Transformaciones ALTERNATIVAS, distintas de las del entrenamiento, para una prueba de estrés sin circularidad ---
def quitar_craneo_elipse(img: Image.Image, frac: float = 0.82) -> Image.Image:
    """Conserva solo una elipse centrada en la cabeza (otra forma de «quitar el cráneo» que no se usó para entrenar)."""
    img = img.convert("RGB")
    g = _gris(img)
    m = _mascara_cabeza(g)
    if m.sum() < 0.05 * m.size:
        return img
    ys, xs = np.where(m)
    cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
    ry, rx = frac * (ys.max() - ys.min() + 1) / 2, frac * (xs.max() - xs.min() + 1) / 2
    yy, xx = np.mgrid[:g.shape[0], :g.shape[1]]
    d = np.sqrt(((yy - cy) / max(ry, 1)) ** 2 + ((xx - cx) / max(rx, 1)) ** 2)
    keep = np.clip((1.0 - d) / 0.08, 0.0, 1.0)
    return Image.fromarray((np.asarray(img).astype(np.float32) * keep[..., None]).astype(np.uint8))


def anadir_craneo_grueso(img: Image.Image, grosor: float = 0.12, brillo: float = 0.9, ruido: float = 10.0, semilla: int = 0) -> Image.Image:
    """Anillo grueso, pegado al cerebro y con ruido (más brusco que el usado para entrenar)."""
    img = img.convert("RGB")
    a = np.asarray(img)
    g = a.max(axis=2)
    m = _mascara_cabeza(g)
    ancho = _ancho(m)
    if m.sum() < 0.05 * m.size or ancho < 32:
        return img
    fuera = ndi.distance_transform_edt(~m)
    anillo = (fuera > 0) & (fuera <= grosor * ancho)
    nivel = brillo * float(np.percentile(g[m], 99))
    ruido_img = np.random.default_rng(semilla).normal(0, ruido, g.shape)
    capa = np.where(anillo, np.clip(nivel + ruido_img, 0, 255), 0)[..., None]
    salida = np.maximum(a.astype(np.float32), capa)
    salida[m] = a[m]
    return Image.fromarray(np.clip(salida, 0, 255).astype(np.uint8))


def invertir_craneo_alt(img: Image.Image) -> Image.Image:
    """Como invertir_craneo pero con las transformaciones alternativas."""
    return quitar_craneo_elipse(img) if tiene_craneo(img) else anadir_craneo_grueso(img)
