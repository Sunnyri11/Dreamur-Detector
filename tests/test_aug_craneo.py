import numpy as np
from PIL import Image

from app import aug_craneo as ac


def _elipse(n, frac):
    y, x = np.mgrid[:n, :n]
    c = (n - 1) / 2
    return ((x - c) / (frac * n / 2)) ** 2 + ((y - c) / (frac * n / 2)) ** 2 <= 1


def _con_craneo(n=256):
    """Cabeza que llena el cuadro: cuero cabelludo brillante, cerebro gris y un 'tumor' blanco en el centro."""
    a = np.zeros((n, n), dtype=np.uint8)
    a[_elipse(n, 0.97)] = 220          # cuero cabelludo + cráneo
    a[_elipse(n, 0.80)] = 110          # cerebro
    a[120:136, 120:136] = 255          # tumor
    return Image.fromarray(a).convert("RGB")


def _sin_craneo(n=256):
    a = np.zeros((n, n), dtype=np.uint8)
    a[_elipse(n, 0.70)] = 110
    a[120:136, 120:136] = 255
    return Image.fromarray(a).convert("RGB")


def test_tiene_craneo():
    assert ac.tiene_craneo(_con_craneo()) is True
    assert ac.tiene_craneo(_sin_craneo()) is False


def test_quitar_craneo_borra_el_borde_y_conserva_el_tumor():
    img = _con_craneo()
    out = ac.quitar_craneo(img, 0.09)
    a, b = np.asarray(img.convert("L")), np.asarray(out.convert("L"))
    assert ac.fraccion_borde(b) < ac.fraccion_borde(a)
    assert (b > 20).sum() < (a > 20).sum()
    assert (b[120:136, 120:136] == 255).all()        # el tumor del centro no se toca
    assert not ac.tiene_craneo(out)


def test_anadir_craneo_no_toca_el_interior():
    img = _sin_craneo()
    out = ac.anadir_craneo(img, 0.06, 0.6)
    a, b = np.asarray(img.convert("L")), np.asarray(out.convert("L"))
    m = a > ac.UMBRAL_FONDO
    assert (a[m] == b[m]).all()                       # cerebro idéntico
    assert (b > 20).sum() > (a > 20).sum()            # hay anillo nuevo fuera
    assert not np.array_equal(a, b)


def test_variar_craneo_p0_p1_e_invertir():
    img = _con_craneo()
    assert ac.variar_craneo(img, p=0.0) is img
    assert not np.array_equal(np.asarray(ac.variar_craneo(img, p=1.0)), np.asarray(img))
    assert np.array_equal(np.asarray(ac.invertir_craneo(img)), np.asarray(ac.invertir_craneo(img)))
    sin = _sin_craneo()
    assert (np.asarray(ac.invertir_craneo(sin).convert("L")) > 20).sum() > (np.asarray(sin.convert("L")) > 20).sum()   # sin cráneo -> se añade
    con = _con_craneo()
    assert (np.asarray(ac.invertir_craneo(con).convert("L")) > 20).sum() < (np.asarray(con.convert("L")) > 20).sum()   # con cráneo -> se quita


def test_imagen_vacia_o_pequena_no_falla():
    vacia = Image.new("RGB", (64, 64))
    assert ac.quitar_craneo(vacia).size == (64, 64) and ac.anadir_craneo(vacia).size == (64, 64)


def test_transformaciones_alternativas():
    con, sin = _con_craneo(), _sin_craneo()
    out = ac.quitar_craneo_elipse(con, 0.82)
    a, b = np.asarray(con.convert("L")), np.asarray(out.convert("L"))
    assert (b > 20).sum() < (a > 20).sum() and (b[120:136, 120:136] == 255).all()
    out2 = ac.anadir_craneo_grueso(sin)
    c, d = np.asarray(sin.convert("L")), np.asarray(out2.convert("L"))
    m = c > ac.UMBRAL_FONDO
    assert (c[m] == d[m]).all() and (d > 20).sum() > (c > 20).sum()
    assert np.array_equal(np.asarray(ac.invertir_craneo_alt(sin)), np.asarray(ac.invertir_craneo_alt(sin)))
    assert not np.array_equal(np.asarray(ac.invertir_craneo_alt(con)), np.asarray(ac.invertir_craneo(con)))
