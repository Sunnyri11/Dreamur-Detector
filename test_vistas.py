"""Vistas que el Detector devuelve para que el backend las guarde: corte sin calor y miniaturas."""
import io

import numpy as np
from PIL import Image

from app import viz


def _img(w=900, h=600):
    a = np.zeros((h, w, 3), dtype=np.uint8)
    a[100:500, 200:700] = 120
    return Image.fromarray(a)


def test_imagen_png_mismo_tamano_que_el_overlay():
    img = _img()
    cam = np.zeros((14, 14), dtype=np.float32)
    cam[4:9, 4:9] = 1.0
    zonas = viz.cam_to_boxes(cam)
    overlay = Image.open(io.BytesIO(viz.overlay_png(img, cam, zonas, "x")))
    corte = Image.open(io.BytesIO(viz.imagen_png(img)))
    assert overlay.size == corte.size            # se pueden alternar sin que la imagen salte
    assert max(corte.size) <= 768


def test_corte_no_lleva_calor():
    img = _img()
    corte = np.asarray(Image.open(io.BytesIO(viz.imagen_png(img))).convert("RGB")).astype(int)
    assert np.abs(corte[..., 0] - corte[..., 1]).max() == 0   # gris puro: sin colores de calor


def test_miniatura_jpeg_es_pequena_y_valida():
    m = Image.open(io.BytesIO(viz.miniatura_jpeg(_img(), lado=128)))
    assert m.format == "JPEG" and max(m.size) <= 128


def test_modo_calor_no_pinta_nada_sin_zonas():
    """«Sin tumor»: no hay zonas, así que no se pinta calor (el backend guardará solo el corte)."""
    img = _img()
    cam = np.random.default_rng(0).random((14, 14)).astype(np.float32)
    out = np.asarray(Image.open(io.BytesIO(viz.overlay_png(img, cam, [], "", modo="calor"))).convert("RGB")).astype(int)
    assert np.abs(out[..., 0] - out[..., 1]).max() == 0


def _pdf_de_cortes(n=4):
    """PDF con n imágenes (una por página), como un informe de resonancia escaneado."""
    paginas = [Image.fromarray(np.full((200, 200, 3), 40 + 30 * i, dtype=np.uint8)) for i in range(n)]
    buf = io.BytesIO()
    paginas[0].save(buf, format="PDF", save_all=True, append_images=paginas[1:])
    return buf.getvalue()


def test_pdf_de_cortes_da_miniaturas_con_su_indice():
    from app import readers
    data = _pdf_de_cortes(4)
    cortes, meta = readers.cargar_cortes(data, "estudio.pdf", 12)
    assert meta["formato"] == "pdf" and len(cortes) == 4 and meta["n_cortes_total"] == 4
    corte_b64, minis = viz.vistas_estudio(cortes, meta["indices"], rep=2)
    assert len(minis) == 4 and [m["indice"] for m in minis] == meta["indices"]
    import base64
    assert Image.open(io.BytesIO(base64.b64decode(corte_b64))).format == "PNG"
    assert all(Image.open(io.BytesIO(base64.b64decode(m["base64"]))).format == "JPEG" for m in minis)


def test_una_sola_imagen_no_manda_miniaturas():
    corte_b64, minis = viz.vistas_estudio([_img()], [0], rep=0)
    assert corte_b64 and minis == []


def test_zip_de_cortes_da_miniaturas():
    import zipfile
    from app import readers
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for i in range(5):
            b = io.BytesIO(); Image.new("RGB", (64, 64), (20 * i,) * 3).save(b, "PNG")
            zf.writestr(f"corte_{i}.png", b.getvalue())
    cortes, meta = readers.cargar_cortes(buf.getvalue(), "estudio.zip", 12)
    _, minis = viz.vistas_estudio(cortes, meta["indices"], rep=0)
    assert len(minis) == len(cortes) == 5
