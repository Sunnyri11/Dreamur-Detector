import numpy as np

from scripts import evaluar_por_fuente as ev


def test_metricas_tipo_ignora_clases_desconocidas():
    y = ["glioma", "glioma", "metastasis_cerebral", "sin_tumor"]
    p = ["glioma", "sin_tumor", "glioma", "sin_tumor"]
    acc, f1, n, ex = ev.metricas_tipo(y, p, ["glioma", "sin_tumor"])
    assert n == 3 and ex == 1 and abs(acc - 2 / 3) < 1e-9 and 0 < f1 < 1


def test_recall_por_fuente_cuenta_errores():
    r = ev.recall_por_fuente(["a", "a", "b"], ["glioma", "glioma", "glioma"], ["glioma", "sin_tumor", "glioma"])
    assert r[("a", "glioma")][:2] == (2, 1) and r[("a", "glioma")][2]["sin_tumor"] == 1
    assert r[("b", "glioma")][:2] == (1, 1)


def test_baseline_y_matriz():
    assert ev.baseline_mayoritaria(["I", "I", "II"]) == ("I", 2 / 3)
    m = ev.matriz_confusion(["I", "II", "II"], ["I", "I", "II"], ["I", "II"], ["I", "II"])
    assert m.tolist() == [[1, 0], [1, 1]]


def test_fraccion_borde_distingue_craneo():
    sin = np.zeros((100, 100), dtype=np.uint8); sin[30:70, 30:70] = 200
    con = np.full((100, 100), 150, dtype=np.uint8)
    assert ev.fraccion_borde(sin) == 0.0 and ev.fraccion_borde(con) == 1.0


def test_informe_completo_con_datos_falsos():
    rng = np.random.default_rng(0)
    n = 12
    fuentes = ["brain_kaggle"] * 6 + ["brats_men"] * 6
    tipo = ["glioma", "meningioma", "sin_tumor"] * 4
    mal = [None] * 6 + ["benigno"] * 6
    oms = [None] * 6 + ["I", "I", "II", "I", "II", "I"]
    pv = {3: {"clases": {"tipo": ["glioma", "meningioma", "sin_tumor"]}, "probs": {"tipo": rng.random((n, 3))}},
          6: {"clases": {"tipo": ["glioma", "meningioma", "sin_tumor"], "malignidad": ["no_tumoral", "benigno", "maligno"],
                         "grado_oms": ["I", "II", "III", "IV"]},
              "probs": {"tipo": rng.random((n, 3)), "malignidad": rng.random((n, 3)), "grado_oms": rng.random((n, 4))}}}
    md = ev.construir_informe("mri", [3, 6], fuentes, tipo, mal, oms, rng.random(n) * 0.1, pv)
    for t in ("## 1.", "## 2.", "## 3.", "## 4.", "## 5.", "## 6.", "brats_men", "v6"):
        assert t in md
