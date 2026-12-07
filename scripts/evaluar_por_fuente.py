"""Evalúa uno o varios modelos YA entrenados desglosando por FUENTE de datos (Kaggle, Cheng, BraTS, ...).

Para qué: un 0.97 global puede esconder que el modelo acierta "por la fuente" (escáner, procesado, con/sin cráneo) y no por
la patología. Este informe separa:
  1) comparación justa entre versiones sobre el MISMO conjunto (todo el test y solo el test de Kaggle),
  2) recall por clase y por fuente + a qué clase se van los errores,
  3) matriz de confusión de 'tipo',
  4) qué responde la cabeza 'malignidad' en cada fuente y tipo (incluye tipos SIN etiqueta de malignidad: ahí no hay trampa),
  5) cabeza 'grado_oms' frente a "decir siempre la clase más frecuente",
  6) indicador aproximado de cráneo por fuente.

Solo se usan imágenes con split_origen='test' (ninguna versión listada debe haberse entrenado con ellas: v4 NO sirve si se
entrenó antes de apartar el test de BrainMetShare/BraTS; pasa solo las versiones válidas).
Solo lectura: no escribe nada en la base ni en el bucket.

Uso:  python -m scripts.evaluar_por_fuente --modalidad mri --versiones 3,5,6 [--limite-por-fuente 300] [--salida EVALUACION_POR_FUENTE.md]
"""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


# ------------------------------------------------------------------ funciones puras (probadas en tests/)
def tabla_md(cabecera, filas):
    out = ["| " + " | ".join(cabecera) + " |", "|" + "---|" * len(cabecera)]
    out += ["| " + " | ".join(str(c) for c in f) + " |" for f in filas]
    return out


def pct(a, b):
    return f"{100 * a / b:.1f}%" if b else "–"


def f1_macro(y_true, y_pred, clases):
    """F1 macro sobre las clases dadas que aparezcan en la verdad o en la predicción."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    fs = []
    for c in clases:
        tp = int(((y_true == c) & (y_pred == c)).sum())
        fp = int(((y_true != c) & (y_pred == c)).sum())
        fn = int(((y_true == c) & (y_pred != c)).sum())
        if tp + fp + fn == 0:
            continue
        fs.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(fs)) if fs else 0.0


def metricas_tipo(y_true, y_pred, clases):
    """Accuracy y F1 macro SOLO sobre muestras cuya clase real el modelo conoce. Devuelve (acc, f1, n, n_excluidas)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    conoce = np.isin(y_true, clases)
    n = int(conoce.sum())
    if n == 0:
        return 0.0, 0.0, 0, int(len(y_true))
    acc = float((y_true[conoce] == y_pred[conoce]).mean())
    return acc, f1_macro(y_true[conoce], y_pred[conoce], clases), n, int(len(y_true) - n)


def recall_por_fuente(fuentes, y_true, y_pred):
    """{(fuente, clase_real): (n, aciertos, Counter(predicciones erróneas))}"""
    r = defaultdict(lambda: [0, 0, Counter()])
    for f, t, p in zip(fuentes, y_true, y_pred):
        e = r[(f, t)]
        e[0] += 1
        if t == p:
            e[1] += 1
        else:
            e[2][p] += 1
    return {k: (v[0], v[1], v[2]) for k, v in r.items()}


def matriz_confusion(y_true, y_pred, filas, columnas):
    idx = {c: j for j, c in enumerate(columnas)}
    m = np.zeros((len(filas), len(columnas)), dtype=int)
    for t, p in zip(y_true, y_pred):
        if t in filas and p in idx:
            m[filas.index(t), idx[p]] += 1
    return m


def distribucion_por_grupo(fuentes, tipos_reales, etiquetas_reales, pred, clases):
    """{(fuente, tipo_real): {'n':, 'real': Counter(etiqueta real o None), 'pred': Counter(pred)}}"""
    d = {}
    for f, t, e, p in zip(fuentes, tipos_reales, etiquetas_reales, pred):
        g = d.setdefault((f, t), {"n": 0, "real": Counter(), "pred": Counter()})
        g["n"] += 1
        g["real"][e] += 1
        g["pred"][clases[p] if isinstance(p, (int, np.integer)) else p] += 1
    return d


def baseline_mayoritaria(y):
    """(clase más frecuente, accuracy de decir siempre esa clase)"""
    c = Counter(y)
    if not c:
        return None, 0.0
    k, v = c.most_common(1)[0]
    return k, v / sum(c.values())


from app.aug_craneo import fraccion_borde  # noqa: E402  (misma función que usa el aumento de datos)


# ------------------------------------------------------------------ informe
def construir_informe(modalidad, versiones, fuentes, y_tipo, y_mal, y_oms, cranio, por_version):
    """por_version: {version: {'clases': {head: [..]}, 'probs': {head: ndarray[N,C]}}}"""
    fuentes = np.asarray(fuentes)
    y_tipo = np.asarray(y_tipo)
    nombres = sorted(set(fuentes.tolist()))
    out = [f"# Evaluación por fuente · {modalidad}", "",
           f"Imágenes de prueba (split_origen='test'): {len(y_tipo)} · fuentes: "
           + ", ".join(f"{f} ({int((fuentes == f).sum())})" for f in nombres), "",
           "Solo lectura. Ningún modelo debe haberse entrenado con estas imágenes. Si un modelo acierta en su propia fuente "
           "pero falla en otra, aprendió la fuente y no la patología.", ""]

    pred_tipo = {}
    for v in versiones:
        cl = por_version[v]["clases"]["tipo"]
        pred_tipo[v] = np.asarray(cl)[por_version[v]["probs"]["tipo"].argmax(1)]

    # 1) comparación justa
    out += ["## 1. Comparación entre versiones sobre las MISMAS imágenes", "",
            "Solo cuentan imágenes cuya clase real el modelo conoce (una versión sin 'metastasis_cerebral' no se castiga por ella).", ""]
    filas = []
    kag = fuentes == "brain_kaggle"
    for v in versiones:
        cl = por_version[v]["clases"]["tipo"]
        a, f, n, ex = metricas_tipo(y_tipo, pred_tipo[v], cl)
        ak, fk, nk, _ = metricas_tipo(y_tipo[kag], pred_tipo[v][kag], cl)
        filas.append([f"v{v}", f"{a:.4f}", f"{f:.4f}", n, ex, f"{ak:.4f}", f"{fk:.4f}", nk])
    out += tabla_md(["Versión", "Accuracy (todo)", "F1 macro (todo)", "n", "excluidas", "Accuracy (solo Kaggle)",
                     "F1 macro (solo Kaggle)", "n Kaggle"], filas)
    out += ["", "La columna de solo Kaggle es la comparable con v1 a v3, que se probaron únicamente con Kaggle.", ""]

    # 2) recall por fuente y clase
    out += ["## 2. Recall por fuente y clase real (y adónde van los errores)", ""]
    for v in versiones:
        cl = por_version[v]["clases"]["tipo"]
        rec = recall_por_fuente(fuentes, y_tipo, pred_tipo[v])
        filas = []
        for (f, t), (n, ok, err) in sorted(rec.items()):
            if t not in cl:
                filas.append([f, t, n, "clase que esta versión no conoce", ""])
                continue
            top = ", ".join(f"{c} {pct(k, n)}" for c, k in err.most_common(2)) or "–"
            filas.append([f, t, n, pct(ok, n), top])
        out += [f"### v{v}", ""] + tabla_md(["Fuente", "Clase real", "n", "Recall", "Errores principales (predijo…)"], filas) + [""]

    # 3) matriz de confusión
    out += ["## 3. Matriz de confusión de `tipo` (filas = real, columnas = predicho)", ""]
    for v in versiones:
        cl = por_version[v]["clases"]["tipo"]
        filas_c = [c for c in dict.fromkeys(list(cl) + sorted(set(y_tipo.tolist())))]
        m = matriz_confusion(y_tipo, pred_tipo[v], filas_c, list(cl))
        out += [f"### v{v}", ""] + tabla_md(["real \\ predicho"] + list(cl), [[filas_c[i]] + m[i].tolist() for i in range(len(filas_c))]) + [""]

    # 4) malignidad
    out += ["## 4. Cabeza `malignidad`: qué responde en cada fuente", "",
            "Si en una fuente SIN etiqueta de malignidad (columna «real» = None) el modelo dice «maligno» o «no_tumoral» "
            "para meningiomas o pituitarios, la cabeza aprendió la fuente y no la malignidad.", ""]
    hay = False
    for v in versiones:
        if "malignidad" not in por_version[v]["clases"]:
            continue
        hay = True
        cl = por_version[v]["clases"]["malignidad"]
        pm = por_version[v]["probs"]["malignidad"].argmax(1)
        d = distribucion_por_grupo(fuentes, y_tipo, y_mal, pm, cl)
        filas = []
        for (f, t), g in sorted(d.items()):
            real = ", ".join(f"{k}:{c}" for k, c in g["real"].most_common()) 
            filas.append([f, t, g["n"], real] + [pct(g["pred"].get(c, 0), g["n"]) for c in cl])
        out += [f"### v{v}", ""] + tabla_md(["Fuente", "Tipo real", "n", "Etiqueta real (None = sin etiqueta)"]
                                            + [f"→ {c}" for c in cl], filas) + [""]
    if not hay:
        out += ["Ninguna de las versiones tiene cabeza de malignidad.", ""]

    # 5) grado_oms
    out += ["## 5. Cabeza `grado_oms` contra «decir siempre la clase más frecuente»", ""]
    hay = False
    y_oms = np.asarray(y_oms, dtype=object)
    for v in versiones:
        if "grado_oms" not in por_version[v]["clases"]:
            continue
        hay = True
        cl = por_version[v]["clases"]["grado_oms"]
        po = np.asarray(cl, dtype=object)[por_version[v]["probs"]["grado_oms"].argmax(1)]
        mk = np.array([x is not None for x in y_oms])
        if mk.sum() == 0:
            continue
        acc = float((po[mk] == y_oms[mk]).mean())
        k, b = baseline_mayoritaria(y_oms[mk].tolist())
        reales = sorted(set(y_oms[mk].tolist()))
        m = matriz_confusion(y_oms[mk].tolist(), po[mk].tolist(), reales, list(cl))
        out += [f"### v{v}", "", f"Accuracy del modelo: {acc:.4f} · decir siempre «{k}»: {b:.4f} · n={int(mk.sum())}. "
                + ("**El modelo NO supera ese punto de partida.**" if acc <= b else "El modelo supera ese punto de partida."), ""]
        out += tabla_md(["real \\ predicho"] + list(cl), [[reales[i]] + m[i].tolist() for i in range(len(reales))]) + [""]
    if not hay:
        out += ["Ninguna de las versiones tiene cabeza `grado_oms`.", ""]

    # 6) cráneo
    out += ["## 6. Indicador aproximado de cráneo por fuente", "",
            "Fracción media de píxeles no negros en el borde de la imagen. Cerca de 0 = probablemente sin cráneo (skull-stripped). "
            "Es un indicador aproximado, no una medida validada.", ""]
    cranio = np.asarray(cranio)
    out += tabla_md(["Fuente", "n", "Fracción media en el borde", "% imágenes con fracción > 0.05"],
                    [[f, int((fuentes == f).sum()), f"{cranio[fuentes == f].mean():.3f}",
                      pct(int((cranio[fuentes == f] > 0.05).sum()), int((fuentes == f).sum()))] for f in nombres]) + [""]
    return "\n".join(out)


# ------------------------------------------------------------------ ejecución
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modalidad", default="mri")
    ap.add_argument("--versiones", required=True, help="Lista separada por comas, p. ej. 3,5,6 (no incluyas versiones entrenadas con el test)")
    ap.add_argument("--limite-por-fuente", type=int, default=0, help="Máximo de imágenes por fuente (0 = todas); sirve para una prueba rápida")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--salida", default="EVALUACION_POR_FUENTE.md")
    ap.add_argument("--estres", choices=["ninguno", "craneo", "craneo_alt"], default="ninguno",
                    help="craneo: antes de evaluar, a cada imagen se le QUITA el cráneo (si lo tiene) o se le AÑADE uno falso (si no). "
                         "Mide cuánto depende el modelo del cráneo. craneo_alt usa OTRAS transformaciones, distintas de las del entrenamiento v7")
    a = ap.parse_args()

    # imports pesados aquí para poder probar las funciones puras sin torch ni base de datos
    import torch
    from concurrent.futures import ThreadPoolExecutor
    from app import db, readers, registry, storage
    from app.aug_craneo import invertir_craneo, invertir_craneo_alt
    from app.model import TF_EVAL

    versiones = [int(x) for x in a.versiones.split(",") if x.strip()]
    with db.cursor() as cur:
        cur.execute("SELECT v.*, e.dataset_fuente FROM v_muestras_entrenables v JOIN estudios e ON e.id = v.estudio_id "
                    "WHERE v.modalidad=%s AND v.split_origen='test' ORDER BY v.archivo_id", (a.modalidad,))
        rows = cur.fetchall()
        cur.execute("SELECT * FROM modelo_versiones WHERE modalidad=%s AND version = ANY(%s)", (a.modalidad, versiones))
        mv = {r["version"]: r for r in cur.fetchall()}
    faltan = [v for v in versiones if v not in mv]
    if faltan:
        raise SystemExit(f"No existen las versiones {faltan} para '{a.modalidad}'.")
    if not rows:
        raise SystemExit("No hay imágenes con split_origen='test'.")

    if a.limite_por_fuente:
        rng = np.random.default_rng(42)
        por = defaultdict(list)
        for i, r in enumerate(rows):
            por[r["dataset_fuente"]].append(i)
        keep = sorted(i for ix in por.values() for i in (rng.choice(ix, min(len(ix), a.limite_por_fuente), replace=False).tolist()))
        rows = [rows[i] for i in keep]
    print(f"{len(rows)} imágenes de prueba · versiones {versiones}")

    preds = {v: registry._cargar(mv[v]) for v in versiones}
    print("Descargando imágenes (solo la primera vez)...")
    with ThreadPoolExecutor(8) as ex:
        rutas = list(ex.map(storage.cached_path, [r["storage_key"] for r in rows]))

    probs = {v: defaultdict(list) for v in versiones}
    cranio = []
    for i in range(0, len(rows), a.batch_size):
        xs = []
        for r, ruta in zip(rows[i:i + a.batch_size], rutas[i:i + a.batch_size]):
            img = readers.una_imagen(Path(ruta).read_bytes(), Path(ruta).name, r["corte_clave"]).convert("RGB")
            cranio.append(fraccion_borde(np.asarray(img.convert("L"))))
            if a.estres == "craneo":
                img = invertir_craneo(img)
            elif a.estres == "craneo_alt":
                img = invertir_craneo_alt(img)
            xs.append(TF_EVAL(img))
        x = torch.stack(xs)
        for v in versiones:
            for h, p in preds[v]._probs(x).items():
                probs[v][h].append(p)
        print(f"  {min(i + a.batch_size, len(rows))}/{len(rows)}", flush=True)

    por_version = {v: {"clases": preds[v].heads, "probs": {h: np.concatenate(p) for h, p in probs[v].items()}} for v in versiones}
    md = construir_informe(a.modalidad, versiones, [r["dataset_fuente"] for r in rows], [r["tipo_tumor"] for r in rows],
                           [r["malignidad"] for r in rows], [r["grado_oms"] for r in rows], cranio, por_version)
    if a.estres in ("craneo", "craneo_alt"):
        md = md.replace("\n", "\n> **PRUEBA DE ESTRÉS (" + a.estres + "): a cada imagen se le cambió el dominio (se quitó el cráneo o se añadió uno falso).** "
                        "Compara con el informe normal: cuanto más cae un modelo, más depende del cráneo.\n", 1)
    Path(a.salida).write_text(md, encoding="utf-8")
    print(f"Listo: {a.salida}")


if __name__ == "__main__":
    main()
