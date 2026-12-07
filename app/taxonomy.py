"""Taxonomía de Dreamur-Detector (solo tumores CEREBRALES).

Hay un modelo por MODALIDAD de imagen: 'mri' (resonancia) y 'tc' (tomografía). Cada modelo tiene varias "cabezas":

  tipo       : tipo de tumor (clases propias de los datos entrenados)
  malignidad : no_tumoral | benigno | maligno
  grado      : bajo | alto               (gliomas LGG/HGG, p. ej. BraTS)
  grado_oms  : I | II | III | IV         (grado OMS, p. ej. UCSF-PDGM)

Los tumores cerebrales NO se estadifican con TNM como el cáncer de pulmón o mama: "qué tan avanzado está" se
expresa con el GRADO (OMS), el tamaño/extensión y la evolución en el tiempo. Si un dataset no trae una etiqueta,
queda desconocida (-1) y esa cabeza no aprende de esa imagen: NUNCA se inventan etiquetas.
"""

MODALIDADES = ["mri", "tc"]
SECUENCIAS = ["t1", "t1c", "t2", "flair", "otra"]   # informativa (MRI); el modelo no la usa como entrada

MALIGNIDAD = ["no_tumoral", "benigno", "maligno"]
GRADO = ["bajo", "alto"]
GRADO_OMS = ["I", "II", "III", "IV"]
HEADS_FIJOS = {"malignidad": MALIGNIDAD, "grado": GRADO, "grado_oms": GRADO_OMS}
HEADS = ["tipo", "malignidad", "grado", "grado_oms"]  # orden fijo de columnas de etiquetas
HEADS_GRADO = ("grado", "grado_oms")

SIN_TUMOR = "sin_tumor"

# codigo -> (nombre, es_tumor, naturaleza_general, descripcion)
TIPOS = {
    "sin_tumor": ("Sin tumor", False, "No aplica", "No se observa un patrón compatible con tumor."),
    "glioma": ("Glioma", True, "Variable: de bajo grado a muy agresivo (glioblastoma)",
               "Tumor de las células gliales del cerebro."),
    "meningioma": ("Meningioma", True, "Mayormente benigno (grado I)", "Tumor de las meninges."),
    "pituitario": ("Tumor de hipófisis (pituitario)", True, "Mayormente benigno",
                   "Adenoma de la glándula hipófisis."),
    "tumor_sin_tipo": ("Tumor (tipo no especificado)", True, "No determinada",
                       "Lesión marcada como tumor en un dataset que no distingue el tipo (p. ej. tomografías etiquetadas "
                       "solo como sano / tumor)."),
    "metastasis_cerebral": ("Metástasis cerebral", True, "Maligno (cáncer de otro órgano)",
                            "Tumor secundario: células de un cáncer de otra parte del cuerpo."),
    # NO es una clase de entrenamiento: la asigna el propio modelo cuando ve una zona sospechosa que no se parece
    # lo bastante a ninguno de los tipos que conoce (ver Predictor.predecir). Ningún dataset puede etiquetarla.
    "otro_no_clasificado": ("Tumor de tipo no reconocido", True, "No determinada",
                            "Zona sospechosa que no se parece lo bastante a los tipos que el modelo conoce."),
}
OTRO = "otro_no_clasificado"

# Malignidad implícita en el propio tipo (solo donde no hay ambigüedad).
MALIGNIDAD_POR_TIPO = {"sin_tumor": "no_tumoral", "metastasis_cerebral": "maligno"}
# glioma, meningioma y pituitario NO están a propósito: dependen del grado/patología de cada caso.


def validar_modalidad(modalidad: str) -> None:
    if modalidad not in MODALIDADES:
        raise ValueError(f"Modalidad desconocida '{modalidad}'. Válidas: {MODALIDADES}")


def es_tumor(codigo: str) -> bool:
    return TIPOS[codigo][1]


def validar_etiqueta(tipo: str, malignidad=None, grado=None, grado_oms=None) -> None:
    if tipo not in TIPOS:
        raise ValueError(f"Tipo de tumor desconocido: '{tipo}'. Válidos: {list(TIPOS)}")
    if tipo == OTRO:
        raise ValueError(f"'{OTRO}' lo asigna el modelo al predecir; no se puede usar para etiquetar imágenes")
    if malignidad is not None and malignidad not in MALIGNIDAD:
        raise ValueError(f"Malignidad inválida: '{malignidad}'")
    if grado is not None and grado not in GRADO:
        raise ValueError(f"Grado inválido: '{grado}' (usa bajo o alto)")
    if grado_oms is not None and grado_oms not in GRADO_OMS:
        raise ValueError(f"Grado OMS inválido: '{grado_oms}' (usa I, II, III o IV)")
    if not es_tumor(tipo) and (grado or grado_oms):
        raise ValueError(f"'{tipo}' no es un tumor: no puede tener grado")


def evaluar_duda(probs, tipos, umbral_confianza: float, umbral_margen: float) -> dict:
    """Decide si el modelo debe informar «tipo no reconocido» (sin reentrenar, sin inventar clases).

    probs: probabilidad de cada tipo (mismo orden que `tipos`), ya promediada entre los cortes más sospechosos.
    Devuelve: clase (la mejor del modelo), confianza, margen (1ª - 2ª), sospecha (1 - P(sin_tumor)), duda y
    no_reconocido. Es «no reconocido» solo si HAY zona sospechosa (sospecha >= 0.5), el mejor tipo es un tumor y el
    modelo duda: confianza baja o margen pequeño entre las dos primeras clases."""
    orden = sorted(range(len(tipos)), key=lambda i: -probs[i])
    mejor = orden[0]
    conf = float(probs[mejor])
    margen = float(probs[mejor] - probs[orden[1]]) if len(orden) > 1 else 1.0
    sospecha = float(1 - probs[tipos.index(SIN_TUMOR)]) if SIN_TUMOR in tipos else 1.0
    duda = conf < umbral_confianza or margen < umbral_margen
    return {"clase": tipos[mejor], "confianza": conf, "margen": margen, "sospecha": sospecha, "duda": bool(duda),
            "no_reconocido": bool(duda and sospecha >= 0.5 and es_tumor(tipos[mejor]))}


def normalizar_grado_oms(texto: str | None) -> str | None:
    """'2' -> 'II', 'WHO grade 4' -> 'IV', 'III' -> 'III'. Devuelve None si no se reconoce."""
    if not texto:
        return None
    t = texto.strip().upper().replace("WHO", "").replace("OMS", "").replace("GRADE", "").replace("GRADO", "").strip()
    if len(t) == 1 and t in "1234":
        return GRADO_OMS[int(t) - 1]
    for pref in ("IV", "III", "II", "I"):
        if t == pref:
            return pref
    return None


def normalizar_grado(texto: str | None) -> str | None:
    """'LGG' -> 'bajo', 'HGG' -> 'alto'."""
    if not texto:
        return None
    t = texto.strip().lower()
    return {"lgg": "bajo", "low": "bajo", "bajo": "bajo", "hgg": "alto", "high": "alto", "alto": "alto"}.get(t)
