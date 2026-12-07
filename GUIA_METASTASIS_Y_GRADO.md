# Guía: metástasis, gliomas por grado y «tumor no reconocido»

Todo se hace desde la carpeta del Detector, con el entorno virtual activado (`.\.venv\Scripts\Activate.ps1`) y tu `.env` de Neon.
Los datasets que ya entrenaste (Kaggle MRI, CT, Cheng) **no se tocan ni se vuelven a cargar**.

## 0. Qué cambió en el código
| Archivo | Cambio |
|---|---|
| `app/taxonomy.py` | Nueva clase **`otro_no_clasificado`** («Tumor de tipo no reconocido»). **No se entrena**: la asigna el modelo al predecir. No se puede usar para etiquetar. Función `evaluar_duda`. |
| `app/model.py` | Si hay zona sospechosa pero el modelo duda (confianza baja o dos tipos casi empatados), el tipo sale como `otro_no_clasificado`, sin grado ni malignidad inventados. Funciona con tu modelo ya entrenado, **sin reentrenar**. |
| `app/config.py` | Umbrales opcionales `UMBRAL_CONFIANZA` (0.60) y `UMBRAL_MARGEN` (0.15). |
| `app/conocimiento.py` | Texto del informe para ese caso. |
| `scripts/convertir_volumenes_png.py` | **Nuevo.** Convierte volúmenes NIfTI + máscara en pocos PNG por caso (metástasis y gliomas BraTS). |
| `datasets/adapters.py` | Nueva fuente `brainmetshare`. |
| `tests/test_basico.py` | Pruebas nuevas (33 pasan; sin torch/nibabel aquí). |

## 1. Actualizar la base (1 minuto)
```powershell
python -m scripts.init_db
```
Siembra `otro_no_clasificado` en `tipos_tumor` y la fuente `brainmetshare`. Es seguro repetirlo. **Hazlo antes de usar la API**: el tipo nuevo debe existir en la tabla o el guardado de la detección falla.

## 2. Metástasis (BrainMetShare, Stanford)
Carpeta de la descarga: `C:\Users\ALUMNO\Downloads\metastasis`. El archivo de más de 5 GB **no se sube a Neon**: solo se suben los PNG.

**2.1 Instalar lo necesario (si falta)**
```powershell
pip install nibabel
```
**2.2 Mirar qué hay dentro (no convierte nada)**
```powershell
python -m scripts.convertir_volumenes_png --root "C:\Users\ALUMNO\Downloads\metastasis" --listar
```
Debe decir que hay volúmenes NIfTI y cuántos tienen `seg/mask/label` en el nombre.
- Si dice «No hay NIfTI» (por ejemplo ves `.dcm` o `.png`), **pégame esa salida completa** y adapto el conversor.
- Si los NIfTI no se llaman `t1_gd`, `t1ce`, `gd`, `post` o `bravo`, pásalos en `--secuencia` (paso siguiente).

**2.3 Probar con 5 casos**
```powershell
python -m scripts.convertir_volumenes_png --root "C:\Users\ALUMNO\Downloads\metastasis" --destino "C:\datos\metastasis_png" --tipo metastasis_cerebral --limite 5
```
Abre `C:\datos\metastasis_png\imagenes` y **mira 5 o 6 PNG**: deben verse cortes de cerebro axiales con la lesión. Si salen girados o raros, avísame con una captura.

**2.4 Convertir todo**
```powershell
python -m scripts.convertir_volumenes_png --root "C:\Users\ALUMNO\Downloads\metastasis" --destino "C:\datos\metastasis_png" --tipo metastasis_cerebral
```
Al final imprime cuántos PNG hay, su peso (esperable: pocas decenas de MB) y dos avisos importantes:
- **Casos omitidos** (sin máscara, forma distinta…).
- **Cráneo:** si dice «SIN cráneo (skull-stripped)» y tus otros datasets sí lo tienen, el modelo podría aprender «sin cráneo = metástasis». Díselo a quien evalúe el modelo y revisa la matriz por clase tras entrenar.

**2.5 Ingestar**
```powershell
python -m scripts.ingest --adaptador manifest --root "C:\datos\metastasis_png" --manifest "C:\datos\metastasis_png\manifiesto.csv" --fuente-codigo brainmetshare
```
Cada caso queda como un `grupo_ref`: el entrenamiento separa por paciente.

## 3. Gliomas por grado (BraTS)
Cabe en Neon porque solo se guardan PNG (cientos de MB como mucho, no los 7 GB).
**3.1** Descarga BraTS 2020 (por ejemplo, el espejo de Kaggle `awsaf49/brats2020-training-data`). **Antes de seguir,** mira cómo vienen los archivos:
```powershell
python -m scripts.convertir_volumenes_png --root "C:\datos\BraTS2020" --listar
```
Si hay NIfTI (`*_t1ce.nii.gz` y `*_seg.nii.gz` por caso), sigue. Si son `.h5` u otra cosa, pégame la salida.
**3.2 `grados.csv`** con columnas `caso,grado` (LGG/HGG). Sale del `name_mapping.csv` de BraTS 2020 (comprueba nombres de columna al abrirlo).
**3.3 Convertir e ingestar**
```powershell
python -m scripts.convertir_volumenes_png --root "C:\datos\BraTS2020" --destino "C:\datos\brats_png" --tipo glioma --etiquetas-csv "C:\datos\grados.csv" --secuencia t1ce
python -m scripts.ingest --adaptador manifest --root "C:\datos\brats_png" --manifest "C:\datos\brats_png\manifiesto.csv" --fuente-codigo brats
```
Los gliomas de Cheng y Kaggle no traen grado: la cabeza de grado aprende **solo** de las imágenes de BraTS; el resto queda sin etiqueta (no se inventa).

## 4. Revisar que se cargó bien
```powershell
python -c "from app import db; c=db.cursor().__enter__(); c.execute(\"SELECT e.dataset_fuente, l.tipo_tumor, l.grado, count(*) n FROM estudios e JOIN etiquetas l ON l.estudio_id=e.id GROUP BY 1,2,3 ORDER BY 1,2,3\"); [print(dict(r)) for r in c.fetchall()]"
python -c "from app import db; c=db.cursor().__enter__(); c.execute(\"SELECT pg_size_pretty(sum(tam_bytes)) t FROM estudio_archivos\"); print(c.fetchone())"
```
La primera cuenta imágenes por fuente, tipo y grado; la segunda, el peso total guardado. También puedes mirar «Object storage» en la consola de Neon (límite de tu plan: 5 GB).

## 5. Reentrenar (solo MRI; la TC no cambia)
```powershell
python -m scripts.train --modalidad mri --epochs 10 --batch-size 32 --activar auto
python -m scripts.comparar --modalidad mri
```
Ahora `tipo` tendrá 5 clases (glioma, meningioma, pituitario, metástasis, sin tumor) y se activarán las cabezas de grado. Con `--activar auto` el modelo nuevo solo se activa si no empeora.
**Qué mirar en `COMPARACION_RESULTADOS.md`:**
- `recall` de `metastasis_cerebral` (no pasar por alto una metástasis es lo importante). Pocos casos → métrica inestable.
- Confusión entre `metastasis_cerebral` y `glioma`.
- Que `grado` tenga muestras (si dice «sin etiquetas», revisa el paso 3).

## 6. Probar «tumor no reconocido»
No requiere reentrenar: puedes probarlo ya con el modelo actual. Sube a `/predecir` una imagen cerebral con lesión poco típica (o una de otra modalidad) y busca en la respuesta `"clase": "otro_no_clasificado"` y `no_concluyente: true`.
- Sale demasiado seguido → **bájalos** (`UMBRAL_CONFIANZA=0.50`, `UMBRAL_MARGEN=0.10`).
- No sale nunca en casos dudosos → súbelos (`0.70` y `0.20`).
Se cambian en tu `.env` y en las variables de Render. Ojo: **sin zona sospechosa** (probablemente sano) nunca se convierte en tumor.

## 7. Subir a Render
Sube el código (`git add`, `commit`, `push` a la rama del Detector) y, si quieres, agrega los umbrales en Render. El modelo entrenado vive en Neon, así que Render lo toma solo.

## 8. Problemas frecuentes
| Síntoma | Solución |
|---|---|
| `Falta nibabel` | `pip install nibabel` |
| «No encontré casos» | Corre `--listar` y pásalo a `--secuencia` (nombres separados por comas) |
| «Casos omitidos: forma_distinta» | La máscara y la imagen no tienen la misma forma (otra secuencia/espacio). Prueba otra `--secuencia` |
| Error al ingestar: fuente no existe | Falta el paso 1 (`init_db`) |
| La detección no se guarda con `otro_no_clasificado` | Falta el paso 1 en la base que usa el backend (es la misma de Neon) |
| PNG girados o negros | Mándame una captura; la orientación es la misma que usa el servidor con NIfTI |

## 9. Lo que NO pude comprobar
- La carpeta de Stanford: no sé cómo se llaman sus archivos; por eso existe `--listar`.
- El conversor probado solo con volúmenes simulados (no tengo nibabel ni tus datos aquí).
- Qué tan bien funcionará la clase metástasis: depende de cuántos casos entren y de si hay sesgo por cráneo.
- Licencia de BrainMetShare: lee sus términos de uso antes de entrenar y cita la fuente.
