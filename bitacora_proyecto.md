# UAO-Neumonia — Bitácora del proyecto

Resumen de lo trabajado hasta hoy: qué se hizo, qué errores aparecieron y cómo se
solucionaron, y qué queda pendiente para continuar.

---

## 1. Estado actual (resumen rápido)

✅ Repositorio clonado y ambiente `uv` funcionando
✅ Código modularizado en 6 archivos según lo pedido en clase
✅ La interfaz gráfica abre y carga imágenes DICOM correctamente
✅ Los errores de compatibilidad de TensorFlow/Keras ya están resueltos
⏳ **Pendiente:** conseguir el archivo correcto del modelo (`WilhemNet86.h5`) para
poder probar la predicción completa (clase + probabilidad + heatmap Grad-CAM)

---

## 2. Pasos ya completados

### 2.1 Entorno y clonación
- Repo clonado en: `Desktop\VAMOS A APRENDER!!!\DESARROLLO DE PROYECTOS CON IA\UAO-Neumonia`
- Python 3.11.15 instalado y fijado con `uv python pin 3.11` (el sistema tenía 3.13 por defecto)
- Proyecto inicializado con `uv init --no-readme`
- Dependencias instaladas con `uv add`: `pyautogui pillow tkcap pydicom img2pdf opencv-python matplotlib pandas tensorflow python-xlib`
- Se verificó que todas las librerías importan correctamente dentro del entorno `uv`

### 2.2 Modularización del código
Se dividió el `detector_neumonia.py` original (monolítico) en 6 archivos, siguiendo
la arquitectura propuesta en el `README.md` del repo y en la tabla de la clase:

| Archivo | Contenido |
|---|---|
| `read_img.py` | Lectura de imágenes DICOM/JPG, conversión a arreglo numpy |
| `preprocess_img.py` | Resize 512×512, escala de grises, CLAHE, normalización, tensor |
| `load_model.py` | Carga del modelo entrenado (`model_fun()`) |
| `grad_cam.py` | Generación del heatmap Grad-CAM |
| `integrator.py` | Integra los módulos anteriores y retorna (clase, probabilidad, heatmap) |
| `detector_neumonia.py` | Solo la interfaz gráfica (Tkinter), llama a `integrator.predict()` |

### 2.3 Pruebas realizadas
- La app abre correctamente (ventana de Tkinter con todos los botones y campos)
- "Cargar Imagen" funciona: se probó con una radiografía DICOM, se visualizó
  correctamente y se activó el botón "Predecir"
- Se probó "Predecir" con dos modelos distintos para diagnosticar el pipeline
  (ver sección de errores)

---

## 3. Errores encontrados y solucionados (en orden cronológico)

### 3.1 Errores del código original (antes de modularizar)
Diagnosticados corriendo el `detector_neumonia.py` original tal como está en GitHub:

| Error | Causa | Dónde se solucionó |
|---|---|---|
| `NameError: name 'tf' is not defined` | Nunca se importaba `tensorflow` | `load_model.py` / `grad_cam.py` |
| `K` no definida | Nunca se importaba `keras.backend` | Resuelto al reescribir `grad_cam.py` (ver 3.3) |
| `dicom` no definida | Nunca se importaba `pydicom` | `read_img.py` |
| `model_fun()` no definida | La función nunca existía en el código original | `load_model.py` |
| `Image.ANTIALIAS` | Eliminado en Pillow moderno | `detector_neumonia.py` (se usa `Image.LANCZOS`) |
| Bug: siempre leía como DICOM | `load_img_file()` ignoraba la extensión elegida | `detector_neumonia.py` (ahora distingue `.dcm` vs resto) |

(Detalle completo en `errores_proyecto_original.md`, ya compartido antes.)

### 3.2 Archivo del modelo faltante
- `WilhemNet86.h5` **no está incluido en el repositorio de GitHub** y no hay link
  de descarga en el README — hay que conseguirlo con el profesor / material de clase.
- Se probó temporalmente con `conv_MLP_84.h5` (mencionado en una línea comentada
  del código original, y en la diapositiva de la clase que pide ignorarlo en
  `.gitignore` junto con `WilhemNet86.h5`) para poder seguir diagnosticando el
  resto del pipeline mientras se consigue el archivo correcto.

### 3.3 Incompatibilidades de versión (Keras 3 / TensorFlow actual)
Al intentar predecir con `conv_MLP_84.h5`, aparecieron 2 errores de compatibilidad
entre el código original (escrito para una versión antigua de Keras/TF) y las
versiones actuales instaladas:

**a) `ValueError: Invalid value for argument 'reduction'. Received: reduction=auto`**
- Causa: el modelo se guardó con una versión antigua de Keras, donde `"auto"` era
  un valor válido para la función de pérdida; Keras 3 ya no lo reconoce.
- Solución: cargar el modelo con `compile=False` en `load_model.py` (solo carga
  arquitectura + pesos, sin reconstruir el optimizador/pérdida).

**b) `RuntimeError: tf.data.Dataset only supports Python-style iteration in eager mode...`**
- Causa: `tf.compat.v1.disable_eager_execution()` (necesario para el estilo antiguo
  `K.gradients()` de Grad-CAM) entraba en conflicto con `model.predict()`, que en
  las versiones actuales de Keras sí necesita modo eager.
- Solución: se reescribió por completo `grad_cam.py` usando `tf.GradientTape()`
  (la forma moderna y recomendada de calcular gradientes en TensorFlow), y se quitó
  la línea `disable_eager_execution()` de `detector_neumonia.py`. Esto hace que
  Grad-CAM y `model.predict()` puedan convivir sin conflicto.

---

## 4. Pendiente para continuar mañana

1. **Conseguir `WilhemNet86.h5`** con el profesor o en el material de la clase 2
   (junto con la presentación que detalla los 5 módulos). Colocarlo en la raíz de
   `UAO-Neumonia`.
2. **Volver a probar "Predecir"** con `WilhemNet86.h5` una vez se consiga —
   confirmar que sí tiene la capa `conv10_thisone` que usa `grad_cam.py` (si el
   modelo `conv_MLP_84.h5` fallaba ahí, sabremos que sí eran incompatibles y que
   el archivo correcto resuelve ese punto).
3. **Agregar ambos `.h5` al `.gitignore`** (pedido explícito de la diapositiva
   "Entrega Proyecto"), si no se ha hecho todavía:
   ```powershell
   Add-Content .gitignore "`nconv_MLP_84.h5`nWilhemNet86.h5"
   ```
4. Una vez la predicción funcione de punta a punta, probar también los botones
   **"Guardar"** (genera `historial.csv`) y **"PDF"** (genera el reporte), que
   todavía no se han probado.
5. Revisar la carpeta `src` que `uv init` generó automáticamente dentro del
   proyecto — confirmar si se está usando o si conviene eliminarla para evitar
   confusión con la estructura plana de archivos que usa este proyecto.

---

## 5. Archivos del proyecto (estado actual)

```
UAO-Neumonia/
├── .venv/                          ← ambiente virtual (uv, Python 3.11)
├── .python-version                 ← fija Python 3.11 para el proyecto
├── .gitignore
├── pyproject.toml                  ← generado por uv init / uv add
├── uv.lock
├── requirements.txt                ← original del repo (ya no se usa directamente)
├── README.md                       ← original del repo
├── Dockerfile                      ← original del repo
├── errores_proyecto_original.md    ← diagnóstico del código original
├── detector_neumonia.py            ← interfaz gráfica (modificado)
├── read_img.py                     ← nuevo
├── preprocess_img.py               ← nuevo
├── load_model.py                   ← nuevo
├── grad_cam.py                     ← nuevo (reescrito con GradientTape)
├── integrator.py                   ← nuevo
└── conv_MLP_84.h5 / WilhemNet86.h5 ← pendientes (no se suben a git)
```
