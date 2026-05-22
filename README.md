#  Reconocimiento de Placas Vehiculares
### YOLOv11 + EasyOCR | Python | Visión Artificial

> Sistema de detección y lectura automática de placas vehiculares colombianas en tiempo real usando visión artificial con fine-tuning sobre YOLOv11.

---

## Problema que Resuelve

En Colombia, la identificación manual de placas vehiculares genera ineficiencias en peajes, parqueaderos y sistemas de seguridad. Este sistema automatiza ese proceso usando un modelo YOLO entrenado con imágenes reales de placas colombianas, capaz de detectar y leer el número de placa en tiempo real desde webcam, video o imagen.

---

##  Arquitectura Técnica

```
Entrada (imagen / video / webcam)
         │
         ▼
  ┌─────────────┐
  │  YOLOv11n   │  ← Fine-tuning sobre dataset de placas colombianas
  │  (detección)│     Localiza la placa en la imagen (bounding box)
  └──────┬──────┘
         │ Recorte de la región de la placa
         ▼
  ┌─────────────┐
  │   EasyOCR   │  ← Lee el texto alfanumérico de la placa
  │   (OCR)     │     Preprocesamiento: escala ×2, contraste, brillo
  └──────┬──────┘
         │ Texto + Ciudad
         ▼
  Resultado final con bounding box + etiqueta
```

---

##  Métricas del Modelo

| Métrica     | Valor     |
|-------------|-----------|
| mAP@50      | **95.73%** |
| mAP@50-95   | **72.71%** |
| Precisión   | **99.93%** |
| Recall      | **86.36%** |
| F1-Score    | **92.61%** |
| Épocas entrenadas | 36 |
| Imágenes de entrenamiento | 213 |
| Dataset     | Placas Colombianas v4 (Roboflow) |

> Gráficas detalladas en `runs/placas/metricas/curvas_entrenamiento.png`
> Generadas con: `python metricas.py`

---

##  Estructura del Proyecto

```
yolo-main/
├── dataset/                       # Dataset de entrenamiento (Roboflow)
│   ├── train/images/              # 213 imágenes de entrenamiento
│   ├── valid/images/              # Imágenes de validación
│   ├── test/images/               # 5 imágenes de prueba
│   └── data.yaml                  # Configuración del dataset
├── runs/
│   └── placas/
│       ├── weights/
│       │   ├── best.pt            # ← Mejor modelo entrenado
│       │   └── last.pt
│       ├── results.csv            # Historial de métricas por época
│       └── metricas/              # Gráficas generadas
├── pruebas/                       # Imágenes y video de prueba
│   ├── prueba1.jpg
│   ├── prueba3.jpg
│   ├── prueba4.jpeg
│   └── placavideo.mp4
├── train.py                       # Entrenamiento del modelo
├── ocr_placas.py                  # Detección + OCR (script principal)
├── probar_modelo.py               # Prueba masiva sobre dataset de test
├── metricas.py                    # Generación de métricas y gráficas
├── iniciar.bat                    # Lanzador rápido (Windows)
├── requirements.txt               # Dependencias
└── README.md
```

---

##  Requisitos

- Python 3.11.x
- Windows 10/11
- Webcam (opcional, para modo en tiempo real)

---

##  Instalación

### 1. Clonar el repositorio
```bash
git clone <https://github.com/miguelarcila32/Yolo-proyecto.git>
cd yolo-main
```

### 2. Crear entorno virtual con Python 3.11
```bash
py -3.11 -m venv venv
```

### 3. Activar el entorno virtual
```bash
venv\Scripts\activate
```

### 4. Instalar dependencias
```bash
# Primero PyTorch (CPU)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Luego el resto
pip install numpy==1.26.4
pip install ultralytics roboflow opencv-python imutils easyocr pandas matplotlib
```

---

##  Uso

### Opción rápida — lanzador interactivo (Windows)
```bash
iniciar.bat
```

### Webcam en tiempo real
```bash
python ocr_placas.py --modelo runs/placas/weights/best.pt --fuente 0
```

### Imagen
```bash
python ocr_placas.py --modelo runs/placas/weights/best.pt --fuente pruebas\prueba1.jpg
```

### Video
```bash
python ocr_placas.py --modelo runs/placas/weights/best.pt --fuente pruebas\placavideo.mp4
```

### Probar sobre el dataset de test
```bash
python probar_modelo.py
```

### Generar métricas y gráficas
```bash
python metricas.py
```

---

##  Entrenamiento (opcional)

El modelo ya está entrenado en `runs/placas/weights/best.pt`. Si deseas reentrenar:

```bash
python train.py
```

Descarga automáticamente el dataset desde Roboflow y guarda el modelo en `runs/placas/weights/best.pt`.

---

## Controles

| Tecla | Acción |
|-------|--------|
| `Q`   | Salir  |
| `ESPACIO` | Siguiente imagen (modo test) |

---

## Tecnologías Usadas

| Componente              | Tecnología              |
|-------------------------|-------------------------|
| Detección de placas     | YOLOv11n (fine-tuning)  |
| Lectura de texto (OCR)  | EasyOCR                 |
| Procesamiento de imagen | OpenCV + imutils        |
| Dataset                 | Placas Colombianas v4 (Roboflow CC BY 4.0) |
| Entrenamiento           | PyTorch + Ultralytics   |
| Métricas                | Pandas + Matplotlib     |

---

## Autores

- Miguel Angel Arcila
- Nayeli Trujillo
- Simon Arce
