"""
Entrenamiento de detección de placas vehiculares con YOLOv11
Optimizado para uso local en VS Code (bajo consumo de RAM)
"""

import torch
from pathlib import Path
from roboflow import Roboflow
from ultralytics import YOLO


# ─────────────────────────────────────────
#  CONFIGURACIÓN  (edita aquí tus parámetros)
# ─────────────────────────────────────────
ROBOFLOW_API_KEY = "sDg1KI0vv29RUCORX3em"
WORKSPACE        = "juans-workspace-ekdes"
PROJECT          = "placas-colombianas-m67bd"
VERSION          = 4
DATASET_FORMAT   = "yolov8"

# Rutas locales
BASE_DIR         = Path(__file__).parent
DATASET_DIR      = BASE_DIR / "dataset"
RUNS_DIR         = BASE_DIR / "runs"

# Hiperparámetros
MODEL_SIZE       = "yolo11n.pt"
EPOCHS           = 50           # más épocas = mejor detección a distancia
IMG_SIZE         = 640          # resolución más alta detecta objetos pequeños
BATCH_SIZE       = 2            # bajo para no saturar RAM
WORKERS          = 2
DEVICE           = "0" if torch.cuda.is_available() else "cpu"
# ─────────────────────────────────────────


def buscar_data_yaml():
    yamls = list(DATASET_DIR.rglob("data.yaml"))
    return yamls[0] if yamls else None


def descargar_dataset():
    yaml_existente = buscar_data_yaml()
    if yaml_existente:
        print(f"✅ Dataset ya descargado.")
        print(f"   data.yaml encontrado en: {yaml_existente}")
        return yaml_existente

    print("📥 Descargando dataset desde Roboflow...")
    DATASET_DIR.mkdir(parents=True, exist_ok=True)

    rf      = Roboflow(api_key=ROBOFLOW_API_KEY)
    project = rf.workspace(WORKSPACE).project(PROJECT)
    version = project.version(VERSION)
    version.download(DATASET_FORMAT, location=str(DATASET_DIR))

    data_yaml = buscar_data_yaml()
    if data_yaml is None:
        raise FileNotFoundError(
            f"\n❌ No se encontró data.yaml dentro de '{DATASET_DIR}'.\n"
            f"   Descarga el dataset manualmente y descomprímelo en la carpeta dataset/"
        )

    print(f"✅ Dataset descargado.")
    print(f"   data.yaml encontrado en: {data_yaml}")
    return data_yaml


def entrenar(data_yaml):
    print(f"\n🚀 Iniciando entrenamiento")
    print(f"   Modelo : {MODEL_SIZE}")
    print(f"   Épocas : {EPOCHS}")
    print(f"   ImgSize: {IMG_SIZE}")
    print(f"   Batch  : {BATCH_SIZE}")
    print(f"   Device : {DEVICE}\n")

    model = YOLO(MODEL_SIZE)

    model.train(
        data      = str(data_yaml),
        epochs    = EPOCHS,
        imgsz     = IMG_SIZE,
        batch     = BATCH_SIZE,
        workers   = WORKERS,
        device    = DEVICE,
        project   = str(RUNS_DIR),
        name      = "placas",
        exist_ok  = True,
        # ── RAM ───────────────────────────────────
        cache     = False,
        amp       = True,
        patience  = 20,
        # ── Augmentación para detectar a distancia ─
        scale     = 0.5,    # zoom aleatorio simula distancia
        fliplr    = 0.5,    # volteo horizontal
        mosaic    = 1.0,    # combina 4 imágenes (más variedad)
        translate = 0.2,    # traslación aleatoria
        hsv_h     = 0.015,  # variación de color
        hsv_s     = 0.7,
        hsv_v     = 0.4,
        # ──────────────────────────────────────────
    )

    mejor_modelo = RUNS_DIR / "placas" / "weights" / "best.pt"
    print(f"\n✅ Entrenamiento completado.")
    print(f"   Mejor modelo guardado en: {mejor_modelo}")
    return mejor_modelo


if __name__ == "__main__":
    data_yaml    = descargar_dataset()
    mejor_modelo = entrenar(data_yaml)
