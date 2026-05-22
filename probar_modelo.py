"""
Prueba del modelo entrenado sobre imágenes del dataset
Equivalente al bloque de predicción de Google Colab
"""

import cv2
import sys
import argparse
from pathlib import Path
from ultralytics import YOLO


# ─────────────────────────────────────────
#  CONFIGURACIÓN
# ─────────────────────────────────────────
DEFAULT_MODEL      = "runs/placas/weights/best.pt"
DEFAULT_TEST_IMGS  = "dataset/test/images"   # Carpeta de imágenes de prueba
CONF_THRESHOLD     = 0.45
IMG_SIZE           = 416
GUARDAR_RESULTADOS = True    # Guarda imágenes anotadas en runs/predict/
MOSTRAR_VENTANA    = True    # Muestra ventana con cv2 (pon False si no tienes GUI)
# ─────────────────────────────────────────


def cargar_modelo(ruta: str) -> YOLO:
    if not Path(ruta).exists():
        print(f"❌ Modelo no encontrado: {ruta}")
        print("   Entrena primero ejecutando: python train.py")
        sys.exit(1)
    print(f"✅ Modelo cargado: {ruta}\n")
    return YOLO(ruta)


def predecir_carpeta(model: YOLO, carpeta: str) -> None:
    carpeta = Path(carpeta)

    if not carpeta.exists():
        print(f"❌ Carpeta no encontrada: {carpeta}")
        print("   Verifica que el dataset esté descargado (python train.py lo descarga).")
        sys.exit(1)

    # Extensiones soportadas
    extensiones = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    imagenes    = sorted([p for p in carpeta.iterdir() if p.suffix.lower() in extensiones])

    if not imagenes:
        print(f"❌ No se encontraron imágenes en: {carpeta}")
        sys.exit(1)

    print(f"📂 Carpeta  : {carpeta}")
    print(f"🖼  Imágenes : {len(imagenes)} encontradas")
    print(f"{'─'*50}")

    # ── Inferencia sobre todas las imágenes ──────────
    resultados = model.predict(
        source   = str(carpeta),
        conf     = CONF_THRESHOLD,
        imgsz    = IMG_SIZE,
        save     = GUARDAR_RESULTADOS,
        save_txt = GUARDAR_RESULTADOS,
        stream   = True,        # ← Procesa una a una (ahorra RAM)
        verbose  = False,
    )

    total_detecciones = 0

    for i, r in enumerate(resultados):
        nombre    = Path(r.path).name
        n_placas  = len(r.boxes)
        total_detecciones += n_placas

        print(f"[{i+1:>3}/{len(imagenes)}] {nombre:<40} → {n_placas} placa(s) detectada(s)")

        # Detalle por cada detección
        for box in r.boxes:
            clase     = model.names[int(box.cls)]
            confianza = float(box.conf)
            coords    = box.xyxy[0].tolist()
            print(f"            • {clase}  conf={confianza:.2%}  bbox={[round(c,1) for c in coords]}")

        # Mostrar ventana imagen a imagen
        if MOSTRAR_VENTANA:
            img_anotada = r.plot()                        # numpy array BGR
            cv2.imshow(f"Detección — {nombre}  (ESPACIO=siguiente  Q=salir)", img_anotada)

            key = cv2.waitKey(0) & 0xFF
            if key == ord("q"):
                print("\n⏹  Saliste antes de terminar.")
                break

    cv2.destroyAllWindows()

    print(f"\n{'─'*50}")
    print(f"✅ Total detecciones : {total_detecciones} en {len(imagenes)} imágenes")
    if GUARDAR_RESULTADOS:
        print(f"💾 Imágenes anotadas guardadas en: runs/predict/")


# ── CLI ───────────────────────────────────
def parse_args():
    parser = argparse.ArgumentParser(description="Prueba del detector de placas")
    parser.add_argument(
        "--modelo",
        default=DEFAULT_MODEL,
        help=f"Ruta al modelo .pt  (default: {DEFAULT_MODEL})"
    )
    parser.add_argument(
        "--imagenes",
        default=DEFAULT_TEST_IMGS,
        help=f"Carpeta con imágenes de prueba  (default: {DEFAULT_TEST_IMGS})"
    )
    parser.add_argument(
        "--sin-ventana",
        action="store_true",
        help="Desactiva la ventana visual (útil en servidores sin GUI)"
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.sin_ventana:
        MOSTRAR_VENTANA = False

    model = cargar_modelo(args.modelo)
    predecir_carpeta(model, args.imagenes)
