"""
Detección + OCR de Placas Vehiculares
YOLO para detección | EasyOCR para lectura de texto
Muestra: número de placa + ciudad
"""

import re
import sys
import cv2
import imutils
import argparse
import easyocr
from pathlib import Path
from ultralytics import YOLO


# ─────────────────────────────────────────
#  CONFIGURACIÓN
# ─────────────────────────────────────────
DEFAULT_MODEL   = "runs/placas/weights/best.pt"
CONF_THRESHOLD  = 0.05
IOU_THRESHOLD   = 0.4      # elimina cajas duplicadas
PADDING         = 15
DISPLAY_WIDTH   = 720
OCR_CADA_N      = 3
# ─────────────────────────────────────────

WHITELIST_PLACA  = re.compile(r'^[A-Z0-9]+$')
CIUDADES = {
    "BOGOTA", "MEDELLIN", "CALI", "BARRANQUILLA", "CARTAGENA",
    "BUCARAMANGA", "CUCUTA", "PEREIRA", "MANIZALES", "IBAGUE",
    "TUNJA", "ARMENIA", "VILLAVICENCIO", "PASTO", "MONTERIA",
    "SINCELEJO", "VALLEDUPAR", "SANTAMARTA", "NEIVA", "POPAYAN",
    "ZIPAQUIRA", "FACATATIVA", "SOACHA",
    "CHIA", "CAJICA", "ZIPACON", "FUSAGASUGA", "GIRARDOT"
}


def cargar_modelos(ruta_modelo: str):
    if not Path(ruta_modelo).exists():
        print(f"❌ Modelo no encontrado: {ruta_modelo}")
        sys.exit(1)
    print("🔄 Cargando YOLO...")
    model = YOLO(ruta_modelo)
    print("🔄 Cargando EasyOCR...")
    reader = easyocr.Reader(['en', 'es'], gpu=False, verbose=False)
    print("✅ Modelos listos\n")
    return model, reader


def leer_placa(reader, recorte_bgr):
    """Retorna (placa, ciudad) leídas del recorte."""
    try:
        img_rgb = cv2.cvtColor(recorte_bgr, cv2.COLOR_BGR2RGB)

        # Preprocesar para mejorar OCR
        img_rgb = cv2.resize(img_rgb, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        img_rgb = cv2.convertScaleAbs(img_rgb, alpha=1.5, beta=20)

        result_ocr = reader.readtext(img_rgb)
        if not result_ocr:
            return "", ""

        # Ordenar por posición vertical
        result_ocr_sorted = sorted(result_ocr, key=lambda r: r[0][0][1])

        placa  = ""
        ciudad = ""

        for deteccion in result_ocr_sorted:
            texto_raw  = deteccion[1].upper().strip()
            conf_ocr   = deteccion[2]

            if conf_ocr < 0.1:
                continue

            texto_limpio = re.sub(r'[^A-Z0-9]', '', texto_raw)
            texto_ciudad = re.sub(r'[^A-Z\s]', '', texto_raw).strip()

            # ¿Es número de placa? mínimo 6 caracteres
            if not placa and len(texto_limpio) >= 6 and WHITELIST_PLACA.fullmatch(texto_limpio):
                placa = texto_limpio[:7]

            # ¿Es ciudad? — busca coincidencia en lista
            elif not ciudad and len(texto_ciudad) >= 4 and texto_ciudad.replace(" ", "").isalpha():
                ciudad = texto_ciudad

        return placa, ciudad

    except Exception as e:
        print(f"❌ Error OCR: {e}")
        return "", ""


def dibujar_resultado(frame, x1, y1, x2, y2, placa: str, ciudad: str, conf: float):
    """Dos líneas: número de placa arriba, ciudad abajo."""
    ancho_placa = x2 - x1
    font_scale  = max(0.5, ancho_placa / 180)
    thickness   = max(1, int(font_scale * 2))

    label_placa  = placa  if placa  else f"{conf:.0%}"
    label_ciudad = ciudad if ciudad else ""

    (tw1, th1), _ = cv2.getTextSize(label_placa,  cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    (tw2, th2), _ = cv2.getTextSize(label_ciudad, cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.7, thickness)

    ancho_fondo = max(tw1, tw2) + 16
    alto_fondo  = th1 + th2 + 20

    # Fondo verde
    cv2.rectangle(frame, (x1, y1 - alto_fondo), (x1 + ancho_fondo, y1), (0, 200, 0), -1)

    # Línea 1: placa
    cv2.putText(frame, label_placa, (x1 + 6, y1 - th2 - 12),
                cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), thickness)

    # Línea 2: ciudad
    if label_ciudad:
        cv2.putText(frame, label_ciudad, (x1 + 6, y1 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.7, (0, 0, 0),
                    max(1, thickness - 1))

    # Borde verde
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)


def procesar_detecciones(frame, results, reader, ejecutar_ocr: bool, cache_texto: dict):
    for result in results:
        # NMS extra para eliminar cajas duplicadas
        boxes_filtradas = result.boxes

        index_plates = (boxes_filtradas.cls == 0).nonzero(as_tuple=True)[0]

        placas_vistas = []  # evitar dibujar la misma zona dos veces

        for idx in index_plates:
            conf = boxes_filtradas.conf[idx].item()
            if conf < CONF_THRESHOLD:
                continue

            xyxy   = boxes_filtradas.xyxy[idx].squeeze().tolist()
            x1, y1 = int(xyxy[0]), int(xyxy[1])
            x2, y2 = int(xyxy[2]), int(xyxy[3])

            # Saltar si esta zona ya fue procesada (duplicado)
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            duplicado = any(abs(cx - px) < 50 and abs(cy - py) < 50
                            for px, py in placas_vistas)
            if duplicado:
                continue
            placas_vistas.append((cx, cy))

            h, w     = frame.shape[:2]
            rx1, ry1 = max(0, x1 - PADDING), max(0, y1 - PADDING)
            rx2, ry2 = min(w, x2 + PADDING), min(h, y2 + PADDING)
            recorte  = frame[ry1:ry2, rx1:rx2]

            key = int(idx)
            if ejecutar_ocr and recorte.size > 0:
                placa, ciudad = leer_placa(reader, recorte)
                cache_texto[key] = (placa, ciudad)
                print(f"   🔍 Placa: {placa}  |  Ciudad: {ciudad}  (conf={conf:.2%})")
            else:
                placa, ciudad = cache_texto.get(key, ("", ""))

            dibujar_resultado(frame, x1, y1, x2, y2, placa, ciudad, conf)

    return frame


# ── IMAGEN ────────────────────────────────────────────────────────────────────
def modo_imagen(model, reader, ruta: str):
    imagen = cv2.imread(ruta)
    if imagen is None:
        print(f"❌ No se pudo leer: {ruta}")
        sys.exit(1)

    print(f"🖼  Procesando: {ruta}")
    results = model(imagen, conf=CONF_THRESHOLD, iou=IOU_THRESHOLD, verbose=False)
    procesar_detecciones(imagen, results, reader, ejecutar_ocr=True, cache_texto={})

    cv2.imshow("Reconocimiento de Placas — Q para salir",
               imutils.resize(imagen, width=DISPLAY_WIDTH))
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    print("✅ Listo.")


# ── VIDEO / WEBCAM ────────────────────────────────────────────────────────────
def modo_video(model, reader, fuente):
    cap = cv2.VideoCapture(fuente)
    if not cap.isOpened():
        print(f"❌ No se pudo abrir: {fuente}")
        sys.exit(1)

    es_webcam = isinstance(fuente, int)
    print(f"▶  {'Webcam' if es_webcam else 'Video'} — Q para salir")

    frame_num   = 0
    cache_texto = {}

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_num    += 1
        ejecutar_ocr  = (frame_num % OCR_CADA_N == 0)

        results = model(frame, conf=CONF_THRESHOLD, iou=IOU_THRESHOLD,
                        stream=True, verbose=False)
        frame   = procesar_detecciones(frame, results, reader, ejecutar_ocr, cache_texto)

        cv2.putText(frame, "Reconocimiento de Placas Vehiculares", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.imshow("Reconocimiento de Placas — Q para salir",
                   imutils.resize(frame, width=DISPLAY_WIDTH))

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("✅ Detección finalizada.")


# ── CLI ───────────────────────────────────────────────────────────────────────
def parse_args():
    parser = argparse.ArgumentParser(description="Detector + OCR de Placas Vehiculares")
    parser.add_argument("--modelo",  default=DEFAULT_MODEL)
    parser.add_argument("--fuente",  default="0",
                        help="Imagen, video o '0' para webcam")
    return parser.parse_args()


if __name__ == "__main__":
    args          = parse_args()
    model, reader = cargar_modelos(args.modelo)

    fuente = args.fuente
    if fuente.isdigit():
        modo_video(model, reader, int(fuente))
    elif fuente.lower().endswith((".mp4", ".avi", ".mov", ".mkv")):
        modo_video(model, reader, fuente)
    else:
        modo_imagen(model, reader, fuente)
