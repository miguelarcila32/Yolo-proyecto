@echo off
chcp 65001 >nul
title Reconocimiento de Placas Vehiculares

echo.
echo  ┌─────────────────────────────────────────────────┐
echo  │   RECONOCIMIENTO DE PLACAS VEHICULARES          │
echo  │   YOLOv11 + EasyOCR                             │
echo  └─────────────────────────────────────────────────┘
echo.

REM Activar entorno virtual si existe
if exist "venv\Scripts\activate.bat" (
    call venv\Scripts\activate.bat
    echo  [OK] Entorno virtual activado
) else (
    echo  [!] No se encontro el entorno virtual.
    echo      Ejecuta: py -3.11 -m venv venv
    echo      Luego:   pip install -r requirements.txt
    pause
    exit /b 1
)

echo.
echo  Elige el modo de ejecucion:
echo.
echo  [1] Webcam en tiempo real
echo  [2] Procesar imagen
echo  [3] Procesar video
echo  [4] Generar metricas del modelo
echo  [5] Salir
echo.
set /p opcion="  Opcion: "

if "%opcion%"=="1" (
    echo.
    echo  Iniciando webcam...
    python ocr_placas.py --modelo runs/placas/weights/best.pt --fuente 0
)

if "%opcion%"=="2" (
    echo.
    set /p ruta_img="  Ruta de la imagen (ej: pruebas\prueba1.jpg): "
    python ocr_placas.py --modelo runs/placas/weights/best.pt --fuente pruebas\prueba1.jpg
)

if "%opcion%"=="3" (
    echo.
    set /p ruta_vid="  Ruta del video (ej: pruebas\placavideo.mp4): "
    python ocr_placas.py --modelo runs/placas/weights/best.pt --fuente pruebas\placavideo.mp4
)

if "%opcion%"=="4" (
    echo.
    echo  Generando metricas...
    python metricas.py
)

if "%opcion%"=="5" (
    exit /b 0
)

echo.
pause
