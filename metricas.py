"""
Métricas del modelo de detección de Placas Vehiculares
======================================================
Genera automáticamente:
  1. Curvas de entrenamiento (loss, precisión, recall, mAP)
  2. F1-Score por época
  3. Resumen final de métricas en consola
  4. Validación del mejor modelo sobre el dataset de test

Uso:
    python metricas.py
    python metricas.py --modelo runs/placas/weights/best.pt
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use("Agg")          # sin GUI → compatible con servidores
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
from ultralytics import YOLO


# ─────────────────────────────────────────
#  RUTAS
# ─────────────────────────────────────────
BASE_DIR     = Path(__file__).parent
RESULTS_CSV  = BASE_DIR / "runs" / "placas" / "results.csv"
OUT_DIR      = BASE_DIR / "runs" / "placas" / "metricas"
DEFAULT_MODEL = BASE_DIR / "runs" / "placas" / "weights" / "best.pt"
DATA_YAML    = BASE_DIR / "dataset" / "data.yaml"
# ─────────────────────────────────────────


# ── Helpers ───────────────────────────────────────────────────────────────────

def _estilo():
    plt.rcParams.update({
        "figure.facecolor": "#0f0f0f",
        "axes.facecolor":   "#1a1a1a",
        "axes.edgecolor":   "#444",
        "axes.labelcolor":  "#ddd",
        "xtick.color":      "#aaa",
        "ytick.color":      "#aaa",
        "text.color":       "#eee",
        "grid.color":       "#333",
        "grid.linewidth":   0.6,
        "legend.facecolor": "#1a1a1a",
        "legend.edgecolor": "#555",
    })

COLORES = {
    "precision": "#00c8ff",
    "recall":    "#ff6b35",
    "map50":     "#39d353",
    "map50_95":  "#a78bfa",
    "f1":        "#fbbf24",
    "box_loss":  "#f87171",
    "cls_loss":  "#fb923c",
    "dfl_loss":  "#34d399",
}


# ── 1. CURVAS DE ENTRENAMIENTO ────────────────────────────────────────────────

def graficar_curvas(df: pd.DataFrame, out_dir: Path) -> None:
    """Genera un panel 2×3 con todas las curvas del entrenamiento."""
    _estilo()

    epocas = df["epoch"]

    fig = plt.figure(figsize=(18, 10))
    fig.suptitle("Curvas de Entrenamiento — Detección de Placas Vehiculares",
                 fontsize=16, fontweight="bold", color="#ffffff", y=1.01)

    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

    # ── Fila 1 ────────────────────────────────
    # 1) Loss de entrenamiento
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(epocas, df["train/box_loss"], color=COLORES["box_loss"],  label="Box Loss",  lw=1.8)
    ax1.plot(epocas, df["train/cls_loss"], color=COLORES["cls_loss"],  label="Cls Loss",  lw=1.8)
    ax1.plot(epocas, df["train/dfl_loss"], color=COLORES["dfl_loss"],  label="DFL Loss",  lw=1.8)
    ax1.set_title("Loss de Entrenamiento",  color="#ffffff")
    ax1.set_xlabel("Época"); ax1.set_ylabel("Loss")
    ax1.legend(fontsize=8); ax1.grid(True)

    # 2) Loss de validación
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(epocas, df["val/box_loss"], color=COLORES["box_loss"],  label="Box Loss",  lw=1.8)
    ax2.plot(epocas, df["val/cls_loss"], color=COLORES["cls_loss"],  label="Cls Loss",  lw=1.8)
    ax2.plot(epocas, df["val/dfl_loss"], color=COLORES["dfl_loss"],  label="DFL Loss",  lw=1.8)
    ax2.set_title("Loss de Validación", color="#ffffff")
    ax2.set_xlabel("Época"); ax2.set_ylabel("Loss")
    ax2.legend(fontsize=8); ax2.grid(True)

    # 3) mAP@50 y mAP@50-95
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.plot(epocas, df["metrics/mAP50(B)"],      color=COLORES["map50"],    label="mAP@50",      lw=2.0)
    ax3.plot(epocas, df["metrics/mAP50-95(B)"],   color=COLORES["map50_95"], label="mAP@50-95",   lw=2.0, ls="--")
    ax3.set_title("mAP (Mean Average Precision)", color="#ffffff")
    ax3.set_xlabel("Época"); ax3.set_ylabel("mAP")
    ax3.set_ylim(0, 1.05); ax3.legend(fontsize=8); ax3.grid(True)

    # ── Fila 2 ────────────────────────────────
    # 4) Precisión y Recall
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.plot(epocas, df["metrics/precision(B)"], color=COLORES["precision"], label="Precisión", lw=1.8)
    ax4.plot(epocas, df["metrics/recall(B)"],    color=COLORES["recall"],    label="Recall",    lw=1.8)
    ax4.set_title("Precisión y Recall", color="#ffffff")
    ax4.set_xlabel("Época"); ax4.set_ylabel("Valor")
    ax4.set_ylim(0, 1.05); ax4.legend(fontsize=8); ax4.grid(True)

    # 5) F1-Score por época
    prec = df["metrics/precision(B)"]
    rec  = df["metrics/recall(B)"]
    f1   = 2 * prec * rec / (prec + rec + 1e-9)

    ax5 = fig.add_subplot(gs[1, 1])
    ax5.plot(epocas, f1, color=COLORES["f1"], lw=2.2, label="F1-Score")
    ax5.set_title("F1-Score por Época", color="#ffffff")
    ax5.set_xlabel("Época"); ax5.set_ylabel("F1-Score")
    ax5.set_ylim(0, 1.05); ax5.legend(fontsize=8); ax5.grid(True)

    # 6) Resumen: mejor época
    mejor_idx = f1.idxmax()
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.axis("off")

    mejor_epoca    = int(df.loc[mejor_idx, "epoch"])
    mejor_prec     = float(df.loc[mejor_idx, "metrics/precision(B)"])
    mejor_rec      = float(df.loc[mejor_idx, "metrics/recall(B)"])
    mejor_map50    = float(df.loc[mejor_idx, "metrics/mAP50(B)"])
    mejor_map5095  = float(df.loc[mejor_idx, "metrics/mAP50-95(B)"])
    mejor_f1       = float(f1[mejor_idx])

    texto = (
        f"  MEJOR ÉPOCA: {mejor_epoca}\n\n"
        f"  Precisión  : {mejor_prec:.4f}   ({mejor_prec*100:.2f}%)\n"
        f"  Recall     : {mejor_rec:.4f}   ({mejor_rec*100:.2f}%)\n"
        f"  F1-Score   : {mejor_f1:.4f}   ({mejor_f1*100:.2f}%)\n"
        f"  mAP@50     : {mejor_map50:.4f}   ({mejor_map50*100:.2f}%)\n"
        f"  mAP@50-95  : {mejor_map5095:.4f}   ({mejor_map5095*100:.2f}%)\n"
    )

    ax6.text(0.05, 0.95, texto,
             transform=ax6.transAxes,
             fontsize=11, verticalalignment="top",
             fontfamily="monospace", color="#39d353",
             bbox=dict(boxstyle="round,pad=0.6", facecolor="#0d2818",
                       edgecolor="#39d353", linewidth=1.5))
    ax6.set_title("Resumen de Métricas", color="#ffffff")

    # Guardar
    out_dir.mkdir(parents=True, exist_ok=True)
    ruta = out_dir / "curvas_entrenamiento.png"
    fig.savefig(ruta, dpi=150, bbox_inches="tight", facecolor="#0f0f0f")
    plt.close(fig)
    print(f"  ✅ Curvas guardadas en: {ruta}")
    return mejor_epoca, mejor_prec, mejor_rec, mejor_f1, mejor_map50, mejor_map5095


# ── 2. VALIDACIÓN CON EL MEJOR MODELO ────────────────────────────────────────

def validar_modelo(ruta_modelo: Path, data_yaml: Path) -> None:
    """Ejecuta model.val() y guarda métricas detalladas."""
    if not ruta_modelo.exists():
        print(f"\n⚠  Modelo no encontrado ({ruta_modelo}), saltando validación.")
        return
    if not data_yaml.exists():
        print(f"\n⚠  data.yaml no encontrado ({data_yaml}), saltando validación.")
        return

    print(f"\n🔍 Validando modelo: {ruta_modelo}")
    model   = YOLO(str(ruta_modelo))
    metrics = model.val(
        data    = str(data_yaml),
        imgsz   = 640,
        conf    = 0.45,
        iou     = 0.6,
        verbose = False,
        plots   = True,          # guarda confusion_matrix, PR curve, etc.
        save_json = False,
    )

    print("\n📊 Métricas de validación (test set):")
    print(f"   Precisión   : {metrics.box.mp:.4f}  ({metrics.box.mp*100:.2f}%)")
    print(f"   Recall      : {metrics.box.mr:.4f}  ({metrics.box.mr*100:.2f}%)")
    print(f"   mAP@50      : {metrics.box.map50:.4f}  ({metrics.box.map50*100:.2f}%)")
    print(f"   mAP@50-95   : {metrics.box.map:.4f}  ({metrics.box.map*100:.2f}%)")

    prec = metrics.box.mp
    rec  = metrics.box.mr
    f1   = 2 * prec * rec / (prec + rec + 1e-9)
    print(f"   F1-Score    : {f1:.4f}  ({f1*100:.2f}%)")


# ── 3. RESUMEN EN CONSOLA ─────────────────────────────────────────────────────

def imprimir_resumen(mejor_epoca, prec, rec, f1, map50, map5095):
    borde = "═" * 52
    print(f"\n  ╔{borde}╗")
    print(f"  ║{'RESUMEN FINAL — DETECCIÓN DE PLACAS':^52}║")
    print(f"  ╠{borde}╣")
    print(f"  ║  {'Modelo base':<22}: YOLOv11n (fine-tuning)     ║")
    print(f"  ║  {'Dataset':<22}: Placas Colombianas       ║")
    print(f"  ║  {'Mejor época':<22}: {mejor_epoca:<28}║")
    print(f"  ╠{borde}╣")
    print(f"  ║  {'Precisión':<22}: {prec:.4f}  ({prec*100:.2f}%)          ║")
    print(f"  ║  {'Recall':<22}: {rec:.4f}  ({rec*100:.2f}%)          ║")
    print(f"  ║  {'F1-Score':<22}: {f1:.4f}  ({f1*100:.2f}%)          ║")
    print(f"  ║  {'mAP@50':<22}: {map50:.4f}  ({map50*100:.2f}%)          ║")
    print(f"  ║  {'mAP@50-95':<22}: {map5095:.4f}  ({map5095*100:.2f}%)          ║")
    print(f"  ╚{borde}╝\n")


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="Genera métricas y gráficas del modelo de detección de placas"
    )
    parser.add_argument(
        "--modelo",
        default=str(DEFAULT_MODEL),
        help=f"Ruta al modelo .pt  (default: {DEFAULT_MODEL})"
    )
    parser.add_argument(
        "--sin-validacion",
        action="store_true",
        help="Omite la validación con el modelo (solo genera curvas del CSV)"
    )
    return parser.parse_args()


# ── MAIN ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    args = parse_args()

    print("=" * 60)
    print("  MÉTRICAS — DETECCIÓN DE PLACAS VEHICULARES")
    print("=" * 60)

    # 1) Leer resultados del CSV
    if not RESULTS_CSV.exists():
        print(f"❌ No se encontró: {RESULTS_CSV}")
        print("   Entrena primero ejecutando: python train.py")
        sys.exit(1)

    df = pd.read_csv(RESULTS_CSV)
    df.columns = df.columns.str.strip()   # elimina espacios en cabecera
    print(f"\n✅ results.csv cargado: {len(df)} épocas registradas")

    # 2) Graficar curvas
    print("\n📈 Generando gráficas de entrenamiento...")
    mejor_epoca, prec, rec, f1, map50, map5095 = graficar_curvas(df, OUT_DIR)

    # 3) Resumen en consola
    imprimir_resumen(mejor_epoca, prec, rec, f1, map50, map5095)

    # 4) Validación con el modelo entrenado
    if not args.sin_validacion:
        validar_modelo(Path(args.modelo), DATA_YAML)

    print(f"\n📁 Todas las gráficas guardadas en: {OUT_DIR}")
    print("   (también revisa runs/placas/ para confusion_matrix, PR-curve, etc.)\n")
