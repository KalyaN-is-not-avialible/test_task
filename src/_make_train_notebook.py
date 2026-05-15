"""Генерирует 02_train_model.ipynb. Запускается один раз вручную."""
import json
from pathlib import Path


def code(src: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src}


def md(src: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": src}


cells = [
    md("""# 02 — Training: RGB vs RGB-D

Сравнение двух подходов в одном пайплайне:

| Phase | Модель | Input | Что показывает |
|-------|--------|-------|----------------|
| 1 | YOLO11n RGB baseline | 3-channel BGR | Чистый RGB-результат, baseline |
| 2 | YOLO11n early fusion | 4-channel (RGB + Depth) | Прирост от добавления depth-канала |

Главная цель — **показать монотонный прирост `mAP/F1` при добавлении depth**.

**Smoke test** (`SMOKE_TEST = True`): img=320, batch=4, epochs=2 — проверка пайплайна на CPU.
**Full run** (`SMOKE_TEST = False`): img=512, batch=8, epochs=40, patience=10."""),

    code("""%load_ext autoreload
%autoreload 2"""),

    code("""# ---- imports & paths ----
import os, sys, json, time
from pathlib import Path

PROJECT_ROOT = Path.cwd()
if PROJECT_ROOT.name == "notebooks":
    PROJECT_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
from ultralytics import YOLO
from src.rgbd_training import DetectionTrainerRGBD

DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
print(f"torch       : {torch.__version__}")
print(f"device      : {DEVICE}")
print(f"project root: {PROJECT_ROOT}")"""),

    code("""# ---- config ----
SMOKE_TEST = False  # True = быстрый прогон (2 эпохи, img=320) для проверки кода

if SMOKE_TEST:
    HP = dict(epochs=2, imgsz=320, batch=4, patience=0, workers=2)
    EXT_EPOCHS = 2
    TAG = "smoke"
else:
    HP = dict(epochs=80, imgsz=640, batch=8, patience=15, workers=2)
    EXT_EPOCHS = 40   # сколько дополнительных эпох в extension-ячейках (отдельно от HP)
    TAG = "full"

DATA_YAML = str(PROJECT_ROOT / "configs" / "data_rgb.yaml")
RUNS_ROOT = PROJECT_ROOT / "runs" / TAG

print(f"mode  : {TAG}")
print(f"hp    : {HP}")
print(f"data  : {DATA_YAML}")
print(f"runs/ : {RUNS_ROOT}")"""),

    md("""## Phase 1 — RGB baseline

Стандартный `YOLO11n` на RGB-изображениях. Никаких модификаций — pure ultralytics."""),

    code("""# ---- Phase 1: RGB baseline ----
PH1_DIR = RUNS_ROOT / "phase1_rgb"
if (PH1_DIR / "weights" / "last.pt").exists():
    print(f"⏭️  Phase 1 уже обучен ({PH1_DIR}) — пропускаю. Для дотренировки используй ячейку 'Phase 1 — Extension'.")
    results_rgb = None
else:
    print("\\n=== Phase 1: RGB baseline ===")
    t0 = time.time()
    model_rgb = YOLO("yolo11s.pt")  # COCO-pretrained → transfer learning (head перестроится под nc=12)
    results_rgb = model_rgb.train(
        data=DATA_YAML,
        project=str(RUNS_ROOT),
        name="phase1_rgb",
        device=DEVICE,
        plots=True,
        save=True,
        exist_ok=True,
        **HP,
    )
    print(f"phase1 done in {(time.time()-t0)/60:.1f} min")"""),

    md("""## Phase 1 — Extension (continue from last.pt for more epochs)

Если Phase 1 был обучен на меньшее число эпох и метрики ещё росли — эта ячейка
загружает `runs/full/phase1_rgb/weights/last.pt` и тренирует ещё `HP['epochs']`
эпох в новой папке `runs/full/phase1_rgb_ext/` (не перезаписывая первые)."""),

    code("""# ---- Phase 1 extension ----
LAST_RGB = RUNS_ROOT / "phase1_rgb" / "weights" / "last.pt"
if LAST_RGB.exists():
    print(f"\\n=== Phase 1 extension (warmstart from {LAST_RGB}) ===")
    t0 = time.time()
    model_rgb_ext = YOLO(str(LAST_RGB))
    results_rgb_ext = model_rgb_ext.train(
        data=DATA_YAML,
        project=str(RUNS_ROOT),
        name="phase1_rgb_ext",
        device=DEVICE,
        plots=True, save=True, exist_ok=True,
        **{**HP, "epochs": EXT_EPOCHS},
    )
    print(f"phase1_ext done in {(time.time()-t0)/60:.1f} min")
else:
    print(f"⚠️  {LAST_RGB} не найден — пропусти эту ячейку или запусти Phase 1 сначала")
    results_rgb_ext = None"""),

    md("""## Phase 2 — RGB-D Early Fusion (4-channel input)

Кастомный `DetectionTrainerRGBD` использует `YOLOMultimodalDataset` (HxWx4 = BGR+Depth)
и патчит первый Conv2d модели с in_channels=3 на 4 (4-й канал init = mean RGB weights)."""),

    code("""# ---- Phase 2: RGB-D Early Fusion ----
PH2_DIR = RUNS_ROOT / "phase2_rgbd_early"
if (PH2_DIR / "weights" / "last.pt").exists():
    print(f"⏭️  Phase 2 уже обучен ({PH2_DIR}) — пропускаю. Для дотренировки используй ячейку 'Phase 2 — Extension'.")
    results_rgbd = None
else:
    print("\\n=== Phase 2: RGB-D Early Fusion ===")
    t0 = time.time()
    model_rgbd = YOLO("yolo11s.pt")  # pretrained → patch первого Conv2d с 3→4 каналов сохранит RGB-init
    results_rgbd = model_rgbd.train(
        data=DATA_YAML,
        project=str(RUNS_ROOT),
        name="phase2_rgbd_early",
        device=DEVICE,
        plots=True,
        save=True,
        exist_ok=True,
        trainer=DetectionTrainerRGBD,
        **HP,
    )
    print(f"phase2 done in {(time.time()-t0)/60:.1f} min")"""),

    md("""## Phase 2 — Extension (опционально)

Аналогично Phase 1: если 80 эпох недостаточно, загружаем `phase2_rgbd_early/weights/last.pt`
и продолжаем."""),

    code("""# ---- Phase 2 extension ----
LAST_RGBD = RUNS_ROOT / "phase2_rgbd_early" / "weights" / "last.pt"
if LAST_RGBD.exists():
    print(f"\\n=== Phase 2 extension (warmstart from {LAST_RGBD}) ===")
    t0 = time.time()
    model_rgbd_ext = YOLO(str(LAST_RGBD))
    results_rgbd_ext = model_rgbd_ext.train(
        data=DATA_YAML,
        project=str(RUNS_ROOT),
        name="phase2_rgbd_early_ext",
        device=DEVICE,
        plots=True, save=True, exist_ok=True,
        trainer=DetectionTrainerRGBD,
        **{**HP, "epochs": EXT_EPOCHS},
    )
    print(f"phase2_ext done in {(time.time()-t0)/60:.1f} min")
else:
    print(f"⚠️  {LAST_RGBD} не найден — пропусти эту ячейку или запусти Phase 2 сначала")
    results_rgbd_ext = None"""),

    md("""## Сводка — метрики двух фаз

Сравнение по `mAP@0.5`, `mAP@0.5:0.95`, `precision`, `recall`.
Если запускались extension'ы — берём best из (initial, ext).
Подробный анализ (per-class AP, error analysis, визуализации) — в `03_evaluate.ipynb`."""),

    code("""# ---- summary + резолвер «какой best.pt использовать» ----
import pandas as pd

def best_from_csv(run_dir):
    \"\"\"Читаем results.csv и возвращаем строку с лучшим mAP@0.5.\"\"\"
    csv = run_dir / "results.csv"
    if not csv.exists():
        return None
    df = pd.read_csv(csv)
    df.columns = [c.strip() for c in df.columns]
    best = df.loc[df["metrics/mAP50(B)"].idxmax()]
    return {
        "run": run_dir.name,
        "weights": str((run_dir / "weights" / "best.pt").resolve()),
        "epoch": int(best["epoch"]),
        "mAP50": round(float(best["metrics/mAP50(B)"]), 4),
        "mAP50-95": round(float(best["metrics/mAP50-95(B)"]), 4),
        "precision": round(float(best["metrics/precision(B)"]), 4),
        "recall": round(float(best["metrics/recall(B)"]), 4),
    }

# Все существующие runs по фазам
phase_runs = {
    "phase1_rgb": ["phase1_rgb", "phase1_rgb_ext"],
    "phase2_rgbd_early": ["phase2_rgbd_early", "phase2_rgbd_early_ext"],
}

rows = []
final = {}  # phase → лучший run по mAP50
for phase, run_names in phase_runs.items():
    candidates = [best_from_csv(RUNS_ROOT / r) for r in run_names]
    candidates = [c for c in candidates if c is not None]
    if not candidates:
        continue
    rows.extend(candidates)
    best = max(candidates, key=lambda c: c["mAP50"])
    final[phase] = best

df = pd.DataFrame(rows)
print("=== ALL RUNS ===")
print(df.to_string(index=False))
print()
print("=== FINAL MODELS (для 03_evaluate.ipynb) ===")
for phase, info in final.items():
    print(f"  {phase}: {info['run']}  mAP50={info['mAP50']}  → {info['weights']}")

out = RUNS_ROOT / "summary_train.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps({"all_runs": rows, "final": final}, indent=2))
print(f"\\nsaved → {out}")"""),
]


nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3 (defect-detection-rgbd)",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python",
            "version": "3.11.5"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

OUT = Path(__file__).resolve().parent.parent / "02_train_model.ipynb"
OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
print(f"wrote → {OUT}  ({OUT.stat().st_size} bytes)")
