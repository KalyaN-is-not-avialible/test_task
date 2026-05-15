"""Генерирует 03_evaluate.ipynb. Запускается один раз вручную."""
import json
from pathlib import Path


def code(src: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src}


def md(src: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": src}


cells = [
    md("""# 03 — Evaluation: RGB vs RGB-D на test split

Загружаем 2 чекпоинта, прогоняем `model.val(split="test")` для обеих фаз,
строим сравнительную таблицу + per-class AP + side-by-side визуализации.

| Phase | Чекпоинт | Что показывает |
|-------|----------|----------------|
| 1 | `runs/full/phase1_rgb/weights/best.pt` | RGB baseline |
| 2 | `runs/full/phase2_rgbd_early/weights/best.pt` | RGB-D early fusion (4-channel) |

Test split: **44 сэмпла** (стратифицированный, 12 классов)."""),

    code("""%load_ext autoreload
%autoreload 2"""),

    code("""# ---- imports & paths ----
import os, sys, json, time, random
from pathlib import Path

PROJECT_ROOT = Path.cwd()
if PROJECT_ROOT.name == "notebooks":
    PROJECT_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import torch
import cv2
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from ultralytics import YOLO

from src.rgbd_training import DetectionValidatorRGBD, predict_rgbd

DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
DATA_YAML = str(PROJECT_ROOT / "configs" / "data_rgb.yaml")
RUNS_ROOT = PROJECT_ROOT / "runs" / "full"
EVAL_ROOT = PROJECT_ROOT / "runs" / "eval"
EXAMPLES_DIR = PROJECT_ROOT / "examples" / "eval"
EXAMPLES_DIR.mkdir(parents=True, exist_ok=True)

CK_RGB  = RUNS_ROOT / "phase1_rgb"        / "weights" / "best.pt"
CK_RGBD = RUNS_ROOT / "phase2_rgbd_early" / "weights" / "best.pt"

print(f"device      : {DEVICE}")
print(f"phase1 ckpt : {CK_RGB}  exists={CK_RGB.exists()}")
print(f"phase2 ckpt : {CK_RGBD} exists={CK_RGBD.exists()}")
assert CK_RGB.exists() and CK_RGBD.exists(), \"Чекпоинты не найдены — запусти 02_train_model.ipynb\""""),

    md("""## 1. Test-split metrics через `model.val()`

Для Phase 2 передаём кастомный `DetectionValidatorRGBD`, который грузит depth-канал
и собирает HxWx4 батчи. Все val-артефакты (confusion matrix, PR/F1 curves, val_batch*) ultralytics сохранит автоматически в `runs/eval/{phase1_test, phase2_test}/`."""),

    code("""# ---- Phase 1 (RGB) val на test ----
print("=== Phase 1 RGB — val on test ===")
m1 = YOLO(str(CK_RGB))
metrics_rgb = m1.val(
    data=DATA_YAML,
    split="test",
    project=str(EVAL_ROOT),
    name="phase1_test",
    device=DEVICE,
    imgsz=640,
    plots=True,
    save_json=False,
    exist_ok=True,
    verbose=False,
)
print(f"mAP@0.5      = {metrics_rgb.box.map50:.4f}")
print(f"mAP@0.5:0.95 = {metrics_rgb.box.map:.4f}")
print(f"precision    = {metrics_rgb.box.mp:.4f}")
print(f"recall       = {metrics_rgb.box.mr:.4f}")"""),

    code("""# ---- Phase 2 (RGB-D) val на test ----
print("=== Phase 2 RGB-D — val on test (4-channel) ===")
m2 = YOLO(str(CK_RGBD))
metrics_rgbd = m2.val(
    data=DATA_YAML,
    split="test",
    project=str(EVAL_ROOT),
    name="phase2_test",
    device=DEVICE,
    imgsz=640,
    plots=True,
    save_json=False,
    exist_ok=True,
    verbose=False,
    validator=DetectionValidatorRGBD,
)
print(f"mAP@0.5      = {metrics_rgbd.box.map50:.4f}")
print(f"mAP@0.5:0.95 = {metrics_rgbd.box.map:.4f}")
print(f"precision    = {metrics_rgbd.box.mp:.4f}")
print(f"recall       = {metrics_rgbd.box.mr:.4f}")"""),

    md("""## 2. Сравнительная таблица: RGB vs RGB-D

mAP@0.5, mAP@0.5:0.95, precision, recall, F1 (mean) — с абсолютной и относительной дельтой.
Главный вывод задания: **RGB-D > RGB** должен подтвердиться по mAP."""),

    code("""def f1_mean(box):
    p, r = float(box.mp), float(box.mr)
    return 2 * p * r / (p + r + 1e-9)

def summarize(box):
    return dict(
        mAP50=float(box.map50),
        mAP5095=float(box.map),
        precision=float(box.mp),
        recall=float(box.mr),
        f1=f1_mean(box),
    )

s1 = summarize(metrics_rgb.box)
s2 = summarize(metrics_rgbd.box)

rows = []
for k in ["mAP50", "mAP5095", "precision", "recall", "f1"]:
    a, b = s1[k], s2[k]
    delta_abs = b - a
    delta_rel = (b - a) / a * 100 if a > 0 else 0.0
    rows.append({
        "metric": k,
        "RGB": round(a, 4),
        "RGB-D": round(b, 4),
        "Δ abs": round(delta_abs, 4),
        "Δ rel %": round(delta_rel, 1),
    })

df_summary = pd.DataFrame(rows)
print(df_summary.to_string(index=False))

EVAL_ROOT.mkdir(parents=True, exist_ok=True)
(EVAL_ROOT / "summary_test.json").write_text(json.dumps({"rgb": s1, "rgbd": s2, "table": rows}, indent=2))
print(f\"\\nsaved → {EVAL_ROOT / 'summary_test.json'}\")"""),

    md("""## 3. Per-class AP по 12 классам

Где depth особенно помог, где — нет. Гипотеза: геометрические дефекты
(`bent`, `crack`, `cut`) выигрывают сильнее текстурных (`contamination`)."""),

    code("""# ---- per-class AP таблица ----
names = metrics_rgb.names  # {idx: class_name}

def per_class_ap(box, names):
    \"\"\"box.ap_class_index → реальные индексы классов с GT.\"\"\"
    out = {}
    if len(box.ap_class_index) == 0:
        return out
    ap50 = box.ap50
    ap   = box.ap
    p    = box.p
    r    = box.r
    for i, c in enumerate(box.ap_class_index):
        out[int(c)] = dict(
            ap50=float(ap50[i]),
            ap5095=float(ap[i]),
            p=float(p[i]),
            r=float(r[i]),
        )
    return out

pc1 = per_class_ap(metrics_rgb.box, names)
pc2 = per_class_ap(metrics_rgbd.box, names)

rows = []
for cid in sorted(names.keys()):
    a = pc1.get(cid, {})
    b = pc2.get(cid, {})
    rows.append({
        "id": cid,
        "class": names[cid],
        "AP50_RGB": round(a.get("ap50", 0.0), 3),
        "AP50_RGBD": round(b.get("ap50", 0.0), 3),
        "Δ AP50": round(b.get("ap50", 0.0) - a.get("ap50", 0.0), 3),
        "AP_RGB": round(a.get("ap5095", 0.0), 3),
        "AP_RGBD": round(b.get("ap5095", 0.0), 3),
        "Δ AP": round(b.get("ap5095", 0.0) - a.get("ap5095", 0.0), 3),
    })
df_perclass = pd.DataFrame(rows)
print(df_perclass.to_string(index=False))
df_perclass.to_csv(EVAL_ROOT / "per_class_ap.csv", index=False)
print(f\"\\nsaved → {EVAL_ROOT / 'per_class_ap.csv'}\")"""),

    code("""# ---- bar chart per-class AP50 ----
fig, ax = plt.subplots(figsize=(13, 5))
x = np.arange(len(df_perclass))
w = 0.4
ax.bar(x - w/2, df_perclass["AP50_RGB"], w, label="RGB", color="#4C78A8")
ax.bar(x + w/2, df_perclass["AP50_RGBD"], w, label="RGB-D", color="#F58518")
ax.set_xticks(x)
ax.set_xticklabels(df_perclass["class"], rotation=45, ha="right")
ax.set_ylabel("AP@0.5")
ax.set_title("Per-class AP@0.5: RGB vs RGB-D (test split)")
ax.legend()
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
out = EXAMPLES_DIR / "per_class_ap50.png"
plt.savefig(out, dpi=120, bbox_inches="tight")
plt.show()
print(f\"saved → {out}\")"""),

    md("""## 4. Визуализация confusion matrix

Ultralytics уже сохранил `confusion_matrix.png` и `confusion_matrix_normalized.png`
в `runs/eval/{phase1_test, phase2_test}/`. Просто отображаем."""),

    code("""from PIL import Image

cm1 = EVAL_ROOT / "phase1_test" / "confusion_matrix_normalized.png"
cm2 = EVAL_ROOT / "phase2_test" / "confusion_matrix_normalized.png"

fig, ax = plt.subplots(1, 2, figsize=(16, 7))
for a, p, title in [(ax[0], cm1, "RGB"), (ax[1], cm2, "RGB-D")]:
    if p.exists():
        a.imshow(Image.open(p))
        a.set_title(title)
    else:
        a.text(0.5, 0.5, f"missing: {p.name}", ha="center", va="center")
    a.axis("off")
plt.tight_layout()
out = EXAMPLES_DIR / "confusion_matrix_compare.png"
plt.savefig(out, dpi=120, bbox_inches="tight")
plt.show()
print(f\"saved → {out}\")"""),

    md("""## 5. Side-by-side prediction grid

12 случайных test-сэмплов (фиксированный seed). На каждом ряду:
**RGB image | GT boxes | RGB prediction | RGB-D prediction**.
На одних и тех же сэмплах видно, где depth-канал даёт прирост."""),

    code("""# ---- собираем test sample registry ----
test_img_dir = PROJECT_ROOT / "data" / "yolo" / "test" / "images"
test_lbl_dir = PROJECT_ROOT / "data" / "yolo" / "test" / "labels"
test_dep_dir = PROJECT_ROOT / "data" / "yolo" / "test" / "depth"

samples = sorted(test_img_dir.glob("*.png"))
rng = random.Random(42)
picks = rng.sample(samples, min(12, len(samples)))
print(f\"{len(samples)} test samples; viz {len(picks)}\")"""),

    code("""# ---- helpers: GT loader + draw ----
def load_gt_boxes(label_path, w, h):
    if not label_path.exists():
        return []
    out = []
    for line in label_path.read_text().strip().splitlines():
        parts = line.split()
        cid, xc, yc, ww, hh = int(parts[0]), *map(float, parts[1:])
        x1 = (xc - ww/2) * w
        y1 = (yc - hh/2) * h
        x2 = (xc + ww/2) * w
        y2 = (yc + hh/2) * h
        out.append((cid, x1, y1, x2, y2))
    return out

def draw_boxes(ax, img_rgb, boxes_xyxycc, names, color, title):
    \"\"\"boxes_xyxycc: list of (cid, x1, y1, x2, y2) или (x1,y1,x2,y2,conf,cls).\"\"\"
    ax.imshow(img_rgb)
    ax.set_title(title, fontsize=9)
    ax.axis("off")
    for b in boxes_xyxycc:
        if len(b) == 5:
            cid, x1, y1, x2, y2 = b
            label = names[cid]
        else:
            x1, y1, x2, y2, cf, cls = b
            cid = int(cls)
            label = f\"{names[cid]} {cf:.2f}\"
        ax.add_patch(mpatches.Rectangle(
            (x1, y1), x2-x1, y2-y1,
            linewidth=1.4, edgecolor=color, facecolor="none"
        ))
        ax.text(x1, max(y1-3, 0), label, fontsize=6,
                color="white", bbox=dict(facecolor=color, alpha=0.7, pad=1, edgecolor="none"))"""),

    code("""# ---- run inference + render grid ----
n = len(picks)
fig, axs = plt.subplots(n, 4, figsize=(15, 3.4 * n))
if n == 1:
    axs = axs[None, :]

for i, img_path in enumerate(picks):
    stem = img_path.stem
    rgb_bgr = cv2.imread(str(img_path))
    rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    depth_path = test_dep_dir / f\"{stem}.png\"
    label_path = test_lbl_dir / f\"{stem}.txt\"

    gt = load_gt_boxes(label_path, w, h)

    res1 = m1.predict(str(img_path), imgsz=640, conf=0.25, iou=0.7, verbose=False)[0]
    boxes1 = []
    if res1.boxes is not None and len(res1.boxes) > 0:
        xyxy = res1.boxes.xyxy.cpu().numpy()
        cf   = res1.boxes.conf.cpu().numpy()
        cls  = res1.boxes.cls.cpu().numpy()
        for j in range(len(xyxy)):
            boxes1.append((float(xyxy[j,0]), float(xyxy[j,1]), float(xyxy[j,2]),
                           float(xyxy[j,3]), float(cf[j]), int(cls[j])))

    arr2 = predict_rgbd(m2, img_path, depth_path, imgsz=640, conf=0.25, iou=0.7)
    boxes2 = [tuple(arr2[j].tolist()) for j in range(arr2.shape[0])]

    # depth viz
    d = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
    if d.dtype == np.uint16:
        d_show = (d / 256).astype(np.uint8)
    else:
        d_show = d

    axs[i,0].imshow(rgb); axs[i,0].set_title(f\"{stem}  (RGB)\", fontsize=9); axs[i,0].axis(\"off\")
    draw_boxes(axs[i,1], rgb, gt, names, \"#2ca02c\", f\"GT ({len(gt)} box)\")
    draw_boxes(axs[i,2], rgb, boxes1, names, \"#4C78A8\", f\"RGB pred ({len(boxes1)})\")
    draw_boxes(axs[i,3], rgb, boxes2, names, \"#F58518\", f\"RGB-D pred ({len(boxes2)})\")

plt.tight_layout()
out = EXAMPLES_DIR / "predictions_side_by_side.png"
plt.savefig(out, dpi=110, bbox_inches="tight")
plt.show()
print(f\"saved → {out}\")"""),

    md("""## 6. Анализ trade-off precision↑ vs recall↓

В val-метриках full run RGB-D показал precision↑ но recall↓ относительно RGB.
Проверим, сохраняется ли паттерн на test split, и оценим причину."""),

    code("""print(\"=== Precision / Recall trade-off (test split) ===\")
print(f\"             RGB     RGB-D    Δ\")
print(f\"precision   {s1['precision']:.4f}  {s2['precision']:.4f}   {s2['precision']-s1['precision']:+.4f}\")
print(f\"recall      {s1['recall']:.4f}  {s2['recall']:.4f}   {s2['recall']-s1['recall']:+.4f}\")
print(f\"f1          {s1['f1']:.4f}  {s2['f1']:.4f}   {s2['f1']-s1['f1']:+.4f}\")
print()
print(\"Интерпретация:\")
if s2['precision'] > s1['precision'] and s2['recall'] < s1['recall']:
    print(\"  RGB-D даёт более УВЕРЕННЫЕ детекции (precision↑) ценой пропуска части\")
    print(\"  слабых аномалий (recall↓). Depth-канал помогает отбрасывать ложные\")
    print(\"  гипотезы там, где геометрия объекта не подтверждает дефект.\")
elif s2['recall'] > s1['recall']:
    print(\"  RGB-D ловит больше дефектов (recall↑) — depth раскрыл аномалии,\")
    print(\"  невидимые в RGB.\")
else:
    print(\"  Симметричное улучшение P и R.\")"""),

    md("""## 7. Финальная сводка

Все артефакты:

- `runs/eval/phase1_test/` — val метрики + confusion matrix Phase 1 на test
- `runs/eval/phase2_test/` — val метрики + confusion matrix Phase 2 на test
- `runs/eval/summary_test.json` — структурированные метрики
- `runs/eval/per_class_ap.csv` — per-class таблица
- `examples/eval/per_class_ap50.png` — bar chart
- `examples/eval/confusion_matrix_compare.png` — side-by-side CM
- `examples/eval/predictions_side_by_side.png` — 12 примеров

В `README.md` подтягиваем эти изображения + сводную таблицу из `summary_test.json`."""),

    code("""print(\"=== Eval artifacts ===\")
for p in [
    EVAL_ROOT / \"phase1_test\",
    EVAL_ROOT / \"phase2_test\",
    EVAL_ROOT / \"summary_test.json\",
    EVAL_ROOT / \"per_class_ap.csv\",
    EXAMPLES_DIR / \"per_class_ap50.png\",
    EXAMPLES_DIR / \"confusion_matrix_compare.png\",
    EXAMPLES_DIR / \"predictions_side_by_side.png\",
]:
    mark = \"✅\" if p.exists() else \"❌\"
    print(f\"  {mark} {p.relative_to(PROJECT_ROOT)}\")"""),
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

OUT = Path(__file__).resolve().parent.parent / "03_evaluate.ipynb"
OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
print(f"wrote → {OUT}  ({OUT.stat().st_size} bytes)")
