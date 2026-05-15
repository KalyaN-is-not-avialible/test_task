"""
01_data_preparation.py — конвертация MVTec 3D-AD в YOLO-формат с RGB+Depth.

Pipeline:
    1. Сканирование data/extracted/<cat>/test/<defect>/ → реестр defect-сэмплов
    2. Stratified split per (category, defect) → train/val/test (70/15/15)
    3. Per-category depth-статистики (percentile lo/hi) считаются ТОЛЬКО на train
       (избегаем data leakage)
    4. Resize до TARGET_SIZE (RGB lanczos, mask nearest, depth nearest)
    5. Z-канал из XYZ TIFF → percentile-clip + min-max → uint16 PNG
    6. Mask → YOLO bbox (connected components, нормализация в [0, 1])
    7. Save → data/yolo/{train,val,test}/{images,depth,labels}/
    8. Generate configs/data_rgb.yaml и configs/data_rgbd.yaml

Запуск:
    python 01_data_preparation.py
    python 01_data_preparation.py --target-size 640 --debug-viz 10 --seed 42
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import tifffile
import yaml
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent
EXTRACTED_DIR = PROJECT_ROOT / "data" / "extracted"
YOLO_DIR = PROJECT_ROOT / "data" / "yolo"
CONFIGS_DIR = PROJECT_ROOT / "configs"
EXAMPLES_DIR = PROJECT_ROOT / "examples" / "data_prep"


@dataclass
class Sample:
    category: str
    defect: str           # "cut", "hole", ...
    idx: str              # "000", "001", ...
    rgb_path: Path
    xyz_path: Path
    gt_path: Path

    @property
    def class_name(self) -> str:
        return f"{self.category}_{self.defect}"

    @property
    def stem(self) -> str:
        return f"{self.category}_{self.defect}_{self.idx}"


# -------------------- I/O --------------------

def scan_defect_samples(extracted_root: Path) -> list[Sample]:
    """Обход <cat>/test/<defect>/ — собираем все defect-сэмплы (good пропускаем)."""
    samples: list[Sample] = []
    if not extracted_root.exists():
        raise FileNotFoundError(f"{extracted_root} not found")

    for cat_dir in sorted(extracted_root.iterdir()):
        if not cat_dir.is_dir():
            continue
        test_dir = cat_dir / "test"
        if not test_dir.exists():
            continue
        for defect_dir in sorted(test_dir.iterdir()):
            if not defect_dir.is_dir() or defect_dir.name == "good":
                continue
            rgb_dir = defect_dir / "rgb"
            xyz_dir = defect_dir / "xyz"
            gt_dir = defect_dir / "gt"
            if not (rgb_dir.exists() and xyz_dir.exists() and gt_dir.exists()):
                continue
            for rgb_path in sorted(rgb_dir.glob("*.png")):
                idx = rgb_path.stem
                xyz_path = xyz_dir / f"{idx}.tiff"
                gt_path = gt_dir / f"{idx}.png"
                if not (xyz_path.exists() and gt_path.exists()):
                    continue
                samples.append(Sample(
                    category=cat_dir.name,
                    defect=defect_dir.name,
                    idx=idx,
                    rgb_path=rgb_path,
                    xyz_path=xyz_path,
                    gt_path=gt_path,
                ))
    return samples


# -------------------- split --------------------

def stratified_split(
    samples: list[Sample],
    train_frac: float,
    val_frac: float,
    seed: int,
) -> tuple[list[Sample], list[Sample], list[Sample]]:
    """Стратифицированный split по (category, defect).
    Гарантирует, что в каждом split'е есть представители каждого класса."""
    rng = random.Random(seed)
    by_class: dict[str, list[Sample]] = defaultdict(list)
    for s in samples:
        by_class[s.class_name].append(s)

    train, val, test = [], [], []
    for class_name, group in by_class.items():
        rng.shuffle(group)
        n = len(group)
        n_train = max(1, int(round(n * train_frac)))
        n_val = max(1, int(round(n * val_frac)))
        # обеспечим min 1 в test
        if n_train + n_val >= n:
            n_train = max(1, n - 2)
            n_val = 1
        train.extend(group[:n_train])
        val.extend(group[n_train:n_train + n_val])
        test.extend(group[n_train + n_val:])
    return train, val, test


# -------------------- depth --------------------

def xyz_to_depth(xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Z-канал + valid mask. Невалидные точки = (0,0,0)."""
    z = xyz[..., 2].astype(np.float32)
    valid = ~((xyz[..., 0] == 0) & (xyz[..., 1] == 0) & (xyz[..., 2] == 0))
    return z, valid


def compute_depth_stats(
    train_samples: list[Sample],
    lo_pct: float = 1.0,
    hi_pct: float = 99.0,
) -> dict[str, tuple[float, float]]:
    """Per-category percentile-границы на train-валидных точках.
    Считаем единые статистики на категорию (не на сэмпл) — стабильнее."""
    by_cat: dict[str, list[np.ndarray]] = defaultdict(list)
    for s in tqdm(train_samples, desc="depth stats", ncols=80):
        xyz = tifffile.imread(str(s.xyz_path))
        z, valid = xyz_to_depth(xyz)
        if valid.sum() > 0:
            # сэмплируем не больше 5000 валидных значений на изображение
            valid_z = z[valid]
            if valid_z.size > 5000:
                idx = np.random.default_rng(0).choice(valid_z.size, 5000, replace=False)
                valid_z = valid_z[idx]
            by_cat[s.category].append(valid_z)

    stats: dict[str, tuple[float, float]] = {}
    for cat, arrays in by_cat.items():
        all_z = np.concatenate(arrays)
        lo, hi = np.percentile(all_z, [lo_pct, hi_pct])
        stats[cat] = (float(lo), float(hi))
        print(f"  depth_stats[{cat}] = lo={lo:.4f}, hi={hi:.4f}")
    return stats


def normalize_depth(
    depth: np.ndarray,
    valid: np.ndarray,
    lo: float,
    hi: float,
) -> np.ndarray:
    """[lo, hi] clip + min-max → float32 in [0, 1]. Невалидные = 0."""
    norm = np.clip((depth - lo) / (hi - lo + 1e-6), 0.0, 1.0)
    norm[~valid] = 0.0
    return norm.astype(np.float32)


# -------------------- mask → bbox --------------------

def mask_to_yolo_bboxes(
    mask: np.ndarray,
    class_id: int,
    img_w: int,
    img_h: int,
    min_area_px: int,
) -> list[tuple[int, float, float, float, float]]:
    """Бинаризация → connected components → YOLO bbox (normalized x_c, y_c, w, h)."""
    bin_mask = (mask > 127).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(bin_mask, connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < min_area_px:
            continue
        xc = (x + w / 2) / img_w
        yc = (y + h / 2) / img_h
        ww = w / img_w
        hh = h / img_h
        out.append((class_id, xc, yc, ww, hh))
    return out


# -------------------- save --------------------

def save_sample(
    sample: Sample,
    split: str,
    class_id: int,
    target_size: int,
    depth_lo: float,
    depth_hi: float,
    out_root: Path,
    min_area_px: int,
) -> int:
    """Возвращает количество боксов записанных в labels (0 = пропускаем sample)."""
    rgb = cv2.imread(str(sample.rgb_path))  # BGR
    xyz = tifffile.imread(str(sample.xyz_path))
    gt = cv2.imread(str(sample.gt_path), cv2.IMREAD_GRAYSCALE)

    # 1) resize
    rgb_r = cv2.resize(rgb, (target_size, target_size), interpolation=cv2.INTER_LANCZOS4)
    gt_r = cv2.resize(gt, (target_size, target_size), interpolation=cv2.INTER_NEAREST)
    # depth: ресайзим Z-канал и valid-mask по отдельности (NN)
    z, valid = xyz_to_depth(xyz)
    z_r = cv2.resize(z, (target_size, target_size), interpolation=cv2.INTER_NEAREST)
    valid_r = cv2.resize(valid.astype(np.uint8), (target_size, target_size),
                         interpolation=cv2.INTER_NEAREST).astype(bool)
    depth_norm = normalize_depth(z_r, valid_r, depth_lo, depth_hi)

    # 2) bboxes
    bboxes = mask_to_yolo_bboxes(gt_r, class_id, target_size, target_size, min_area_px)
    if not bboxes:
        return 0  # вырожденный сэмпл, пропускаем

    # 3) save
    img_dir = out_root / split / "images"
    depth_dir = out_root / split / "depth"
    label_dir = out_root / split / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    depth_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    cv2.imwrite(str(img_dir / f"{sample.stem}.png"), rgb_r)
    # depth as uint16 PNG (preserves precision)
    depth_u16 = (depth_norm * 65535.0).astype(np.uint16)
    cv2.imwrite(str(depth_dir / f"{sample.stem}.png"), depth_u16)
    with open(label_dir / f"{sample.stem}.txt", "w") as f:
        for cid, xc, yc, w, h in bboxes:
            f.write(f"{cid} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n")
    return len(bboxes)


# -------------------- yaml --------------------

def write_data_yaml(
    class_names: list[str],
    yolo_root: Path,
    out_path: Path,
    modality: str,
):
    """data.yaml для ultralytics. modality ∈ {rgb, rgbd} — пока хранится в комментарии."""
    data = {
        "path": str(yolo_root.resolve()),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "names": {i: name for i, name in enumerate(class_names)},
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        f.write(f"# generated by 01_data_preparation.py\n")
        f.write(f"# modality: {modality}\n")
        f.write(f"# rgbd: depth-PNG лежит рядом, в train/depth/, val/depth/, test/depth/\n")
        yaml.safe_dump(data, f, sort_keys=False, default_flow_style=False)


# -------------------- debug viz --------------------

def render_debug_viz(samples: list[Sample], n: int, out_dir: Path,
                     class_to_id: dict[str, int], depth_stats, target_size, min_area_px):
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches

    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(123)
    pick = rng.sample(samples, min(n, len(samples)))
    for s in pick:
        rgb = cv2.cvtColor(cv2.imread(str(s.rgb_path)), cv2.COLOR_BGR2RGB)
        xyz = tifffile.imread(str(s.xyz_path))
        gt = cv2.imread(str(s.gt_path), cv2.IMREAD_GRAYSCALE)

        rgb_r = cv2.resize(rgb, (target_size, target_size), interpolation=cv2.INTER_LANCZOS4)
        gt_r = cv2.resize(gt, (target_size, target_size), interpolation=cv2.INTER_NEAREST)
        z, valid = xyz_to_depth(xyz)
        z_r = cv2.resize(z, (target_size, target_size), interpolation=cv2.INTER_NEAREST)
        valid_r = cv2.resize(valid.astype(np.uint8), (target_size, target_size),
                             interpolation=cv2.INTER_NEAREST).astype(bool)
        lo, hi = depth_stats[s.category]
        depth_norm = normalize_depth(z_r, valid_r, lo, hi)

        cid = class_to_id[s.class_name]
        bboxes = mask_to_yolo_bboxes(gt_r, cid, target_size, target_size, min_area_px)

        fig, ax = plt.subplots(1, 4, figsize=(14, 3.6))
        ax[0].imshow(rgb_r); ax[0].set_title(s.stem); ax[0].axis("off")
        ax[1].imshow(depth_norm, cmap="viridis"); ax[1].set_title("Depth (norm)"); ax[1].axis("off")
        ax[2].imshow(gt_r, cmap="gray"); ax[2].set_title("GT mask"); ax[2].axis("off")
        ax[3].imshow(rgb_r); ax[3].set_title(f"YOLO bboxes (cid={cid})"); ax[3].axis("off")
        for cid_, xc, yc, ww, hh in bboxes:
            x = (xc - ww / 2) * target_size
            y = (yc - hh / 2) * target_size
            ax[3].add_patch(patches.Rectangle((x, y), ww * target_size, hh * target_size,
                                              linewidth=1.5, edgecolor="red", facecolor="none"))
        plt.tight_layout()
        plt.savefig(out_dir / f"{s.stem}.png", dpi=100, bbox_inches="tight")
        plt.close(fig)


# -------------------- main --------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--target-size", type=int, default=512)
    p.add_argument("--train-frac", type=float, default=0.70)
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--min-area-px", type=int, default=20,
                   help="Минимальная площадь bbox в пикселях после resize")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--debug-viz", type=int, default=0,
                   help="N случайных сэмплов с bbox в examples/data_prep/")
    p.add_argument("--clean", action="store_true",
                   help="Удалить data/yolo/ перед запуском")
    args = p.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    if args.clean and YOLO_DIR.exists():
        print(f"[clean] removing {YOLO_DIR}")
        shutil.rmtree(YOLO_DIR)

    print(f"[scan] {EXTRACTED_DIR}")
    samples = scan_defect_samples(EXTRACTED_DIR)
    print(f"  total defect samples: {len(samples)}")

    # классы
    class_names = sorted({s.class_name for s in samples})
    class_to_id = {name: i for i, name in enumerate(class_names)}
    print(f"  classes ({len(class_names)}): {class_names}")

    # split
    train, val, test = stratified_split(samples, args.train_frac, args.val_frac, args.seed)
    print(f"[split] train={len(train)} val={len(val)} test={len(test)}")

    # depth stats — только на train
    print("[depth] computing per-category stats from TRAIN split")
    depth_stats = compute_depth_stats(train)

    # save
    saved = {"train": 0, "val": 0, "test": 0}
    skipped = {"train": 0, "val": 0, "test": 0}
    for split_name, split_samples in [("train", train), ("val", val), ("test", test)]:
        print(f"[save] {split_name}: {len(split_samples)} samples")
        for s in tqdm(split_samples, desc=split_name, ncols=80):
            cid = class_to_id[s.class_name]
            lo, hi = depth_stats[s.category]
            n_box = save_sample(s, split_name, cid, args.target_size, lo, hi,
                                YOLO_DIR, args.min_area_px)
            if n_box > 0:
                saved[split_name] += 1
            else:
                skipped[split_name] += 1

    print(f"[done] saved: {saved}, skipped: {skipped}")

    # configs
    write_data_yaml(class_names, YOLO_DIR, CONFIGS_DIR / "data_rgb.yaml", "rgb")
    write_data_yaml(class_names, YOLO_DIR, CONFIGS_DIR / "data_rgbd.yaml", "rgbd")
    print(f"[yaml] wrote configs/data_rgb.yaml + data_rgbd.yaml")

    # дамп статистик для воспроизводимости
    meta = {
        "target_size": args.target_size,
        "split": {"train": args.train_frac, "val": args.val_frac,
                  "test": 1 - args.train_frac - args.val_frac},
        "seed": args.seed,
        "min_area_px": args.min_area_px,
        "classes": class_names,
        "depth_stats": {k: list(v) for k, v in depth_stats.items()},
        "counts": {"saved": saved, "skipped": skipped},
    }
    with open(YOLO_DIR / "_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[meta] {YOLO_DIR / '_meta.json'}")

    if args.debug_viz > 0:
        print(f"[viz] rendering {args.debug_viz} samples → {EXAMPLES_DIR}")
        render_debug_viz(samples, args.debug_viz, EXAMPLES_DIR,
                         class_to_id, depth_stats, args.target_size, args.min_area_px)


if __name__ == "__main__":
    main()
