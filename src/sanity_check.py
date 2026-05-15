"""
Sanity-check скрипт для разбора формата MVTec 3D-AD.
Загружает несколько defect-сэмплов, проверяет формат XYZ TIFF, визуализирует
RGB / Depth / GT-mask / bbox для каждого и собирает общий montage.
"""

from pathlib import Path
import numpy as np
import tifffile
import cv2
import matplotlib.pyplot as plt
import matplotlib.patches as patches

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = PROJECT_ROOT / "data" / "extracted"
EXAMPLES_DIR = PROJECT_ROOT / "examples"
EXAMPLES_DIR.mkdir(exist_ok=True)
# дополнительный путь для итоговой сводки
SUMMARY_PATH = PROJECT_ROOT.parent / "sanity_check_summary.png"


def inspect_xyz(xyz_path: Path) -> np.ndarray:
    arr = tifffile.imread(str(xyz_path))
    print(f"  XYZ: shape={arr.shape}, dtype={arr.dtype}, min={arr.min():.4f}, max={arr.max():.4f}")
    return arr


def xyz_to_depth(xyz: np.ndarray):
    """Берём Z-канал как depth. Невалидные точки в MVTec 3D-AD = (0,0,0)."""
    z = xyz[..., 2].astype(np.float32)
    valid_mask = ~((xyz[..., 0] == 0) & (xyz[..., 1] == 0) & (xyz[..., 2] == 0))
    return z, valid_mask


def normalize_depth_for_view(depth: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Percentile-нормализация по валидным точкам для визуализации."""
    if valid_mask.sum() == 0:
        return np.zeros_like(depth, dtype=np.uint8)
    valid_z = depth[valid_mask]
    lo, hi = np.percentile(valid_z, [1, 99])
    norm = np.clip((depth - lo) / (hi - lo + 1e-6), 0, 1)
    norm[~valid_mask] = 0
    return (norm * 255).astype(np.uint8)


def mask_to_bboxes(mask: np.ndarray, min_area: int = 20):
    """Бинарная маска → список (x, y, w, h, area) для каждого connected component."""
    bin_mask = (mask > 127).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(bin_mask, connectivity=8)
    boxes = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area >= min_area:
            boxes.append((x, y, w, h, area))
    return boxes


def render_row(axes_row, category, defect, idx):
    sample_dir = DATA_ROOT / category / "test" / defect
    rgb_path = sample_dir / "rgb" / f"{idx}.png"
    xyz_path = sample_dir / "xyz" / f"{idx}.tiff"
    gt_path = sample_dir / "gt" / f"{idx}.png"

    print(f"\n[{category}/{defect}/{idx}]")
    rgb = cv2.cvtColor(cv2.imread(str(rgb_path)), cv2.COLOR_BGR2RGB)
    xyz = inspect_xyz(xyz_path)
    gt = cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE)
    print(f"  RGB:  shape={rgb.shape}, dtype={rgb.dtype}")
    print(f"  GT:   shape={gt.shape}, unique={np.unique(gt)[:5]}")

    depth, valid = xyz_to_depth(xyz)
    depth_view = normalize_depth_for_view(depth, valid)
    bboxes = mask_to_bboxes(gt)
    print(f"  bboxes (n={len(bboxes)}): {bboxes}")

    label = f"{category}/{defect}/{idx}"
    axes_row[0].imshow(rgb); axes_row[0].axis("off")
    axes_row[0].set_title(f"{label}\nRGB", fontsize=8)
    axes_row[1].imshow(depth_view, cmap="viridis"); axes_row[1].axis("off")
    axes_row[1].set_title(f"Depth (Z)  valid={valid.mean():.0%}", fontsize=8)
    axes_row[2].imshow(gt, cmap="gray"); axes_row[2].axis("off")
    axes_row[2].set_title(f"GT  ncomp={len(bboxes)}", fontsize=8)
    axes_row[3].imshow(rgb); axes_row[3].axis("off")
    for x, y, w, h, area in bboxes:
        rect = patches.Rectangle((x, y), w, h, linewidth=1.5, edgecolor="red", facecolor="none")
        axes_row[3].add_patch(rect)
    axes_row[3].set_title("RGB + bboxes", fontsize=8)


if __name__ == "__main__":
    samples = [
        ("cable_gland", "cut", "000"),
        ("cable_gland", "hole", "000"),
        ("cable_gland", "bent", "000"),
        ("dowel", "contamination", "000"),
        ("dowel", "cut", "000"),
        ("cookie", "crack", "000"),
        ("cookie", "hole", "000"),
        ("cookie", "combined", "000"),
    ]

    fig, axes = plt.subplots(len(samples), 4, figsize=(14, 3.2 * len(samples)))
    for i, (cat, defect, idx) in enumerate(samples):
        try:
            render_row(axes[i], cat, defect, idx)
        except Exception as e:
            print(f"  ERROR {cat}/{defect}/{idx}: {e}")
            for ax in axes[i]:
                ax.axis("off")
                ax.text(0.5, 0.5, f"ERROR\n{e}", ha="center", va="center", color="red", fontsize=8)

    plt.tight_layout()
    plt.savefig(SUMMARY_PATH, dpi=110, bbox_inches="tight")
    plt.savefig(EXAMPLES_DIR / "sanity_check_summary.png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(f"\n=== summary saved ===")
    print(f"  {SUMMARY_PATH}")
    print(f"  {EXAMPLES_DIR / 'sanity_check_summary.png'}")
