"""
Кастомный Dataset / Trainer / Validator для Phase 2 (RGB-D early fusion).

Phase 1 (RGB baseline) — стандартный ultralytics, этот модуль не нужен.

Phase 2 (RGB-D early fusion, 4-channel input):
    YOLOMultimodalDataset    — возвращает HxWx4 (BGR + Depth)
    DetectionTrainerRGBD     — использует этот dataset + патчит первый
                                Conv2d модели с 3 → 4 in_channels (init
                                4-го канала = mean RGB weights)
    DetectionValidatorRGBD   — val/eval на 4-канальных входах (для test split)
    predict_rgbd             — ручной 4-канальный forward для визуализаций
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

from ultralytics.data.dataset import YOLODataset
from ultralytics.models.yolo.detect import DetectionTrainer, DetectionValidator
from ultralytics.utils.nms import non_max_suppression


# ---------- depth I/O ----------

def _load_depth_uint8(depth_path: Path) -> np.ndarray:
    """uint16 PNG depth → uint8 HxW. Нормализация уже сделана при препроцессинге."""
    d = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
    if d is None:
        raise FileNotFoundError(f"depth not found: {depth_path}")
    if d.dtype == np.uint16:
        d = (d / 256).astype(np.uint8)
    return d


# ---------- Phase 2: early fusion 4-channel ----------

class YOLOMultimodalDataset(YOLODataset):
    """HxWx4 = (BGR + Depth). Depth берётся из <split>/depth/<basename>.png."""

    def load_image(self, i, rect_mode=True):
        im, hw0, hw = super().load_image(i, rect_mode=rect_mode)
        # im: HxWx3 BGR (уже после ресайза)
        im_path = Path(self.im_files[i])
        depth_path = im_path.parent.parent / "depth" / im_path.name
        depth = _load_depth_uint8(depth_path)
        if depth.shape[:2] != im.shape[:2]:
            depth = cv2.resize(depth, (im.shape[1], im.shape[0]),
                               interpolation=cv2.INTER_NEAREST)
        rgbd = np.dstack([im, depth[..., None]])
        return rgbd, hw0, hw


def _patch_first_conv_to_4ch(model: nn.Module) -> None:
    """Найти первый Conv2d с in_channels=3 и заменить на in_channels=4.
    4-й канал init = mean(RGB weights) — стандартная практика для RGB-D."""
    target_parent = None
    target_name = None
    target = None
    for parent in model.modules():
        for name, child in parent.named_children():
            if isinstance(child, nn.Conv2d) and child.in_channels == 3 and target is None:
                target = child
                target_parent = parent
                target_name = name
                break
        if target is not None:
            break
    if target is None:
        raise RuntimeError("Не нашли первый Conv2d с in_channels=3")

    new = nn.Conv2d(
        in_channels=4,
        out_channels=target.out_channels,
        kernel_size=target.kernel_size,
        stride=target.stride,
        padding=target.padding,
        dilation=target.dilation,
        groups=target.groups,
        bias=target.bias is not None,
        padding_mode=target.padding_mode,
    )
    with torch.no_grad():
        new.weight[:, :3] = target.weight
        new.weight[:, 3:4] = target.weight.mean(dim=1, keepdim=True)
        if target.bias is not None:
            new.bias.copy_(target.bias)
    setattr(target_parent, target_name, new)


class DetectionTrainerRGBD(DetectionTrainer):
    """Trainer с 4-канальным input'ом (RGB+Depth, early fusion)."""

    def build_dataset(self, img_path, mode="train", batch=None):
        gs = max(int(self.model.stride.max() if self.model else 0), 32)
        return YOLOMultimodalDataset(
            img_path=img_path,
            imgsz=self.args.imgsz,
            batch_size=batch,
            augment=mode == "train",
            hyp=self.args,
            rect=self.args.rect or mode == "val",
            cache=self.args.cache or None,
            single_cls=self.args.single_cls or False,
            stride=int(gs),
            pad=0.0 if mode == "train" else 0.5,
            prefix=f"{mode}: ",
            task="detect",
            classes=self.args.classes,
            data=self.data,
            fraction=self.args.fraction if mode == "train" else 1.0,
        )

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
        _patch_first_conv_to_4ch(model)
        return model


# ---------- Phase 2 evaluation: validator + manual predictor ----------

class DetectionValidatorRGBD(DetectionValidator):
    """Validator с 4-канальным input'ом. Используется для test-split eval Phase 2.
    Чекпоинт уже содержит 4-channel первый Conv2d (сохранён после патча в trainer'е),
    поэтому повторный патч не нужен — только подменяем dataset."""

    def build_dataset(self, img_path, mode="val", batch=None):
        return YOLOMultimodalDataset(
            img_path=img_path,
            imgsz=self.args.imgsz,
            batch_size=batch,
            augment=False,
            hyp=self.args,
            rect=True,
            cache=self.args.cache or None,
            single_cls=self.args.single_cls or False,
            stride=int(self.stride.max() if hasattr(self.stride, "max") else self.stride),
            pad=0.5,
            prefix=f"{mode}: ",
            task="detect",
            classes=self.args.classes,
            data=self.data,
            fraction=1.0,
        )


def predict_rgbd(model, rgb_path, depth_path, imgsz=640, conf=0.25, iou=0.7):
    """Ручной 4-канальный forward для визуализаций. Возвращает (N, 6) numpy:
    [x1, y1, x2, y2, conf, cls] в координатах ИСХОДНОГО изображения."""
    rgb = cv2.imread(str(rgb_path))
    depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
    if depth.dtype == np.uint16:
        depth = (depth / 256).astype(np.uint8)
    h0, w0 = rgb.shape[:2]
    rgb_r = cv2.resize(rgb, (imgsz, imgsz))
    depth_r = cv2.resize(depth, (imgsz, imgsz), interpolation=cv2.INTER_NEAREST)
    rgbd = np.dstack([rgb_r, depth_r[..., None]])
    x = torch.from_numpy(rgbd).permute(2, 0, 1).unsqueeze(0).float() / 255.0

    m = model.model if hasattr(model, "model") else model
    m.eval()
    with torch.no_grad():
        preds = m(x)
    if isinstance(preds, (list, tuple)):
        preds = preds[0]
    nms = non_max_suppression(preds, conf_thres=conf, iou_thres=iou)[0]
    if nms is None or len(nms) == 0:
        return np.zeros((0, 6), dtype=np.float32)
    out = nms.cpu().numpy().astype(np.float32)
    sx, sy = w0 / imgsz, h0 / imgsz
    out[:, 0] *= sx; out[:, 2] *= sx
    out[:, 1] *= sy; out[:, 3] *= sy
    return out
