"""COCO parser, OpenCV preprocessing and PyTorch Dataset / DataLoader.

Geometry conventions
--------------------
* COCO boxes / polygons live in *edge* coordinates: pixel ``i`` covers the
  interval ``[i, i + 1)``.  All geometry here is composed as 3x3 matrices in
  that convention (``M_edge``).
* ``cv2.warpAffine`` instead treats integer coordinates as pixel *centres*,
  so the image warp uses ``M_cv = T(-0.5) @ M_edge @ T(+0.5)``.  Skipping this
  conversion shifts every box by up to half a pixel after scaling.
* Letterbox resize and the random affine are folded into one matrix so the
  image is interpolated exactly once, and boxes / masks follow the same maths.
"""
from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# --------------------------------------------------------------------------
# COCO parsing
# --------------------------------------------------------------------------
class COCOAnnotations:
    """Minimal, dependency-free COCO reader (no pycocotools)."""

    def __init__(self, json_path: str | Path) -> None:
        with open(json_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        self.images = sorted(data["images"], key=lambda im: im["id"])
        cats = sorted(data["categories"], key=lambda c: c["id"])
        self.class_names = [c["name"] for c in cats]
        self.cat_id_to_idx = {c["id"]: i for i, c in enumerate(cats)}
        self.by_image: dict[int, list[dict]] = {im["id"]: [] for im in self.images}
        for ann in data["annotations"]:
            if ann.get("iscrowd", 0):
                continue
            x, y, w, h = ann["bbox"]
            if w <= 0 or h <= 0 or ann["image_id"] not in self.by_image:
                continue
            self.by_image[ann["image_id"]].append(ann)

    @property
    def num_classes(self) -> int:
        return len(self.class_names)


def annotation_polygons(ann: dict) -> list[np.ndarray]:
    """Polygons (K, 2) in image coordinates; falls back to the box corners."""
    seg = ann.get("segmentation")
    polys = []
    if isinstance(seg, list):
        for flat in seg:
            if len(flat) >= 6:
                polys.append(np.asarray(flat, dtype=np.float64).reshape(-1, 2))
    if not polys:
        x, y, w, h = ann["bbox"]
        polys = [np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]],
                          dtype=np.float64)]
    return polys


# --------------------------------------------------------------------------
# Geometry (pure NumPy; unit-tested in tests/test_geometry.py)
# --------------------------------------------------------------------------
def translation(tx: float, ty: float) -> np.ndarray:
    return np.array([[1, 0, tx], [0, 1, ty], [0, 0, 1]], dtype=np.float64)


def letterbox_matrix(width: int, height: int, size: int) -> np.ndarray:
    """Aspect-preserving resize to ``size x size`` with centred padding."""
    scale = min(size / width, size / height)
    tx = (size - width * scale) / 2.0
    ty = (size - height * scale) / 2.0
    return np.array([[scale, 0, tx], [0, scale, ty], [0, 0, 1]], dtype=np.float64)


def edge_to_cv_matrix(m_edge: np.ndarray) -> np.ndarray:
    """Convert an edge-convention matrix to cv2's pixel-centre convention."""
    return translation(-0.5, -0.5) @ m_edge @ translation(0.5, 0.5)


def random_affine_matrix(
    size: int, rng: np.random.Generator, max_rotate_deg: float,
    scale_range: tuple[float, float], max_translate: float,
    max_shear_deg: float, hflip_p: float, vflip_p: float,
) -> np.ndarray:
    """Random rotation / scale / shear / translation / flips about the centre."""
    c = size / 2.0
    ang = math.radians(rng.uniform(-max_rotate_deg, max_rotate_deg))
    scale = rng.uniform(*scale_range)
    shear_x = math.tan(math.radians(rng.uniform(-max_shear_deg, max_shear_deg)))
    shear_y = math.tan(math.radians(rng.uniform(-max_shear_deg, max_shear_deg)))
    tx = rng.uniform(-max_translate, max_translate) * size
    ty = rng.uniform(-max_translate, max_translate) * size
    cos, sin = math.cos(ang), math.sin(ang)
    rot = np.array([[cos, -sin, 0], [sin, cos, 0], [0, 0, 1]], dtype=np.float64)
    shear = np.array([[1, shear_x, 0], [shear_y, 1, 0], [0, 0, 1]],
                     dtype=np.float64)
    zoom = np.diag([scale, scale, 1.0])
    flip = np.diag([-1.0 if rng.random() < hflip_p else 1.0,
                    -1.0 if rng.random() < vflip_p else 1.0, 1.0])
    return (translation(c + tx, c + ty) @ flip @ shear @ rot @ zoom
            @ translation(-c, -c))


def transform_points(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    return points @ matrix[:2, :2].T + matrix[:2, 2]


def polygons_to_box(polys: list[np.ndarray]) -> np.ndarray:
    pts = np.concatenate(polys, axis=0)
    return np.array([*pts.min(axis=0), *pts.max(axis=0)], dtype=np.float64)


def clip_box(box: np.ndarray, size: int) -> np.ndarray:
    return np.clip(box, 0, size)


def rasterise_polygons(polys: list[np.ndarray], size: int) -> np.ndarray:
    """Fill polygons (edge coords) into a (size, size) uint8 mask."""
    mask = np.zeros((size, size), dtype=np.uint8)
    for poly in polys:
        cv2.fillPoly(mask, [np.round(poly - 0.5).astype(np.int32)], 1)
    return mask


# --------------------------------------------------------------------------
# Photometric helpers (geometry-neutral, so labels are untouched)
# --------------------------------------------------------------------------
def hsv_jitter(img_rgb: np.ndarray, rng: np.random.Generator,
               h_gain: float = 0.015, s_gain: float = 0.5,
               v_gain: float = 0.35) -> np.ndarray:
    r = rng.uniform(-1, 1, 3) * (h_gain, s_gain, v_gain) + 1
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 0] = (hsv[..., 0] * r[0]) % 180
    hsv[..., 1] = np.clip(hsv[..., 1] * r[1], 0, 255)
    hsv[..., 2] = np.clip(hsv[..., 2] * r[2], 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)


def normalise(img_rgb: np.ndarray) -> torch.Tensor:
    arr = (img_rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))


def to_uint8_rgb(tensor: torch.Tensor) -> np.ndarray:
    """Inverse of :func:`normalise` for visualisation."""
    arr = tensor.detach().cpu().numpy().transpose(1, 2, 0)
    arr = arr * IMAGENET_STD + IMAGENET_MEAN
    return np.clip(arr * 255.0, 0, 255).astype(np.uint8)


def draw_boxes(img_rgb: np.ndarray, boxes, labels, names: list[str],
               scores=None, color: tuple[int, int, int] = (0, 255, 0)
               ) -> np.ndarray:
    out = np.ascontiguousarray(img_rgb.copy())
    for i, (box, lab) in enumerate(zip(boxes, labels)):
        x1, y1, x2, y2 = [int(round(float(v))) for v in box]
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 1)
        text = names[int(lab)] + (f" {float(scores[i]):.2f}"
                                  if scores is not None else "")
        cv2.putText(out, text, (x1, max(y1 - 2, 8)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.3, color, 1, cv2.LINE_AA)
    return out


# --------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------
@dataclass
class PreprocessConfig:
    img_size: int = 256
    train: bool = True
    max_rotate_deg: float = 15.0
    scale_range: tuple[float, float] = (0.75, 1.25)
    max_translate: float = 0.10
    max_shear_deg: float = 5.0
    hflip_p: float = 0.5
    vflip_p: float = 0.0
    color_jitter: bool = True
    min_visibility: float = 0.30   # kept-area / unclipped-area
    min_box_px: float = 2.0
    pad_value: int = 114
    extra: dict = field(default_factory=dict)


class COCODetectionDataset(Dataset):
    """Yields ``(image_tensor, target)`` where ``target`` holds pixel-space
    ``boxes`` (xyxy, in the network input frame), ``labels`` (0-based) and,
    optionally, instance ``masks``.

    Augmentation randomness is seeded from ``(seed, epoch, index)`` so runs are
    reproducible regardless of DataLoader worker count; call
    :meth:`set_epoch` once per epoch to get fresh augmentations.
    """

    def __init__(self, coco_json: str | Path, images_dir: str | Path,
                 config: PreprocessConfig | None = None, seed: int = 42,
                 return_masks: bool = False) -> None:
        self.coco = COCOAnnotations(coco_json)
        self.images_dir = Path(images_dir)
        self.cfg = config or PreprocessConfig()
        self.seed = seed
        self.epoch = 0
        self.return_masks = return_masks

    @property
    def class_names(self) -> list[str]:
        return self.coco.class_names

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.coco.images)

    def _load_rgb(self, info: dict) -> np.ndarray:
        path = self.images_dir / info["file_name"]
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"cannot read image: {path}")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def build_matrix(self, width: int, height: int,
                     rng: np.random.Generator) -> np.ndarray:
        matrix = letterbox_matrix(width, height, self.cfg.img_size)
        if self.cfg.train:
            aug = random_affine_matrix(
                self.cfg.img_size, rng, self.cfg.max_rotate_deg,
                self.cfg.scale_range, self.cfg.max_translate,
                self.cfg.max_shear_deg, self.cfg.hflip_p, self.cfg.vflip_p)
            matrix = aug @ matrix
        return matrix

    def transform_annotations(self, anns: list[dict], matrix: np.ndarray):
        """Apply ``matrix`` to polygons/boxes and drop unusable instances."""
        size = self.cfg.img_size
        boxes, labels, masks = [], [], []
        for ann in anns:
            polys = [transform_points(p, matrix) for p in annotation_polygons(ann)]
            raw = polygons_to_box(polys)
            clipped = clip_box(raw, size)
            raw_area = max((raw[2] - raw[0]) * (raw[3] - raw[1]), 1e-9)
            w, h = clipped[2] - clipped[0], clipped[3] - clipped[1]
            visible = (w * h) / raw_area
            if (w < self.cfg.min_box_px or h < self.cfg.min_box_px
                    or visible < self.cfg.min_visibility):
                continue
            boxes.append(clipped)
            labels.append(self.coco.cat_id_to_idx[ann["category_id"]])
            if self.return_masks:
                masks.append(rasterise_polygons(polys, size))
        return boxes, labels, masks

    def __getitem__(self, index: int):
        info = self.coco.images[index]
        rng = np.random.default_rng([self.seed, self.epoch, index])
        img = self._load_rgb(info)
        h0, w0 = img.shape[:2]
        matrix = self.build_matrix(w0, h0, rng)
        size = self.cfg.img_size
        img = cv2.warpAffine(
            img, edge_to_cv_matrix(matrix)[:2], (size, size),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
            borderValue=(self.cfg.pad_value,) * 3)
        if self.cfg.train and self.cfg.color_jitter:
            img = hsv_jitter(img, rng)

        boxes, labels, masks = self.transform_annotations(
            self.coco.by_image[info["id"]], matrix)
        target = {
            "boxes": (torch.tensor(np.stack(boxes), dtype=torch.float32)
                      if boxes else torch.zeros((0, 4), dtype=torch.float32)),
            "labels": torch.tensor(labels, dtype=torch.int64),
            "image_id": torch.tensor(info["id"]),
            "matrix": torch.tensor(matrix, dtype=torch.float32),
            "orig_size": torch.tensor([h0, w0]),
        }
        if self.return_masks:
            target["masks"] = (torch.from_numpy(np.stack(masks)) if masks
                               else torch.zeros((0, size, size), dtype=torch.uint8))
        return normalise(img), target


def collate_fn(batch):
    images = torch.stack([b[0] for b in batch])
    return images, [b[1] for b in batch]


def _worker_init(worker_id: int) -> None:
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def build_dataloader(dataset: COCODetectionDataset, batch_size: int,
                     shuffle: bool, num_workers: int = 2, seed: int = 42
                     ) -> DataLoader:
    gen = torch.Generator()
    gen.manual_seed(seed)
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle,
        num_workers=num_workers, collate_fn=collate_fn,
        worker_init_fn=_worker_init, generator=gen,
        pin_memory=torch.cuda.is_available(), drop_last=False)
