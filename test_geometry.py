"""Geometry tests for dataset.py (run with ``pytest -q tests``).

The checks are *empirical*: an object is drawn on an image, the image is
warped with cv2, and the analytically transformed box / mask must agree with
what is actually visible in the warped pixels.  NumPy+OpenCV only; if torch is
not installed a tiny stub is injected so the pure-geometry code can be tested.
"""
import sys
import types
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:  # pragma: no cover
    import torch  # noqa: F401
except ImportError:  # pragma: no cover
    torch_stub = types.ModuleType("torch")
    utils = types.ModuleType("torch.utils")
    data = types.ModuleType("torch.utils.data")
    data.Dataset = object
    data.DataLoader = object
    torch_stub.Tensor = object
    sys.modules.update({"torch": torch_stub, "torch.utils": utils,
                        "torch.utils.data": data})

import dataset as ds  # noqa: E402

SIZE = 256


def _scene(w=640, h=480, box=(200, 150, 360, 270)):
    img = np.zeros((h, w, 3), np.uint8)
    x1, y1, x2, y2 = box
    img[y1:y2, x1:x2] = 255
    poly = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], float)
    return img, poly


def _visible_box(warped):
    ys, xs = np.where(warped[..., 0] > 127)
    return np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], float)


def _warp(img, m_edge, size=SIZE):
    return cv2.warpAffine(img, ds.edge_to_cv_matrix(m_edge)[:2], (size, size),
                          flags=cv2.INTER_LINEAR)


def test_letterbox_box_matches_pixels():
    img, poly = _scene()
    m = ds.letterbox_matrix(640, 480, SIZE)
    box = ds.polygons_to_box([ds.transform_points(poly, m)])
    assert np.abs(box - _visible_box(_warp(img, m))).max() <= 1.0


def test_letterbox_keeps_aspect_and_centres():
    m = ds.letterbox_matrix(640, 480, SIZE)
    assert np.isclose(m[0, 0], m[1, 1])
    corners = ds.transform_points(np.array([[0, 0], [640, 480]], float), m)
    assert np.isclose(corners[0, 0], 0) and np.isclose(corners[1, 0], SIZE)
    assert np.isclose(corners[0, 1], SIZE - corners[1, 1])


def test_pixel_centre_convention_matters_when_upscaling():
    """3x upscale: the naive matrix is off by ~1px, ours is not."""
    img, poly = _scene(w=80, h=80, box=(20, 20, 40, 40))
    m = np.diag([3.0, 3.0, 1.0])
    truth = _visible_box(cv2.warpAffine(img, ds.edge_to_cv_matrix(m)[:2],
                                        (240, 240), flags=cv2.INTER_NEAREST))
    ours = ds.polygons_to_box([ds.transform_points(poly, m)])
    naive = _visible_box(cv2.warpAffine(img, m[:2], (240, 240),
                                        flags=cv2.INTER_NEAREST))
    assert np.abs(ours - truth).max() <= 1.0
    assert np.abs(naive - truth).max() > np.abs(ours - truth).max()


def test_random_affine_mask_iou():
    """Rasterised transformed polygon must overlap the warped image mask."""
    img, poly = _scene()
    ious = []
    for seed in range(25):
        rng = np.random.default_rng(seed)
        m = ds.random_affine_matrix(SIZE, rng, 25, (0.7, 1.3), 0.1, 8, 0.5, 0.5
                                    ) @ ds.letterbox_matrix(640, 480, SIZE)
        warped = _warp(img, m)[..., 0] > 127
        mask = ds.rasterise_polygons([ds.transform_points(poly, m)], SIZE) > 0
        inter, union = (warped & mask).sum(), (warped | mask).sum()
        if union:
            ious.append(inter / union)
    assert np.mean(ious) > 0.93 and min(ious) > 0.85


def test_flip_mirrors_box():
    rng_ = np.random.default_rng(0)
    m = ds.random_affine_matrix(SIZE, rng_, 0, (1, 1), 0, 0, 1.0, 0.0)
    pts = ds.transform_points(np.array([[10.0, 20.0], [50.0, 60.0]]), m)
    assert np.allclose(pts[:, 0], SIZE - np.array([10.0, 50.0]))
    assert np.allclose(pts[:, 1], [20.0, 60.0])


def test_rotation_expands_box_not_shrinks():
    _, poly = _scene()
    m = ds.translation(128, 128) @ np.array(
        [[np.cos(.5), -np.sin(.5), 0], [np.sin(.5), np.cos(.5), 0], [0, 0, 1]])
    pts = ds.transform_points(poly, m)
    box = ds.polygons_to_box([pts])
    assert (box[2] - box[0]) * (box[3] - box[1]) >= 160 * 120 - 1e-6


def test_visibility_filter_and_clipping(tmp_path):
    """Fully off-screen boxes are dropped, partially visible ones clipped."""
    d = ds.COCODetectionDataset.__new__(ds.COCODetectionDataset)
    d.cfg = ds.PreprocessConfig(img_size=SIZE, train=False)
    d.return_masks = True
    d.coco = types.SimpleNamespace(cat_id_to_idx={1: 0})
    anns = [
        {"bbox": [10, 10, 50, 50], "category_id": 1},      # inside
        {"bbox": [-400, 10, 50, 50], "category_id": 1},    # off-screen
        {"bbox": [-20, 10, 50, 50], "category_id": 1},     # 60% visible
        {"bbox": [-45, 10, 50, 50], "category_id": 1},     # 10% visible
    ]
    boxes, labels, masks = d.transform_annotations(anns, np.eye(3))
    assert len(boxes) == 2 and labels == [0, 0]
    assert boxes[1][0] == 0.0 and np.isclose(boxes[1][2], 30.0)
    assert masks[0].sum() > 0 and masks[0].shape == (SIZE, SIZE)


def test_seeded_rng_is_reproducible():
    a = ds.random_affine_matrix(SIZE, np.random.default_rng([42, 3, 7]),
                                15, (.75, 1.25), .1, 5, .5, 0)
    b = ds.random_affine_matrix(SIZE, np.random.default_rng([42, 3, 7]),
                                15, (.75, 1.25), .1, 5, .5, 0)
    assert np.array_equal(a, b)


def test_annotation_polygon_fallback():
    polys = ds.annotation_polygons({"bbox": [1, 2, 3, 4], "segmentation": []})
    assert polys[0].shape == (4, 2) and polys[0][2].tolist() == [4, 6]
