"""Create a small synthetic COCO dataset (+ fake metrics) for smoke tests.

Used to exercise dataset.py / train.py / llm_auditor.py without scraping.
Usage: python tools/make_synthetic_coco.py --out data_synth --n 40
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

CLASSES = ["integrated circuit", "capacitor", "resistor", "connector"]


def make(out: Path, n: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    (out / "images").mkdir(parents=True, exist_ok=True)
    coco = {"info": {"description": "synthetic"}, "licenses": [],
            "categories": [{"id": i + 1, "name": c, "supercategory": "part"}
                           for i, c in enumerate(CLASSES)],
            "images": [], "annotations": []}
    aid = 1
    for iid in range(1, n + 1):
        w, h = int(rng.integers(500, 900)), int(rng.integers(400, 700))
        img = np.full((h, w, 3), (30, 90, 40), np.uint8)
        img += rng.integers(0, 20, img.shape, dtype=np.uint8)
        name = f"img_{iid:05d}.jpg"
        coco["images"].append({"id": iid, "file_name": name,
                               "width": w, "height": h})
        for _ in range(int(rng.integers(3, 10))):
            cls = int(rng.choice(4, p=[0.45, 0.3, 0.15, 0.10]))
            bw, bh = int(rng.integers(30, 120)), int(rng.integers(20, 90))
            if rng.random() < 0.06:           # inject suspiciously tiny boxes
                bw, bh = int(rng.integers(3, 7)), int(rng.integers(3, 7))
            x, y = int(rng.integers(0, w - bw)), int(rng.integers(0, h - bh))
            colour = [(200, 200, 200), (60, 60, 200), (200, 160, 60),
                      (240, 240, 80)][cls]
            if cls == 1:                       # circular part -> polygon mask
                cx, cy = x + bw / 2, y + bh / 2
                t = np.linspace(0, 2 * np.pi, 24, endpoint=False)
                pts = np.stack([cx + bw / 2 * np.cos(t),
                                cy + bh / 2 * np.sin(t)], 1)
                cv2.fillPoly(img, [pts.astype(np.int32)], colour)
                seg = [pts.reshape(-1).round(2).tolist()]
                area = float(np.pi * bw * bh / 4)
            else:
                cv2.rectangle(img, (x, y), (x + bw, y + bh), colour, -1)
                seg = [[x, y, x + bw, y, x + bw, y + bh, x, y + bh]]
                area = float(bw * bh)
            coco["annotations"].append({
                "id": aid, "image_id": iid, "category_id": cls + 1,
                "bbox": [x, y, bw, bh], "area": area, "iscrowd": 0,
                "segmentation": seg, "score": round(float(rng.uniform(.3, .9)), 3)})
            aid += 1
        cv2.imwrite(str(out / "images" / name), img)
    (out / "annotations.json").write_text(json.dumps(coco))
    with open(out / "metrics.jsonl", "w") as fh:     # plausible overfit curve
        for ep in range(1, 21):
            fh.write(json.dumps({
                "epoch": ep, "train_loss": round(3.0 * 0.85 ** ep, 4),
                "val_loss": round(2.2 * 0.9 ** min(ep, 9) + 0.04 * max(0, ep - 9), 4),
                "val_map50": round(min(0.45, 0.04 * ep), 4),
                "lr": round(1e-3 * 0.5 * (1 + float(np.cos(np.pi * ep / 20))), 6)}) + "\n")
    print(f"synthetic dataset written to {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data_synth")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    make(Path(a.out), a.n, a.seed)
