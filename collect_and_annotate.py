"""Phase 1: Playwright image scraper + zero-shot auto-labelling (COCO output).

Sub-commands
------------
scrape    Collect >=150 high-resolution images with Playwright.
annotate  Run Grounding DINO (+ optional SAM masks) and write COCO JSON.
validate  Check COCO schema compliance and create train/val splits.
all       scrape -> annotate -> validate (the full Phase 1 run).

Heavy dependencies (playwright, torch, transformers) are imported lazily so
that the pure-Python helpers (NMS, COCO validation, splitting) can be unit
tested without a GPU stack.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote_plus

import numpy as np

LOG = logging.getLogger("collect_and_annotate")

USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)
DEFAULT_QUERIES = [
    "printed circuit board components close up",
    "electronic circuit board macro high resolution",
    "PCB with capacitors resistors integrated circuits",
    "motherboard components top view",
]
DEFAULT_CLASSES = ["integrated circuit", "capacitor", "resistor", "connector"]
GROUNDING_DINO_ID = "IDEA-Research/grounding-dino-tiny"
SAM_ID = "facebook/sam-vit-base"


# --------------------------------------------------------------------------
# 1. Browser automation
# --------------------------------------------------------------------------
def scrape_image_urls(
    query: str, max_urls: int, headless: bool = True, max_idle_scrolls: int = 6
) -> list[str]:
    """Collect full-resolution image URLs from Bing Images via Playwright.

    Each result tile (``a.iusc``) carries a JSON blob in its ``m`` attribute
    whose ``murl`` field is the original-size image URL.
    """
    from playwright.sync_api import sync_playwright

    urls: list[str] = []
    seen: set[str] = set()
    search_url = (
        "https://www.bing.com/images/search?q="
        f"{quote_plus(query)}&qft=+filterui:imagesize-large"
    )
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=headless)
        context = browser.new_context(
            user_agent=USER_AGENT, viewport={"width": 1600, "height": 1000}
        )
        page = context.new_page()
        page.goto(search_url, wait_until="domcontentloaded")
        idle = 0
        while len(urls) < max_urls and idle < max_idle_scrolls:
            blobs = page.eval_on_selector_all(
                "a.iusc", "els => els.map(e => e.getAttribute('m'))"
            )
            before = len(urls)
            for blob in blobs:
                try:
                    murl = json.loads(blob)["murl"]
                except (TypeError, ValueError, KeyError):
                    continue
                if murl not in seen:
                    seen.add(murl)
                    urls.append(murl)
            idle = idle + 1 if len(urls) == before else 0
            page.mouse.wheel(0, 5000)
            page.wait_for_timeout(900)
            more = page.query_selector("a.btn_seemore")
            if more and more.is_visible():
                more.click()
        browser.close()
    LOG.info("query %r -> %d candidate URLs", query, len(urls))
    return urls[:max_urls]


def _fetch_one(url: str, min_side: int) -> tuple[str, bytes, tuple[int, int]] | None:
    import requests
    from PIL import Image

    try:
        resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=15)
        resp.raise_for_status()
        img = Image.open(io.BytesIO(resp.content))
        img.load()
    except Exception as exc:  # noqa: BLE001 - network/image errors are expected
        LOG.debug("skip %s (%s)", url, exc)
        return None
    if min(img.size) < min_side:
        return None
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=95)
    return url, buf.getvalue(), img.size


def download_images(
    urls: list[str], out_dir: Path, target: int, min_side: int = 640,
    workers: int = 8,
) -> dict[str, str]:
    """Download, validate, de-duplicate (SHA-1) and save images as JPEG.

    Returns a provenance map ``{file_name: source_url}``.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    provenance: dict[str, str] = {}
    digests: set[str] = set()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(lambda u: _fetch_one(u, min_side), urls):
            if result is None:
                continue
            url, data, _ = result
            digest = hashlib.sha1(data).hexdigest()
            if digest in digests:
                continue
            digests.add(digest)
            name = f"img_{len(provenance) + 1:05d}.jpg"
            (out_dir / name).write_bytes(data)
            provenance[name] = url
            if len(provenance) >= target:
                break
    LOG.info("saved %d images to %s", len(provenance), out_dir)
    return provenance


def scrape(args: argparse.Namespace) -> None:
    out_dir = Path(args.images_dir)
    all_urls: list[str] = []
    for query in args.queries:
        all_urls.extend(
            scrape_image_urls(query, args.urls_per_query, headless=not args.headed)
        )
    all_urls = list(dict.fromkeys(all_urls))
    provenance = download_images(all_urls, out_dir, args.target, args.min_side)
    (out_dir / "sources.json").write_text(json.dumps(provenance, indent=2))
    if len(provenance) < args.target:
        LOG.warning(
            "only %d/%d images collected - add queries or lower --min-side",
            len(provenance), args.target,
        )


# --------------------------------------------------------------------------
# 2. Zero-shot auto-labelling
# --------------------------------------------------------------------------
def nms_numpy(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> list[int]:
    """Greedy non-maximum suppression on ``xyxy`` boxes; returns kept indices."""
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        x1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        y1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        x2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        y2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
        area_i = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        area_r = (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1])
        iou = inter / np.maximum(area_i + area_r - inter, 1e-9)
        order = rest[iou <= iou_thr]
    return keep


def match_label(label: str, classes: list[str]) -> int | None:
    """Map a Grounding-DINO phrase to a class index (longest name wins)."""
    label = label.lower().strip()
    ranked = sorted(range(len(classes)), key=lambda i: -len(classes[i]))
    for idx in ranked:
        if classes[idx] in label:
            return idx
    return None


def mask_to_polygons(mask: np.ndarray, min_points: int = 3) -> list[list[float]]:
    """Binary mask -> COCO polygon list (flat ``[x1, y1, x2, y2, ...]``)."""
    import cv2

    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    polys = []
    for cnt in contours:
        if len(cnt) >= min_points and cv2.contourArea(cnt) > 4:
            polys.append([float(v) + 0.5 for v in cnt.reshape(-1)])
    return polys


def box_to_polygon(x1: float, y1: float, x2: float, y2: float) -> list[float]:
    return [x1, y1, x2, y1, x2, y2, x1, y2]


class ZeroShotAnnotator:
    """Grounding DINO box detector with optional SAM mask refinement."""

    def __init__(
        self, classes: list[str], device: str | None = None,
        box_thr: float = 0.30, text_thr: float = 0.25, nms_iou: float = 0.5,
        with_masks: bool = False,
    ) -> None:
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.torch = torch
        self.classes = classes
        self.box_thr, self.text_thr, self.nms_iou = box_thr, text_thr, nms_iou
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.prompt = ". ".join(c.lower() for c in classes) + "."
        self.processor = AutoProcessor.from_pretrained(GROUNDING_DINO_ID)
        self.detector = AutoModelForZeroShotObjectDetection.from_pretrained(
            GROUNDING_DINO_ID
        ).to(self.device).eval()
        self.sam = self.sam_processor = None
        if with_masks:
            from transformers import SamModel, SamProcessor

            self.sam_processor = SamProcessor.from_pretrained(SAM_ID)
            self.sam = SamModel.from_pretrained(SAM_ID).to(self.device).eval()

    def detect(self, image) -> list[dict]:
        """Return ``[{bbox_xyxy, score, class_idx}]`` for a PIL image."""
        torch = self.torch
        inputs = self.processor(
            images=image, text=self.prompt, return_tensors="pt"
        ).to(self.device)
        with torch.no_grad():
            outputs = self.detector(**inputs)
        result = self.processor.post_process_grounded_object_detection(
            outputs, inputs.input_ids, box_threshold=self.box_thr,
            text_threshold=self.text_thr,
            target_sizes=[image.size[::-1]],
        )[0]
        dets = []
        for box, score, label in zip(
            result["boxes"].cpu().numpy(), result["scores"].cpu().numpy(),
            result["labels"],
        ):
            cls = match_label(str(label), self.classes)
            if cls is not None:
                dets.append({"box": box.astype(float), "score": float(score),
                             "class_idx": cls})
        return self._per_class_nms(dets)

    def _per_class_nms(self, dets: list[dict]) -> list[dict]:
        kept: list[dict] = []
        for cls in {d["class_idx"] for d in dets}:
            group = [d for d in dets if d["class_idx"] == cls]
            idx = nms_numpy(
                np.stack([d["box"] for d in group]),
                np.array([d["score"] for d in group]), self.nms_iou,
            )
            kept.extend(group[i] for i in idx)
        return kept

    def segment(self, image, boxes: np.ndarray) -> np.ndarray:
        """SAM masks (N, H, W) bool for ``xyxy`` prompts."""
        torch = self.torch
        inputs = self.sam_processor(
            image, input_boxes=[boxes.tolist()], return_tensors="pt"
        ).to(self.device)
        with torch.no_grad():
            out = self.sam(**inputs, multimask_output=False)
        masks = self.sam_processor.image_processor.post_process_masks(
            out.pred_masks.cpu(), inputs["original_sizes"].cpu(),
            inputs["reshaped_input_sizes"].cpu(),
        )[0]
        return masks[:, 0].numpy().astype(bool)


def annotate(args: argparse.Namespace) -> Path:
    from PIL import Image

    images_dir = Path(args.images_dir)
    files = sorted(p for p in images_dir.glob("*.jpg"))
    if not files:
        sys.exit(f"no .jpg files in {images_dir}")
    annotator = ZeroShotAnnotator(
        args.classes, box_thr=args.box_thr, text_thr=args.text_thr,
        with_masks=args.with_masks,
    )
    coco = {
        "info": {"description": "Zero-shot labelled circuit-board dataset",
                 "version": "1.0", "date_created": time.strftime("%Y-%m-%d"),
                 "model": GROUNDING_DINO_ID},
        "licenses": [{"id": 1, "name": "unspecified (web-scraped, research use)",
                      "url": ""}],
        "categories": [{"id": i + 1, "name": n, "supercategory": "component"}
                       for i, n in enumerate(args.classes)],
        "images": [], "annotations": [],
    }
    ann_id = 1
    for image_id, path in enumerate(files, start=1):
        image = Image.open(path).convert("RGB")
        w, h = image.size
        coco["images"].append({"id": image_id, "file_name": path.name,
                               "width": w, "height": h, "license": 1})
        dets = [d for d in annotator.detect(image)][: args.max_dets]
        masks = None
        if dets and args.with_masks:
            masks = annotator.segment(image, np.stack([d["box"] for d in dets]))
        for k, det in enumerate(dets):
            x1, y1, x2, y2 = np.clip(det["box"], 0, [w, h, w, h])
            bw, bh = x2 - x1, y2 - y1
            if bw < 2 or bh < 2:
                continue
            polys = mask_to_polygons(masks[k]) if masks is not None else []
            area = float(masks[k].sum()) if polys else float(bw * bh)
            coco["annotations"].append({
                "id": ann_id, "image_id": image_id,
                "category_id": det["class_idx"] + 1,
                "bbox": [round(float(v), 2) for v in (x1, y1, bw, bh)],
                "area": round(area, 2), "iscrowd": 0,
                "segmentation": polys or [box_to_polygon(x1, y1, x2, y2)],
                "score": round(det["score"], 4),
            })
            ann_id += 1
        LOG.info("[%d/%d] %s -> %d boxes", image_id, len(files), path.name,
                 len(dets))
    out = Path(args.coco_out)
    out.write_text(json.dumps(coco))
    LOG.info("wrote %s (%d images, %d annotations)", out, len(coco["images"]),
             len(coco["annotations"]))
    return out


# --------------------------------------------------------------------------
# 3. COCO validation and splitting
# --------------------------------------------------------------------------
def validate_coco(coco: dict, images_dir: Path | None = None) -> list[str]:
    """Return a list of schema/consistency errors (empty list == valid)."""
    errors: list[str] = []
    for key in ("images", "annotations", "categories"):
        if not isinstance(coco.get(key), list):
            errors.append(f"missing or non-list top-level key '{key}'")
    if errors:
        return errors

    img_by_id: dict[int, dict] = {}
    for im in coco["images"]:
        miss = {"id", "file_name", "width", "height"} - im.keys()
        if miss:
            errors.append(f"image {im.get('id')} missing {sorted(miss)}")
            continue
        if im["id"] in img_by_id:
            errors.append(f"duplicate image id {im['id']}")
        img_by_id[im["id"]] = im
        if im["width"] <= 0 or im["height"] <= 0:
            errors.append(f"image {im['id']} has non-positive size")
        if images_dir is not None and not (images_dir / im["file_name"]).exists():
            errors.append(f"image file missing: {im['file_name']}")

    cat_ids: set[int] = set()
    for cat in coco["categories"]:
        if not {"id", "name"} <= cat.keys():
            errors.append(f"category malformed: {cat}")
        elif cat["id"] in cat_ids:
            errors.append(f"duplicate category id {cat['id']}")
        else:
            cat_ids.add(cat["id"])

    seen_ann: set[int] = set()
    for ann in coco["annotations"]:
        aid = ann.get("id")
        miss = {"id", "image_id", "category_id", "bbox", "area",
                "iscrowd"} - ann.keys()
        if miss:
            errors.append(f"annotation {aid} missing {sorted(miss)}")
            continue
        if aid in seen_ann:
            errors.append(f"duplicate annotation id {aid}")
        seen_ann.add(aid)
        if ann["image_id"] not in img_by_id:
            errors.append(f"annotation {aid}: unknown image_id {ann['image_id']}")
            continue
        if ann["category_id"] not in cat_ids:
            errors.append(f"annotation {aid}: unknown category_id")
        bbox = ann["bbox"]
        if len(bbox) != 4 or any(not np.isfinite(v) for v in bbox):
            errors.append(f"annotation {aid}: bad bbox {bbox}")
            continue
        x, y, w, h = bbox
        im = img_by_id[ann["image_id"]]
        if w <= 0 or h <= 0:
            errors.append(f"annotation {aid}: non-positive bbox size")
        if x < -1e-6 or y < -1e-6 or x + w > im["width"] + 1e-3 \
                or y + h > im["height"] + 1e-3:
            errors.append(f"annotation {aid}: bbox outside image bounds")
        if ann["area"] <= 0 or ann["area"] > w * h * 1.001 + 1:
            errors.append(f"annotation {aid}: area {ann['area']} inconsistent")
        seg = ann.get("segmentation")
        if isinstance(seg, list):
            for poly in seg:
                if len(poly) < 6 or len(poly) % 2:
                    errors.append(f"annotation {aid}: invalid polygon")
                    break
    return errors


def split_coco(coco: dict, val_fraction: float, seed: int) -> tuple[dict, dict]:
    """Image-level train/val split (no image appears in both)."""
    ids = sorted(im["id"] for im in coco["images"])
    random.Random(seed).shuffle(ids)
    n_val = max(1, int(round(len(ids) * val_fraction)))
    val_ids = set(ids[:n_val])

    def subset(keep: set[int]) -> dict:
        return {
            **{k: v for k, v in coco.items()
               if k not in ("images", "annotations")},
            "images": [i for i in coco["images"] if i["id"] in keep],
            "annotations": [a for a in coco["annotations"]
                            if a["image_id"] in keep],
        }

    return subset(set(ids) - val_ids), subset(val_ids)


def validate(args: argparse.Namespace) -> None:
    coco = json.loads(Path(args.coco_out).read_text())
    errors = validate_coco(coco, Path(args.images_dir))
    if errors:
        for err in errors[:25]:
            LOG.error(err)
        sys.exit(f"COCO validation FAILED with {len(errors)} error(s)")
    LOG.info("COCO schema validation PASSED")
    train, val = split_coco(coco, args.val_fraction, args.seed)
    base = Path(args.coco_out)
    for name, part in (("train", train), ("val", val)):
        path = base.with_name(f"{base.stem}_{name}.json")
        path.write_text(json.dumps(part))
        LOG.info("wrote %s (%d images, %d anns)", path, len(part["images"]),
                 len(part["annotations"]))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("command", choices=["scrape", "annotate", "validate", "all"])
    p.add_argument("--images-dir", default="data/images")
    p.add_argument("--coco-out", default="data/annotations.json")
    p.add_argument("--queries", nargs="+", default=DEFAULT_QUERIES)
    p.add_argument("--classes", nargs="+", default=DEFAULT_CLASSES)
    p.add_argument("--target", type=int, default=180,
                   help="images to keep (>=150 required)")
    p.add_argument("--urls-per-query", type=int, default=120)
    p.add_argument("--min-side", type=int, default=640)
    p.add_argument("--headed", action="store_true", help="show the browser")
    p.add_argument("--box-thr", type=float, default=0.30)
    p.add_argument("--text-thr", type=float, default=0.25)
    p.add_argument("--max-dets", type=int, default=100)
    p.add_argument("--with-masks", action="store_true", help="SAM masks")
    p.add_argument("--val-fraction", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    return p


def main() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    args = build_parser().parse_args()
    Path(args.coco_out).parent.mkdir(parents=True, exist_ok=True)
    if args.command in ("scrape", "all"):
        scrape(args)
    if args.command in ("annotate", "all"):
        annotate(args)
    if args.command in ("validate", "all"):
        validate(args)


if __name__ == "__main__":
    main()
