"""Phase 2: custom CNN detector, loss, training loop, tracking.

Model  : ``CircuitNet`` - residual CNN written from scratch with a stride-8
         anchor-free detection head (objectness + box + class per grid cell).
Loss   : focal objectness + GIoU box + cross-entropy class (all hand-written).
Loop   : manual AMP-aware loop, warm-up+cosine LR schedule, grad clipping,
         early stopping, TensorBoard / W&B logging, JSONL metrics for Phase 3.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import batched_nms, box_iou

from dataset import (COCODetectionDataset, PreprocessConfig, build_dataloader,
                     draw_boxes, to_uint8_rgb)

BOX_PRIOR = 4.0   # exp(0) * BOX_PRIOR * stride = initial box side (32 px @ s=8)


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
class ConvBNAct(nn.Sequential):
    def __init__(self, cin: int, cout: int, k: int = 3, s: int = 1,
                 dilation: int = 1, act: bool = True) -> None:
        pad = dilation * (k - 1) // 2
        layers: list[nn.Module] = [
            nn.Conv2d(cin, cout, k, s, pad, dilation=dilation, bias=False),
            nn.BatchNorm2d(cout)]
        if act:
            layers.append(nn.SiLU(inplace=True))
        super().__init__(*layers)


class ResBlock(nn.Module):
    """Basic residual block: two 3x3 convs + identity skip."""

    def __init__(self, ch: int, dilation: int = 1) -> None:
        super().__init__()
        self.conv1 = ConvBNAct(ch, ch, 3, 1, dilation)
        self.conv2 = ConvBNAct(ch, ch, 3, 1, dilation, act=False)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.conv2(self.conv1(x)))


def _stage(cin: int, cout: int, depth: int) -> nn.Sequential:
    return nn.Sequential(ConvBNAct(cin, cout, 3, 2),
                         *[ResBlock(cout) for _ in range(depth)])


class CircuitNet(nn.Module):
    """Output: ``(B, 5 + C, H/8, W/8)`` = [obj, tx, ty, tw, th, class logits]."""

    stride = 8

    def __init__(self, num_classes: int, widths=(32, 64, 128, 256),
                 depths=(1, 2, 2)) -> None:
        super().__init__()
        w0, w1, w2, w3 = widths
        self.stem = nn.Sequential(ConvBNAct(3, w0, 3, 2), ConvBNAct(w0, w0))
        self.stage1 = _stage(w0, w1, depths[0])          # stride 4
        self.stage2 = _stage(w1, w2, depths[1])          # stride 8
        self.stage3 = _stage(w2, w3, depths[2])          # stride 16
        self.context = ResBlock(w3, dilation=2)          # wider receptive field
        self.lateral = ConvBNAct(w3, w2, 1)
        self.fuse = nn.Sequential(ConvBNAct(w2, w2), ResBlock(w2))
        self.head = nn.Conv2d(w2, 5 + num_classes, 1)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out",
                                        nonlinearity="relu")
        for m in self.modules():
            if isinstance(m, ResBlock):   # start every block as identity
                nn.init.zeros_(m.conv2[1].weight)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        nn.init.constant_(self.head.bias[0], -math.log(99.0))  # prior p=0.01

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c2 = self.stage2(self.stage1(self.stem(x)))
        c3 = self.context(self.stage3(c2))
        up = F.interpolate(self.lateral(c3), size=c2.shape[-2:], mode="nearest")
        return self.head(self.fuse(c2 + up))


# --------------------------------------------------------------------------
# Box decoding, GIoU, loss
# --------------------------------------------------------------------------
def decode_boxes(raw: torch.Tensor, stride: int) -> torch.Tensor:
    """(B, 4, H, W) raw offsets -> (B, H, W, 4) xyxy boxes in input pixels.

    centre = (cell + 2*sigmoid(t) - 0.5) * stride  (range -0.5..1.5 cells)
    size   = exp(t) * BOX_PRIOR * stride
    """
    _, _, h, w = raw.shape
    gy, gx = torch.meshgrid(
        torch.arange(h, device=raw.device, dtype=raw.dtype),
        torch.arange(w, device=raw.device, dtype=raw.dtype), indexing="ij")
    cx = (gx + 2 * raw[:, 0].sigmoid() - 0.5) * stride
    cy = (gy + 2 * raw[:, 1].sigmoid() - 0.5) * stride
    bw = raw[:, 2].clamp(-6, 6).exp() * BOX_PRIOR * stride
    bh = raw[:, 3].clamp(-6, 6).exp() * BOX_PRIOR * stride
    return torch.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], -1)


def giou(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Element-wise generalised IoU for (N, 4) xyxy tensors."""
    ix1, iy1 = torch.max(a[:, 0], b[:, 0]), torch.max(a[:, 1], b[:, 1])
    ix2, iy2 = torch.min(a[:, 2], b[:, 2]), torch.min(a[:, 3], b[:, 3])
    inter = (ix2 - ix1).clamp(min=0) * (iy2 - iy1).clamp(min=0)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a + area_b - inter + eps
    cx1, cy1 = torch.min(a[:, 0], b[:, 0]), torch.min(a[:, 1], b[:, 1])
    cx2, cy2 = torch.max(a[:, 2], b[:, 2]), torch.max(a[:, 3], b[:, 3])
    hull = (cx2 - cx1) * (cy2 - cy1) + eps
    return inter / union - (hull - union) / hull


def sigmoid_focal_loss(logits, targets, alpha=0.25, gamma=2.0) -> torch.Tensor:
    ce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p = logits.sigmoid()
    p_t = p * targets + (1 - p) * (1 - targets)
    alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
    return (alpha_t * (1 - p_t) ** gamma * ce).sum()


class DetectionLoss(nn.Module):
    """Focal(objectness) + GIoU(box) + CE(class).

    Each GT is assigned to its centre cell plus the horizontally and
    vertically nearest neighbour cell (YOLOv5-style), which triples the number
    of positives and is consistent with the decoder's -0.5..1.5 offset range.
    """

    def __init__(self, num_classes: int, stride: int = CircuitNet.stride,
                 w_obj: float = 1.0, w_box: float = 5.0,
                 w_cls: float = 1.0) -> None:
        super().__init__()
        self.num_classes, self.stride = num_classes, stride
        self.w_obj, self.w_box, self.w_cls = w_obj, w_box, w_cls

    def assign(self, targets: list[dict], h: int, w: int, device):
        bs, ys, xs, boxes, labels = [], [], [], [], []
        for b, t in enumerate(targets):
            gt = t["boxes"]
            if gt.numel() == 0:
                continue
            cx = (gt[:, 0] + gt[:, 2]) / 2 / self.stride
            cy = (gt[:, 1] + gt[:, 3]) / 2 / self.stride
            gx = cx.floor().clamp(0, w - 1).long()
            gy = cy.floor().clamp(0, h - 1).long()
            nx = gx + ((cx - gx) >= 0.5).long() * 2 - 1
            ny = gy + ((cy - gy) >= 0.5).long() * 2 - 1
            for cell_x, cell_y in ((gx, gy), (nx, gy), (gx, ny)):
                ok = (cell_x >= 0) & (cell_x < w) & (cell_y >= 0) & (cell_y < h)
                n = int(ok.sum())
                bs.append(torch.full((n,), b, dtype=torch.long, device=device))
                ys.append(cell_y[ok])
                xs.append(cell_x[ok])
                boxes.append(gt[ok])
                labels.append(t["labels"][ok])
        if not bs:
            empty = torch.zeros(0, dtype=torch.long, device=device)
            return empty, empty, empty, torch.zeros((0, 4), device=device), empty
        return (torch.cat(bs), torch.cat(ys), torch.cat(xs), torch.cat(boxes),
                torch.cat(labels))

    def forward(self, pred: torch.Tensor, targets: list[dict]):
        _, _, h, w = pred.shape
        b, gy, gx, gt_box, gt_lab = self.assign(targets, h, w, pred.device)
        obj_t = torch.zeros_like(pred[:, 0])
        obj_t[b, gy, gx] = 1.0
        n_pos = max(int(b.numel()), 1)
        l_obj = sigmoid_focal_loss(pred[:, 0], obj_t) / n_pos
        if b.numel():
            boxes = decode_boxes(pred[:, 1:5], self.stride)[b, gy, gx]
            l_box = (1.0 - giou(boxes, gt_box)).mean()
            logits = pred[:, 5:].permute(0, 2, 3, 1)[b, gy, gx]
            l_cls = F.cross_entropy(logits, gt_lab)
        else:
            l_box = l_cls = pred.sum() * 0.0
        total = self.w_obj * l_obj + self.w_box * l_box + self.w_cls * l_cls
        parts = {"obj": l_obj.detach(), "box": l_box.detach(),
                 "cls": l_cls.detach()}
        return total, parts


# --------------------------------------------------------------------------
# Inference + metric
# --------------------------------------------------------------------------
@torch.no_grad()
def postprocess(pred: torch.Tensor, stride: int, conf_thr: float = 0.25,
                nms_iou: float = 0.5, max_det: int = 100) -> list[dict]:
    bsz, _, h, w = pred.shape
    obj = pred[:, 0].sigmoid().reshape(bsz, -1)
    cls_p = pred[:, 5:].softmax(1).permute(0, 2, 3, 1).reshape(bsz, h * w, -1)
    boxes = decode_boxes(pred[:, 1:5], stride).reshape(bsz, -1, 4)
    out = []
    for i in range(bsz):
        cls_score, cls_id = cls_p[i].max(1)
        score = obj[i] * cls_score
        keep = score > conf_thr
        bx, sc, lb = boxes[i][keep], score[keep], cls_id[keep]
        idx = batched_nms(bx, sc, lb, nms_iou)[:max_det]
        out.append({"boxes": bx[idx].cpu(), "scores": sc[idx].cpu(),
                    "labels": lb[idx].cpu()})
    return out


def compute_map50(dets: list[dict], gts: list[dict], num_classes: int) -> float:
    """Mean over classes of all-point-interpolated AP at IoU 0.5."""
    aps = []
    for c in range(num_classes):
        gt_boxes = [g["boxes"][g["labels"] == c] for g in gts]
        n_gt = sum(len(g) for g in gt_boxes)
        if n_gt == 0:
            continue
        recs = []
        for i, d in enumerate(dets):
            for s, bx in zip(d["scores"][d["labels"] == c],
                             d["boxes"][d["labels"] == c]):
                recs.append((float(s), i, bx))
        recs.sort(key=lambda r: -r[0])
        used = [torch.zeros(len(g), dtype=torch.bool) for g in gt_boxes]
        tp = np.zeros(len(recs))
        for k, (_, i, bx) in enumerate(recs):
            if len(gt_boxes[i]) == 0:
                continue
            ious = box_iou(bx[None], gt_boxes[i])[0]
            j = int(ious.argmax())
            if ious[j] >= 0.5 and not used[i][j]:
                used[i][j] = True
                tp[k] = 1
        ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
        recall = ctp / n_gt
        precision = ctp / np.maximum(ctp + cfp, 1e-9)
        mrec = np.concatenate([[0.0], recall, [1.0]])
        mpre = np.concatenate([[0.0], precision, [0.0]])
        for k in range(len(mpre) - 2, -1, -1):
            mpre[k] = max(mpre[k], mpre[k + 1])
        idx = np.where(mrec[1:] != mrec[:-1])[0]
        aps.append(float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1])))
    return float(np.mean(aps)) if aps else 0.0


# --------------------------------------------------------------------------
# Utilities: seeding, schedule, early stopping, tracking
# --------------------------------------------------------------------------
def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def warmup_cosine(total_steps: int, warmup_steps: int, min_ratio: float = 0.02):
    """Return a LambdaLR multiplier: linear warm-up then cosine decay."""
    def fn(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        t = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * t))
    return fn


class EarlyStopping:
    def __init__(self, patience: int, min_delta: float = 1e-4,
                 mode: str = "min") -> None:
        self.patience, self.min_delta, self.mode = patience, min_delta, mode
        self.best = math.inf if mode == "min" else -math.inf
        self.counter = 0
        self.is_best = False

    def step(self, value: float) -> bool:
        improved = (value < self.best - self.min_delta if self.mode == "min"
                    else value > self.best + self.min_delta)
        self.is_best = improved
        if improved:
            self.best, self.counter = value, 0
        else:
            self.counter += 1
        return self.counter >= self.patience


class Tracker:
    """Thin wrapper so the loop is agnostic to TensorBoard vs W&B."""

    def __init__(self, kind: str, out_dir: Path, config: dict) -> None:
        self.kind = kind
        self.writer = self.wandb = None
        if kind == "wandb":
            import wandb
            self.wandb = wandb
            wandb.init(project="augle-circuit-detector", config=config,
                       dir=str(out_dir))
        elif kind == "tensorboard":
            from torch.utils.tensorboard import SummaryWriter
            self.writer = SummaryWriter(str(out_dir / "tb"))

    def scalars(self, step: int, values: dict) -> None:
        if self.writer:
            for k, v in values.items():
                self.writer.add_scalar(k, v, step)
        if self.wandb:
            self.wandb.log({**values, "epoch": step}, step=step)

    def images(self, tag: str, images: list[np.ndarray], step: int) -> None:
        if self.writer:
            for i, img in enumerate(images):
                self.writer.add_image(f"{tag}/{i}", img, step, dataformats="HWC")
        if self.wandb:
            self.wandb.log({tag: [self.wandb.Image(im) for im in images]},
                           step=step)

    def close(self) -> None:
        if self.writer:
            self.writer.close()
        if self.wandb:
            self.wandb.finish()


# --------------------------------------------------------------------------
# Train / eval
# --------------------------------------------------------------------------
def to_device(images, targets, device):
    images = images.to(device, non_blocking=True)
    targets = [{"boxes": t["boxes"].to(device), "labels": t["labels"].to(device)}
               for t in targets]
    return images, targets


def train_one_epoch(model, loader, criterion, optimizer, scheduler, scaler,
                    device, grad_clip: float, use_amp: bool) -> dict:
    model.train()
    sums = {"loss": 0.0, "obj": 0.0, "box": 0.0, "cls": 0.0}
    n = 0
    for images, targets in loader:
        images, targets = to_device(images, targets, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            pred = model(images)
        loss, parts = criterion(pred.float(), targets)
        if not torch.isfinite(loss):
            raise RuntimeError("non-finite loss - lower the LR or check data")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        bsz = images.size(0)
        n += bsz
        sums["loss"] += loss.item() * bsz
        for k, v in parts.items():
            sums[k] += v.item() * bsz
    return {k: v / max(n, 1) for k, v in sums.items()}


@torch.no_grad()
def evaluate(model, loader, criterion, device, num_classes: int,
             conf_thr: float = 0.05) -> dict:
    model.eval()
    total, n = 0.0, 0
    dets, gts = [], []
    for images, targets in loader:
        images, targets = to_device(images, targets, device)
        pred = model(images).float()
        loss, _ = criterion(pred, targets)
        total += loss.item() * images.size(0)
        n += images.size(0)
        dets.extend(postprocess(pred, criterion.stride, conf_thr))
        gts.extend({"boxes": t["boxes"].cpu(), "labels": t["labels"].cpu()}
                   for t in targets)
    return {"val_loss": total / max(n, 1),
            "val_map50": compute_map50(dets, gts, num_classes)}


@torch.no_grad()
def sample_panels(model, train_ds, val_ds, device, n: int, criterion
                  ) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Augmented training samples (GT) and val predictions for logging."""
    names = train_ds.class_names
    aug = []
    for i in range(min(n, len(train_ds))):
        img, tgt = train_ds[i]
        aug.append(draw_boxes(to_uint8_rgb(img), tgt["boxes"], tgt["labels"],
                              names))
    model.eval()
    preds = []
    for i in range(min(n, len(val_ds))):
        img, _ = val_ds[i]
        out = postprocess(model(img[None].to(device)).float(), criterion.stride,
                          conf_thr=0.25)[0]
        preds.append(draw_boxes(to_uint8_rgb(img), out["boxes"], out["labels"],
                                names, out["scores"], (255, 80, 0)))
    return aug, preds


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-json", default="data/annotations_train.json")
    p.add_argument("--val-json", default="data/annotations_val.json")
    p.add_argument("--images-dir", default="data/images")
    p.add_argument("--out-dir", default="runs/exp1")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--img-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument("--warmup-epochs", type=int, default=3)
    p.add_argument("--grad-clip", type=float, default=10.0)
    p.add_argument("--patience", type=int, default=12)
    p.add_argument("--monitor", choices=["val_loss", "val_map50"],
                   default="val_loss")
    p.add_argument("--tracker", choices=["tensorboard", "wandb", "none"],
                   default="tensorboard")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--amp", action="store_true", help="mixed precision (CUDA)")
    p.add_argument("--log-samples", type=int, default=8)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = args.amp and device.type == "cuda"

    train_ds = COCODetectionDataset(
        args.train_json, args.images_dir,
        PreprocessConfig(img_size=args.img_size, train=True), seed=args.seed)
    val_ds = COCODetectionDataset(
        args.val_json, args.images_dir,
        PreprocessConfig(img_size=args.img_size, train=False), seed=args.seed)
    train_loader = build_dataloader(train_ds, args.batch_size, True,
                                    args.workers, args.seed)
    val_loader = build_dataloader(val_ds, args.batch_size, False,
                                  args.workers, args.seed)

    num_classes = train_ds.coco.num_classes
    model = CircuitNet(num_classes).to(device)
    criterion = DetectionLoss(num_classes)
    decay = [p for n, p in model.named_parameters() if p.ndim > 1]
    no_decay = [p for n, p in model.named_parameters() if p.ndim <= 1]
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": args.weight_decay},
         {"params": no_decay, "weight_decay": 0.0}], lr=args.lr)
    steps_per_epoch = len(train_loader)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, warmup_cosine(args.epochs * steps_per_epoch,
                                 args.warmup_epochs * steps_per_epoch))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    stopper = EarlyStopping(args.patience,
                            mode="min" if args.monitor == "val_loss" else "max")
    tracker = Tracker(args.tracker, out_dir, vars(args))
    n_params = sum(p.numel() for p in model.parameters())
    print(f"device={device} params={n_params / 1e6:.2f}M "
          f"train={len(train_ds)} val={len(val_ds)} classes={num_classes}")

    metrics_path = out_dir / "metrics.jsonl"
    metrics_path.write_text("")
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_ds.set_epoch(epoch)      # fresh, reproducible augmentations
        tr = train_one_epoch(model, train_loader, criterion, optimizer,
                             scheduler, scaler, device, args.grad_clip, use_amp)
        ev = evaluate(model, val_loader, criterion, device, num_classes)
        record = {"epoch": epoch, "train_loss": round(tr["loss"], 5),
                  "train_obj": round(tr["obj"], 5),
                  "train_box": round(tr["box"], 5),
                  "train_cls": round(tr["cls"], 5),
                  "val_loss": round(ev["val_loss"], 5),
                  "val_map50": round(ev["val_map50"], 5),
                  "lr": round(optimizer.param_groups[0]["lr"], 8),
                  "seconds": round(time.time() - t0, 1)}
        with metrics_path.open("a") as fh:
            fh.write(json.dumps(record) + "\n")
        tracker.scalars(epoch, {f"{k}": v for k, v in record.items()
                                if k not in ("epoch", "seconds")})
        aug, preds = sample_panels(model, train_ds, val_ds, device,
                                   args.log_samples, criterion)
        tracker.images("augmented_train_samples", aug, epoch)
        tracker.images("val_predictions", preds, epoch)
        print(json.dumps(record))

        should_stop = stopper.step(record[args.monitor])
        if stopper.is_best:
            torch.save({"model": model.state_dict(), "epoch": epoch,
                        "class_names": train_ds.class_names,
                        "args": vars(args)}, out_dir / "best.pt")
        if should_stop:
            print(f"early stopping at epoch {epoch} "
                  f"(best {args.monitor}={stopper.best:.4f})")
            break
    tracker.close()
    print(f"metrics log: {metrics_path}")


if __name__ == "__main__":
    main()
