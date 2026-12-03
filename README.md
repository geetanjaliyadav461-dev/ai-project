# Automated Curation, Vision Training & LLM Data Auditing

End-to-end pipeline: **scrape → zero-shot auto-label → COCO → custom CNN
detector (from scratch) → agentic RAG auditor**. Target domain: *circuit-board
components* (integrated circuits, capacitors, resistors, connectors).

```
Playwright ──► images ──► Grounding DINO (+SAM) ──► COCO JSON ──► validate/split
                                                        │
                    OpenCV affine pipeline ◄────────────┤
                    (dataset.py)                         │
                         │                               │
                    CircuitNet + custom loss/loop        │
                    (train.py) ── metrics.jsonl ──┐      │
                                                   ▼      ▼
                                   chunk → embed → vector store → LLM + tools
                                                  (llm_auditor.py)
```

| File | Purpose |
|---|---|
| `collect_and_annotate.py` | Playwright scraper, Grounding DINO / SAM labelling, COCO writer, schema validator, train/val split |
| `dataset.py` | COCO parser, matrix-based OpenCV geometry, `Dataset`/`DataLoader` |
| `train.py` | `CircuitNet`, focal+GIoU+CE loss, manual loop, warm-up/cosine LR, early stopping, TensorBoard/W&B |
| `llm_auditor.py` | Chunking, embeddings, vector store, tool-calling agent, demo queries |
| `tools/make_synthetic_coco.py` | Synthetic COCO data for smoke tests |
| `tests/` | Geometry and auditor tests |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
playwright install chromium
export ANTHROPIC_API_KEY=...        # Phase 3 only (not needed for --mode dry-run)
```

## Run

```bash
# Phase 1 – scrape >=150 images, auto-label, validate COCO, split train/val
python collect_and_annotate.py all --target 180 --with-masks

# Phase 2 – train (TensorBoard: `tensorboard --logdir runs`; or --tracker wandb)
python train.py --epochs 60 --batch-size 16

# Phase 3 – RAG auditor demo (writes outputs/audit_demo.md) or interactive
python llm_auditor.py --coco data/annotations.json --metrics runs/exp1/metrics.jsonl
python llm_auditor.py --mode interactive

# Tests (no GPU needed)
pytest -q tests
```

`collect_and_annotate.py validate` exits non-zero on any schema violation, so
Phase 2 cannot start on a malformed file. Pipeline smoke test without scraping:
`python tools/make_synthetic_coco.py --out data_synth`.

## Phase 1 notes

* **Scraping** – Playwright drives Bing Images, reads each tile's original-size
  URL, scrolls until enough candidates exist, then downloads, rejects images
  with short side < 640 px, de-duplicates by SHA-1 and records provenance in
  `sources.json`. Selectors on third-party sites can change; if scraping
  breaks, adjust `a.iusc` or drop your own images into `data/images/`.
  Check image licensing before redistributing the dataset.
* **Auto-labelling** – Grounding DINO (tiny) with a text prompt built from the
  class list; phrases are mapped back to classes, then per-class NMS.
  `--with-masks` refines each box with SAM and stores real polygons.
* **COCO** – `bbox=[x,y,w,h]`, `area`, `iscrowd`, polygon `segmentation`
  (box rectangle if no mask), plus `score` (auto-label confidence, extra key
  allowed by COCO consumers). `validate_coco` checks required keys, unique IDs,
  referential integrity, bbox bounds, area consistency, polygon validity and
  file existence.
* Auto-labels are noisy by construction – that is what Phase 3 audits.

## Preprocessing geometry (dataset.py)

Everything is a 3×3 matrix: `M = Affine · Letterbox`. The image is warped once
(`cv2.warpAffine`), polygons are transformed with the same `M`, boxes are
re-derived from the transformed polygon points (tighter than transforming four
box corners under rotation), then clipped to the canvas. Instances with
< 30 % of their area visible or < 2 px sides are dropped. Masks are rasterised
from the transformed polygons.

**Half-pixel correctness.** COCO coordinates are pixel *edges*; `warpAffine`
uses pixel *centres*. The image warp uses `T(-0.5)·M·T(+0.5)`; masks are
rasterised with the matching shift. `test_pixel_centre_convention_matters_when_upscaling`
shows the naïve matrix is measurably off.

**Reproducibility.** Per-sample RNG = `default_rng([seed, epoch, index])`, so
augmentations are identical regardless of worker count and differ each epoch
via `set_epoch`.

## Phase 2 – Architecture decisions (CircuitNet, ≈5 M params)

| Decision | Choice | Why |
|---|---|---|
| Stem | 3×3 s2 + 3×3, 32 ch | Small kernels stack to a larger receptive field with fewer params than a 7×7 stem; components are small, so early downsampling is gentle. |
| Depth | 3 stages (64/128/256 ch), 1-2-2 residual blocks | ~150 images is tiny; a shallow net limits overfitting, but depth still reaches a ~100 px receptive field. |
| Kernels | 3×3 throughout, one 1×1 lateral | Best params/receptive-field trade-off; the 1×1 projects channels. |
| Skip connections | Identity residuals, **zero-initialised last BN γ** | Eases optimisation from scratch; each block starts as identity. |
| Dilated block | 3×3, dilation 2 at stride 16 | Larger context (board layout) with no extra downsampling. |
| Fusion | Stride-16 features upsampled and added to stride-8 | Small parts need high resolution; deep features supply semantics (a one-level FPN). |
| Head | Anchor-free, stride 8: objectness + 4 box + C classes | Nothing to tune (no anchors); 32×32 grid at 256 px. |
| Box param. | centre `2σ(t)−0.5`, size `exp(t)·4·stride` | Allows neighbour-cell assignment and keeps sizes positive. |
| Loss | focal (objectness) + GIoU (box) + CE (class) | Focal handles ~99 % negative cells; GIoU gives gradients for non-overlapping boxes. |
| Assignment | centre cell + nearest horizontal/vertical neighbour | 3× more positives, matching the decoder's offset range. |
| Optimiser | AdamW, no decay on BN/bias, warm-up + cosine, grad-clip 10 | Stable from-scratch training; scheduler stepped per iteration. |
| Stopping | patience on `val_loss` (or `val_map50`), best checkpoint saved | |

Tracking logs, per epoch: all loss components, val loss, mAP@0.5, LR, a panel
of **augmented training samples with GT boxes**, and val predictions.
`runs/<exp>/metrics.jsonl` is the hand-off to Phase 3.

## Phase 3 – Agentic RAG auditor

* **Chunking** – dataset summary, one chunk per class, groups of images
  (their boxes, areas, scores), a training summary and groups of epochs.
* **Embedding** – `all-MiniLM-L6-v2` (or `--embedder tfidf` offline) in an
  in-memory cosine store (`--index-dir` persists it).
* **Grounding** – top-k chunks are placed in `<context>` with their IDs; the
  system prompt requires citing them.
* **Tools** – retrieval can't do arithmetic over every box, so the LLM can call
  `find_small_boxes`, `class_balance`, `bbox_area_stats`,
  `find_aspect_ratio_outliers`, `annotation_coverage`, `training_diagnostics`.
  They operate on the full JSON; the agent loops until the model stops asking
  for tools and returns tool errors as `is_error` results.
* Model is set with `--model` / `AUDITOR_MODEL`.

### Demo run (offline `dry-run`, synthetic data)

Produced with `python llm_auditor.py --mode dry-run --embedder tfidf` on
`tools/make_synthetic_coco.py` output (30 images, 168 boxes, 4 classes). Real
output of retrieval + tools, with the LLM step skipped:

```
indexed 15 chunks (168 annotations, 20 epochs)
Q: ...whether the class distribution is healthy.
  retrieved: dataset:summary (0.189), class:connector, class:capacitor ...
  tool class_balance -> counts {IC: 79, capacitor: 48, resistor: 27, connector: 14}
                        imbalance_ratio 5.64, underrepresented ['connector']
Q: Are there suspiciously small bounding boxes ...?
  tool find_small_boxes(max_relative_area=0.0005) -> flagged 13/168 (7.74 %),
       13 images affected, by class {capacitor: 7, resistor: 2, IC: 4}
```

Full log: `outputs/audit_demo_dryrun.md`.

### Demo run (real data, with LLM) — to fill in after your run

Paste the content of `outputs/audit_demo.md`, the first lines of
`runs/exp1/metrics.jsonl`, and a TensorBoard/W&B screenshot here.

## Testing status

`pytest -q tests` (13 tests): affine/letterbox boxes vs. actual warped pixels,
mask IoU under random affines, half-pixel convention, flips, clipping and
visibility filtering, RNG reproducibility, tool maths vs. manual computation,
overfit detection, retrieval, and the full tool-call loop with a scripted
client. `train.py` and the scraper need PyTorch / network / GPU and should be
smoke-tested with `tools/make_synthetic_coco.py` first.

## Known limitations

* A 150-image, auto-labelled dataset trained from scratch will yield modest
  mAP; the point is a correct, reproducible pipeline.
* Stride-8 single-scale head: very small or very large parts degrade.
* Overlapping GTs that map to the same cell overwrite each other in the
  objectness target.
