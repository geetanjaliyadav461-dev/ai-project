"""Phase 3: agentic RAG auditor for a COCO dataset and its training log.

Pipeline
--------
1. *Ingest*   COCO JSON + ``metrics.jsonl`` -> semantically meaningful chunks
              (dataset summary, per-class, per-image groups, per-epoch groups).
2. *Embed*    sentence-transformers (default) or TF-IDF fallback -> in-memory
              cosine vector store.
3. *Retrieve* top-k chunks are injected as grounding context for each query.
4. *Act*      the LLM (Anthropic Messages API) may call Python tools that
              compute exact statistics over the full JSON - retrieval alone
              cannot do arithmetic over thousands of boxes.

``--mode dry-run`` executes retrieval + scripted tool calls with no LLM so the
whole flow is testable offline.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

DEFAULT_MODEL = os.environ.get("AUDITOR_MODEL", "claude-sonnet-5-5")


# --------------------------------------------------------------------------
# Data access
# --------------------------------------------------------------------------
class AuditData:
    """Flattened, query-friendly view over the COCO file and metrics log."""

    def __init__(self, coco_path: Path, metrics_path: Path | None) -> None:
        self.coco = json.loads(Path(coco_path).read_text())
        self.cat_name = {c["id"]: c["name"] for c in self.coco["categories"]}
        self.images = {im["id"]: im for im in self.coco["images"]}
        self.rows: list[dict] = []
        for a in self.coco["annotations"]:
            im = self.images[a["image_id"]]
            _, _, w, h = a["bbox"]
            self.rows.append({
                "ann_id": a["id"], "image_id": a["image_id"],
                "file": im["file_name"], "category": self.cat_name[a["category_id"]],
                "w": w, "h": h, "area": w * h,
                "rel_area": w * h / (im["width"] * im["height"]),
                "aspect": w / h if h else math.inf, "score": a.get("score"),
                "bbox": [round(v, 1) for v in a["bbox"]],
            })
        self.metrics: list[dict] = []
        if metrics_path and Path(metrics_path).exists():
            self.metrics = [json.loads(line) for line in
                            Path(metrics_path).read_text().splitlines()
                            if line.strip()]

    def select(self, category: str | None = None) -> list[dict]:
        if not category:
            return self.rows
        return [r for r in self.rows if r["category"].lower() == category.lower()]


def _pct(values: list[float], q: float) -> float:
    return float(np.percentile(values, q)) if values else float("nan")


# --------------------------------------------------------------------------
# Chunking
# --------------------------------------------------------------------------
@dataclass
class Chunk:
    chunk_id: str
    source: str
    text: str
    meta: dict = field(default_factory=dict)


def build_chunks(data: AuditData, images_per_chunk: int = 6,
                 epochs_per_chunk: int = 5) -> list[Chunk]:
    chunks: list[Chunk] = []
    n_img, n_ann = len(data.images), len(data.rows)
    per_cat = {n: sum(r["category"] == n for r in data.rows)
               for n in data.cat_name.values()}
    areas = [r["area"] for r in data.rows]
    chunks.append(Chunk(
        "dataset:summary", "coco",
        f"Dataset summary: {n_img} images, {n_ann} annotations, "
        f"{len(per_cat)} classes ({', '.join(per_cat)}). Annotations per class: "
        f"{json.dumps(per_cat)}. Mean annotations per image "
        f"{n_ann / max(n_img, 1):.2f}. Box area (px^2): median "
        f"{_pct(areas, 50):.0f}, p5 {_pct(areas, 5):.0f}, p95 {_pct(areas, 95):.0f}."))
    for name in per_cat:
        rows = data.select(name)
        a = [r["area"] for r in rows]
        sc = [r["score"] for r in rows if r["score"] is not None]
        chunks.append(Chunk(
            f"class:{name}", "coco",
            f"Class '{name}': {len(rows)} boxes ({len(rows) / max(n_ann, 1):.1%} "
            f"of all). Area px^2 min {min(a, default=0):.0f}, median "
            f"{_pct(a, 50):.0f}, max {max(a, default=0):.0f}. Mean auto-label "
            f"confidence {statistics.fmean(sc) if sc else float('nan'):.2f}.",
            {"class": name}))
    ids = sorted(data.images)
    for i in range(0, len(ids), images_per_chunk):
        lines = []
        for iid in ids[i:i + images_per_chunk]:
            im = data.images[iid]
            rows = [r for r in data.rows if r["image_id"] == iid]
            lines.append(f"Image {iid} ({im['file_name']}, {im['width']}x"
                         f"{im['height']}) has {len(rows)} boxes:")
            lines += [f"  ann {r['ann_id']} {r['category']} bbox_xywh="
                      f"{r['bbox']} area={r['area']:.0f}px2 "
                      f"({r['rel_area']:.4%} of image) score={r['score']}"
                      for r in rows]
        chunks.append(Chunk(f"images:{ids[i]}-{ids[min(i + images_per_chunk, len(ids)) - 1]}",
                            "coco", "\n".join(lines)))
    if data.metrics:
        best = min(data.metrics, key=lambda m: m["val_loss"])
        chunks.append(Chunk(
            "metrics:summary", "metrics",
            f"Training summary: {len(data.metrics)} epochs logged. Best val_loss "
            f"{best['val_loss']} at epoch {best['epoch']}. Final epoch: "
            f"{json.dumps(data.metrics[-1])}."))
        for i in range(0, len(data.metrics), epochs_per_chunk):
            part = data.metrics[i:i + epochs_per_chunk]
            chunks.append(Chunk(
                f"metrics:epochs {part[0]['epoch']}-{part[-1]['epoch']}",
                "metrics", "Epoch metrics:\n" + "\n".join(
                    json.dumps(m) for m in part)))
    return chunks


# --------------------------------------------------------------------------
# Embeddings + vector store
# --------------------------------------------------------------------------
class TfidfEmbedder:
    """Offline fallback embedder (also handy for tests)."""

    def __init__(self) -> None:
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        self.fitted = False

    def encode(self, texts: list[str]) -> np.ndarray:
        if not self.fitted:
            self.vec.fit(texts)
            self.fitted = True
        mat = self.vec.transform(texts).toarray().astype(np.float32)
        return mat / np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-9)


class SentenceTransformerEmbedder:
    def __init__(self, name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(name)

    def encode(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, normalize_embeddings=True,
                                 show_progress_bar=False).astype(np.float32)


class VectorStore:
    """In-memory cosine-similarity store with on-disk persistence."""

    def __init__(self, embedder) -> None:
        self.embedder = embedder
        self.chunks: list[Chunk] = []
        self.matrix = np.zeros((0, 0), dtype=np.float32)

    def add(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self.matrix = self.embedder.encode([c.text for c in chunks])

    def search(self, query: str, k: int = 4) -> list[tuple[float, Chunk]]:
        q = self.embedder.encode([query])[0]
        scores = self.matrix @ q
        top = np.argsort(-scores)[:k]
        return [(float(scores[i]), self.chunks[i]) for i in top]

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "embeddings.npy", self.matrix)
        (directory / "chunks.json").write_text(json.dumps(
            [c.__dict__ for c in self.chunks]))


# --------------------------------------------------------------------------
# Tools (exact computation over the JSON)
# --------------------------------------------------------------------------
class AuditTools:
    def __init__(self, data: AuditData) -> None:
        self.data = data

    # -- tool implementations -------------------------------------------
    def find_small_boxes(self, max_relative_area: float = 0.0005,
                         max_pixel_area: float | None = None,
                         category: str | None = None, limit: int = 8) -> dict:
        rows = self.data.select(category)
        if max_pixel_area is not None:
            bad = [r for r in rows if r["area"] <= max_pixel_area]
        else:
            bad = [r for r in rows if r["rel_area"] <= max_relative_area]
        bad.sort(key=lambda r: r["area"])
        by_class: dict[str, int] = {}
        for r in bad:
            by_class[r["category"]] = by_class.get(r["category"], 0) + 1
        return {
            "criterion": (f"area <= {max_pixel_area} px^2" if max_pixel_area
                          is not None else
                          f"area <= {max_relative_area:.4%} of image area"),
            "total_boxes_checked": len(rows), "flagged": len(bad),
            "flagged_fraction": round(len(bad) / max(len(rows), 1), 4),
            "flagged_by_class": by_class,
            "affected_images": len({r["image_id"] for r in bad}),
            "smallest_examples": [
                {k: r[k] for k in ("ann_id", "file", "category", "bbox", "area",
                                   "score")} for r in bad[:limit]]}

    def class_balance(self) -> dict:
        counts = {n: 0 for n in self.data.cat_name.values()}
        for r in self.data.rows:
            counts[r["category"]] += 1
        total = sum(counts.values()) or 1
        props = {k: v / total for k, v in counts.items()}
        nz = [v for v in counts.values() if v]
        ent = -sum(p * math.log(p) for p in props.values() if p)
        norm_ent = ent / math.log(len(counts)) if len(counts) > 1 else 1.0
        thresh = 0.5 / len(counts)
        return {
            "counts": counts,
            "proportions": {k: round(v, 4) for k, v in props.items()},
            "imbalance_ratio_max_over_min": (round(max(nz) / min(nz), 2)
                                             if nz else None),
            "normalised_entropy": round(norm_ent, 3),
            "classes_with_zero_boxes": [k for k, v in counts.items() if not v],
            "underrepresented_classes": [k for k, v in props.items()
                                         if v < thresh],
            "note": f"underrepresented = share < {thresh:.1%} "
                    "(half of a uniform share)"}

    def bbox_area_stats(self, category: str | None = None) -> dict:
        rows = self.data.select(category)
        if not rows:
            return {"error": f"no boxes for category {category!r}"}
        a = [r["area"] for r in rows]
        rel = [r["rel_area"] for r in rows]
        return {"category": category or "all", "n": len(rows),
                "area_px2": {"min": min(a), "p5": _pct(a, 5),
                             "median": _pct(a, 50), "mean": statistics.fmean(a),
                             "p95": _pct(a, 95), "max": max(a)},
                "relative_area_pct": {"min": min(rel) * 100,
                                      "median": _pct(rel, 50) * 100,
                                      "max": max(rel) * 100}}

    def find_aspect_ratio_outliers(self, max_ratio: float = 6.0,
                                   limit: int = 8) -> dict:
        bad = [r for r in self.data.rows
               if r["aspect"] > max_ratio or r["aspect"] < 1 / max_ratio]
        bad.sort(key=lambda r: -max(r["aspect"], 1 / max(r["aspect"], 1e-9)))
        return {"criterion": f"w/h > {max_ratio} or < {1 / max_ratio:.3f}",
                "flagged": len(bad), "examples": [
                    {k: r[k] for k in ("ann_id", "file", "category", "bbox")}
                    for r in bad[:limit]]}

    def annotation_coverage(self) -> dict:
        per_img = {iid: 0 for iid in self.data.images}
        for r in self.data.rows:
            per_img[r["image_id"]] += 1
        vals = list(per_img.values())
        return {"images": len(vals),
                "images_without_annotations": [
                    self.data.images[i]["file_name"]
                    for i, n in per_img.items() if n == 0][:20],
                "boxes_per_image": {"min": min(vals), "median": _pct(vals, 50),
                                    "max": max(vals)}}

    def training_diagnostics(self, patience: int = 5) -> dict:
        m = self.data.metrics
        if not m:
            return {"error": "no training metrics were ingested"}
        best = min(m, key=lambda e: e["val_loss"])
        last = m[-1]
        since = last["epoch"] - best["epoch"]
        tail = m[-patience:]
        val_rising = len(tail) >= 2 and all(
            b["val_loss"] >= a["val_loss"] for a, b in zip(tail, tail[1:]))
        train_falling = len(tail) >= 2 and tail[-1]["train_loss"] < tail[0]["train_loss"]
        return {
            "epochs_logged": len(m), "best_epoch": best["epoch"],
            "best_val_loss": best["val_loss"],
            "best_val_map50": max(e.get("val_map50", 0) for e in m),
            "final_train_loss": last["train_loss"], "final_val_loss": last["val_loss"],
            "generalisation_gap_final": round(last["val_loss"] - last["train_loss"], 4),
            "epochs_since_best": since,
            "overfitting_suspected": bool(since >= patience and val_rising
                                          and train_falling),
            "early_stop_would_have_triggered_at": (
                best["epoch"] + patience if since >= patience else None)}

    # -- registry --------------------------------------------------------
    def dispatch(self, name: str, args: dict) -> dict:
        fn = getattr(self, name, None)
        if name not in TOOL_NAMES or fn is None:
            return {"error": f"unknown tool {name!r}"}
        return fn(**args)


TOOL_SPECS = [
    {"name": "find_small_boxes",
     "description": "Scan every bounding box and flag suspiciously small ones "
                    "(by relative area or absolute pixel area). Use for label-"
                    "noise / false-positive questions.",
     "input_schema": {"type": "object", "properties": {
         "max_relative_area": {"type": "number", "description":
                               "Fraction of image area, default 0.0005"},
         "max_pixel_area": {"type": "number", "description":
                            "Absolute px^2 threshold (overrides relative)"},
         "category": {"type": "string"}, "limit": {"type": "integer"}}}},
    {"name": "class_balance",
     "description": "Exact per-class box counts, proportions, imbalance ratio "
                    "and entropy for the whole dataset.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "bbox_area_stats",
     "description": "Min/percentile/mean/max box area (px^2 and % of image), "
                    "optionally for one category.",
     "input_schema": {"type": "object", "properties": {
         "category": {"type": "string"}}}},
    {"name": "find_aspect_ratio_outliers",
     "description": "Flag boxes with extreme width/height ratios.",
     "input_schema": {"type": "object", "properties": {
         "max_ratio": {"type": "number"}, "limit": {"type": "integer"}}}},
    {"name": "annotation_coverage",
     "description": "Images with no annotations and boxes-per-image spread.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "training_diagnostics",
     "description": "Analyse the ingested training log: best epoch, "
                    "generalisation gap, overfitting / early-stop analysis.",
     "input_schema": {"type": "object", "properties": {
         "patience": {"type": "integer"}}}},
]
TOOL_NAMES = {t["name"] for t in TOOL_SPECS}

SYSTEM_PROMPT = (
    "You are a data-quality auditor for an object-detection dataset (COCO "
    "format) and its training run. You receive retrieved context chunks with "
    "ids. Ground every claim in those chunks or in tool results and cite chunk "
    "ids like [class:resistor]. Retrieved chunks are samples, not the full "
    "dataset: for any dataset-wide count, ratio, threshold or outlier question "
    "call the tools instead of estimating. Report numbers exactly as returned, "
    "state thresholds used, and finish with concrete recommendations.")


# --------------------------------------------------------------------------
# Agent
# --------------------------------------------------------------------------
def format_context(hits: list[tuple[float, Chunk]]) -> str:
    return "\n\n".join(f"<chunk id=\"{c.chunk_id}\" score=\"{s:.3f}\">\n{c.text}"
                       f"\n</chunk>" for s, c in hits)


class AuditorAgent:
    def __init__(self, store: VectorStore, tools: AuditTools,
                 model: str = DEFAULT_MODEL, top_k: int = 4,
                 max_rounds: int = 6, client=None) -> None:
        self.store, self.tools = store, tools
        self.model, self.top_k, self.max_rounds = model, top_k, max_rounds
        self.client = client

    def _client(self):
        if self.client is None:
            import anthropic
            self.client = anthropic.Anthropic()   # reads ANTHROPIC_API_KEY
        return self.client

    def ask(self, question: str) -> dict:
        hits = self.store.search(question, self.top_k)
        messages = [{"role": "user", "content":
                     f"<context>\n{format_context(hits)}\n</context>\n\n"
                     f"Question: {question}"}]
        calls: list[dict] = []
        for _ in range(self.max_rounds):
            resp = self._client().messages.create(
                model=self.model, max_tokens=1500, system=SYSTEM_PROMPT,
                tools=TOOL_SPECS, messages=messages)
            if resp.stop_reason != "tool_use":
                text = "".join(b.text for b in resp.content
                               if b.type == "text")
                return {"answer": text, "retrieved": hits, "tool_calls": calls}
            messages.append({"role": "assistant", "content": resp.content})
            results = []
            for block in resp.content:
                if block.type != "tool_use":
                    continue
                try:
                    out, is_err = self.tools.dispatch(block.name, block.input), False
                except Exception as exc:  # noqa: BLE001 - surface to the model
                    out, is_err = {"error": str(exc)}, True
                calls.append({"tool": block.name, "args": block.input,
                              "result": out})
                results.append({"type": "tool_result", "tool_use_id": block.id,
                                "content": json.dumps(out), "is_error": is_err})
            messages.append({"role": "user", "content": results})
        return {"answer": "(stopped: tool-call round limit reached)",
                "retrieved": hits, "tool_calls": calls}

    def ask_dry(self, question: str, scripted: list[tuple[str, dict]]) -> dict:
        """Retrieval + deterministic tool calls, no LLM."""
        hits = self.store.search(question, self.top_k)
        calls = [{"tool": n, "args": a, "result": self.tools.dispatch(n, a)}
                 for n, a in scripted]
        return {"answer": "[dry-run: no LLM call - raw tool output above]",
                "retrieved": hits, "tool_calls": calls}


DEMO_QUERIES = [
    {"q": "Give me an overview of the dataset: size, classes, and whether the "
          "class distribution is healthy.",
     "dry": [("class_balance", {})]},
    {"q": "Are there suspiciously small bounding boxes that could be "
          "auto-labelling false positives? Which images are affected?",
     "dry": [("find_small_boxes", {"max_relative_area": 0.0005}),
             ("bbox_area_stats", {})]},
    {"q": "Did the training run overfit, and at which epoch should early "
          "stopping have kicked in?",
     "dry": [("training_diagnostics", {"patience": 5})]},
    {"q": "What do the annotations for the first few images look like?",
     "dry": []},
]


def render(question: str, result: dict) -> str:
    lines = [f"### Q: {question}", "", "**Retrieved chunks**"]
    lines += [f"- `{c.chunk_id}` (cosine {s:.3f})" for s, c in result["retrieved"]]
    for call in result["tool_calls"]:
        lines += ["", f"**Tool call** `{call['tool']}({json.dumps(call['args'])})`",
                  "```json", json.dumps(call["result"], indent=2)[:1800], "```"]
    lines += ["", "**Answer**", "", result["answer"], ""]
    return "\n".join(lines)


def build_agent(args: argparse.Namespace) -> AuditorAgent:
    data = AuditData(Path(args.coco), Path(args.metrics) if args.metrics else None)
    embedder = (TfidfEmbedder() if args.embedder == "tfidf"
                else SentenceTransformerEmbedder())
    store = VectorStore(embedder)
    store.add(build_chunks(data))
    if args.index_dir:
        store.save(Path(args.index_dir))
    print(f"indexed {len(store.chunks)} chunks "
          f"({len(data.rows)} annotations, {len(data.metrics)} epochs)",
          file=sys.stderr)
    return AuditorAgent(store, AuditTools(data), args.model, args.top_k)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--coco", default="data/annotations.json")
    p.add_argument("--metrics", default="runs/exp1/metrics.jsonl")
    p.add_argument("--mode", choices=["demo", "dry-run", "interactive"],
                   default="demo")
    p.add_argument("--embedder", choices=["st", "tfidf"], default="st")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--top-k", type=int, default=4)
    p.add_argument("--index-dir", default=None)
    p.add_argument("--log-path", default="outputs/audit_demo.md")
    args = p.parse_args()
    agent = build_agent(args)

    if args.mode == "interactive":
        while True:
            try:
                q = input("audit> ").strip()
            except EOFError:
                break
            if q in ("", "exit", "quit"):
                break
            print(render(q, agent.ask(q)))
        return
    report = []
    for item in DEMO_QUERIES:
        res = (agent.ask_dry(item["q"], item["dry"]) if args.mode == "dry-run"
               else agent.ask(item["q"]))
        text = render(item["q"], res)
        print(text)
        report.append(text)
    log = Path(args.log_path)
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text("\n".join(report))
    print(f"demo log written to {log}", file=sys.stderr)


if __name__ == "__main__":
    main()
