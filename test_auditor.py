"""Auditor tests: chunking, retrieval and tool maths (offline, TF-IDF)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import llm_auditor as la  # noqa: E402
import make_synthetic_coco as syn  # noqa: E402


def _data(tmp_path: Path):
    out = tmp_path / "synth_auditor"
    syn.make(out, 30, 0)
    return la.AuditData(out / "annotations.json", out / "metrics.jsonl")


def test_tools_match_manual_computation(tmp_path):
    data = _data(tmp_path)
    tools = la.AuditTools(data)
    bal = tools.class_balance()
    assert sum(bal["counts"].values()) == len(data.rows)
    manual = sum(1 for r in data.rows if r["rel_area"] <= 0.0005)
    assert tools.find_small_boxes(0.0005)["flagged"] == manual
    px = tools.find_small_boxes(max_pixel_area=60)
    assert all(e["area"] <= 60 for e in px["smallest_examples"])
    assert tools.bbox_area_stats("capacitor")["n"] == bal["counts"]["capacitor"]


def test_training_diagnostics_detects_overfit(tmp_path):
    diag = la.AuditTools(_data(tmp_path)).training_diagnostics(patience=5)
    assert diag["best_epoch"] == 9 and diag["overfitting_suspected"]


def test_retrieval_and_dispatch(tmp_path):
    data = _data(tmp_path)
    store = la.VectorStore(la.TfidfEmbedder())
    store.add(la.build_chunks(data))
    hits = store.search("how many epochs, best val_loss training", 3)
    assert any(c.source == "metrics" for _, c in hits)
    hits = store.search("resistor class box count", 3)
    assert "class:resistor" in [c.chunk_id for _, c in hits]
    assert "error" in la.AuditTools(data).dispatch("rm_rf", {})


def test_agent_tool_loop_with_fake_client(tmp_path):
    """Drive AuditorAgent.ask with a scripted fake Anthropic client."""
    from types import SimpleNamespace as NS
    data = _data(tmp_path)
    store = la.VectorStore(la.TfidfEmbedder())
    store.add(la.build_chunks(data))
    replies = [
        NS(stop_reason="tool_use", content=[NS(type="tool_use", id="t1",
           name="class_balance", input={})]),
        NS(stop_reason="end_turn", content=[NS(type="text", text="done")])]
    seen = []

    class FakeClient:
        class messages:  # noqa: N801
            @staticmethod
            def create(**kw):
                seen.append(kw["messages"][-1])
                return replies.pop(0)

    agent = la.AuditorAgent(store, la.AuditTools(data), client=FakeClient)
    res = agent.ask("class imbalance?")
    assert res["answer"] == "done" and res["tool_calls"][0]["tool"] == "class_balance"
    tool_msg = seen[-1]["content"][0]
    assert tool_msg["type"] == "tool_result" and json.loads(tool_msg["content"])
