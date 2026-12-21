"""Reranker benchmark artifacts must record whether the reranker actually ran."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _load(name: str) -> dict:
    return json.loads((ROOT / name).read_text())


def test_postrerank_artifact_records_available_reranker():
    d = _load("results_postrerank.json")
    r = d["retriever"]
    assert r["reranker_requested"] is True
    assert r["reranker_model"] == "BAAI/bge-reranker-base"
    assert r["reranker_available"] is True
    assert r["reranker_error"] is None
    assert d["summary"]["context_precision"] > 0.0494


def test_baseline_artifact_has_no_reranker():
    d = _load("results_postrerank_baseline.json")
    r = d["retriever"]
    assert r["reranker_requested"] is False
    assert r["reranker_available"] is False
    assert abs(d["summary"]["context_precision"] - 0.0494) < 0.001


def test_reranker_records_load_error_when_encoder_missing(monkeypatch):
    import src.retriever as retriever

    monkeypatch.setattr(retriever, "CrossEncoder", None)
    r = retriever.CrossEncoderReranker()
    assert r.is_available() is False
    assert r.load_error and "import" in r.load_error
