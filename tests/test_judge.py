"""Handmade Step 6 fixtures exercise ingestion, blinding and agreement without Ollama."""

import json
import pytest

from agreement import agreement, summarize
from judge import parse, request, specification
from review_labels import extract


LABELS = ["Supported", "Partial", "Unsupported", "Abstained"]
CASE = {"id": "R01", "question": "How long?", "answer": "Five epochs",
        "passages": ["A", "B", "C"]}


def test_label_alignment():
    """A changed passage, ID or missing label must stop the import."""
    values = {"B7": "R01", "C8": "How long?", "C9": "Five epochs",
              "C10": "A", "C11": "B", "C12": "C", "C13": "Partial"}
    assert extract(values, [CASE], LABELS) == {"R01": "Partial"}
    for field in ("B7", "C11", "C13"):
        with pytest.raises(ValueError):
            extract({**values, field: ""}, [CASE], LABELS)


def test_blind_request():
    """Only source fields may enter the fresh user message."""
    spec = specification({"name": "mock"})
    payload = request({**CASE, "human": "secret", "method": "secret", "gold": "secret"}, spec)
    assert [m["role"] for m in payload["messages"]] == ["system", "user"]
    assert "secret" not in json.dumps(payload)
    assert json.loads(payload["messages"][1]["content"].splitlines()[0]) == {
        k: CASE[k] for k in ("question", "passages", "answer")}


def test_reject_failed_calls():
    """Never treat incomplete or unrecognized decisions as refusals."""
    spec = specification({"name": "mock"})
    reply = {"done": True, "done_reason": "stop", "text": '{"response":"refusal","supported":"none"}',
             "timings": {"input_tokens": 800}}
    assert parse(reply, spec)["label"] == "Abstained"
    for count, expected in zip(("all", "some", "none"), LABELS[:3]):
        text = json.dumps({"response": "factual", "supported": count})
        assert parse({**reply, "text": text}, spec)["label"] == expected
    for change in ({"text": '{"label":"Perhaps"}'}, {"done_reason": "length"},
                   {"timings": {"input_tokens": 4080}}):
        with pytest.raises(ValueError):
            parse({**reply, **change}, spec)


def test_agreement_and_degenerate_cases():
    """Three of four matches with chance one half implies kappa one half."""
    pairs = [("a", "a"), ("a", "b"), ("b", "b"), ("b", "b")]
    result = agreement(pairs, ["a", "b"])
    assert result["matrix"]["b"]["a"] == 0
    assert result["agreement"] == 0.75 and result["kappa"] == 0.5
    assert agreement([], LABELS)["agreement"] is None
    assert agreement([("a", "a")], ["a"])["kappa"] is None
    assert agreement([("a", "b"), ("b", "a")], ["a", "b"])["kappa"] == -1


def test_refusal_only_has_no_answer_score():
    """A system that always refuses has zero coverage, even with perfect raw agreement."""
    keys = [{"id": "x", "phase": "validation", "abstained": True}]
    results = {"x": {"label": "Abstained", "timings": {"resident_before_request": True, "wall_seconds": 2}}}
    summary = summarize(keys, {"x": "Abstained"}, results, {}, LABELS)
    assert summary["validation"]["agreement"] == 1
    assert summary["coverage"] == 0 and summary["answered"]["agreement"] is None
    with pytest.raises(ValueError):
        summarize(keys, {"x": "Abstained"}, results, results, LABELS)
