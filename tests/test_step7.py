"""Test the controlled comparison on small handmade records with no model calls."""

import pytest

import benchmark_run
from benchmark_run import Calls
from experiment import CONFIGS, PAIRS, message_size, visible
from paired import paired_interval, compare


def test_one_change():
    """The encoder comparison must use dense search on both sides."""
    assert len(CONFIGS) == 8 and len(PAIRS) == 7
    for a, b in PAIRS:
        diff = [field for field in CONFIGS[a] if CONFIGS[a][field] != CONFIGS[b][field]]
        assert len(diff) == 1
        if diff == ["model"]:
            assert a == "dense" and b == "dense12"


def test_budget():
    """Check byte counting, full-word truncation and paragraph offsets with Unicode."""
    chunk = {"text": "Café\n\nα beta", "chunk_id": "one",
             "spans": [{"paragraph_id": "a", "start": 1, "end": 5},
                       {"paragraph_id": "b", "start": 3, "end": 9}]}
    full = message_size("Q", [chunk])
    assert visible("Q", [chunk], full) == [chunk]
    assert visible("Q", [chunk], 1) == []
    result = visible("Q", [chunk, chunk], full - 1)
    assert len(result) == 1 and result[0]["text"] == "Café\n\nα"
    assert result[0]["spans"][-1]["end"] == 4
    assert chunk["spans"][-1]["end"] == 9
    assert message_size("Q", result) <= full - 1


def test_unique_calls(tmp_path, monkeypatch):
    """Count identical calls once, including after a simulated process restart."""
    requests = []
    def fake(payload, digest):
        requests.append(payload)
        return {"timings": {"input_tokens": 20}}
    monkeypatch.setattr(benchmark_run, "chat", fake)
    monkeypatch.setattr(benchmark_run, "ensure_space", lambda path: None)
    payload = {"question": "A", "options": {"num_ctx": 4096, "num_predict": 180}}
    for question in ("A", "A", "B"):
        Calls(tmp_path, {"digest": "demo"})("answer", {**payload, "question": question})
    assert len(requests) == 2
    with pytest.raises(RuntimeError, match="identity"):
        Calls(tmp_path, {"digest": "other"})("answer", payload)


def test_pairing_and_nulls():
    """Never silently compare different eligibility sets or include missing judge labels."""
    stats = compare({"a": {"yes_no": 0}, "b": {}}, {"a": {"yes_no": 1}, "b": {"yes_no": 0}},
                    {"a": "x", "b": "y"}, {"seed": 42, "iterations": 50})
    assert stats["yes_no"]["difference"] == 1 and stats["yes_no"]["n"] == 1
    assert stats["yes_no"]["ci95"] is None
    assert stats["supported_given_answer"]["difference"] is None
    with pytest.raises(ValueError):
        compare({}, {"q": {}}, {"q": "p"}, {})


def test_resample_by_paper():
    """Repeated question rows on a paper travel together in a paired bootstrap."""
    observations = [("x", 0, 1), ("x", 1, 0), ("y", 0, 1)]
    result = paired_interval(observations)
    assert result["difference"] == pytest.approx(1 / 3)
    assert result["ci95"] == [0, 1]
    assert result == paired_interval(observations)


def test_partial_paper_cannot_enter_preview(tmp_path):
    """A partially processed paper must not change the common denominator."""
    from interim import completed_prefix
    questions = [{"paper_id": "a", "question_id": "q1"},
                 {"paper_id": "b", "question_id": "q2"},
                 {"paper_id": "b", "question_id": "q3"}]
    for q in questions:
        for name in CONFIGS:
            if name == "five" and q["question_id"] == "q3":
                continue
            path = benchmark_run.rows_path(tmp_path, name, q["question_id"])
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
    assert completed_prefix(tmp_path, questions) == [[questions[0]]]


def test_flagged_refusal_does_not_count_as_supported_answer(tmp_path):
    """Keep the raw judge label for an unconventional refusal outside answer coverage."""
    from interim import accounting
    row = {"question_id": "q", "answer": {"abstained": True}, "calls": [], "error": None,
           "scores": {"faithfulness": "Supported"}}
    result = accounting(tmp_path, {"one": [row]})
    assert len(result["flag_disagreements"]) == 1
    assert not result["substantive_labels"]
