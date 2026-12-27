"""Handmade checks for the local claim judge. No hardware or network required."""

import json
import pytest

from claim_judge import aggregate, assess, request, sources
from compare_judges import compare
from verify_claims import check_request, decide, evidence, grounded_claims


SPEC = {"model": {"name": "mock"}, "refusal": "Insufficient evidence.", "options": {},
        "rubric": {"rules": []}, "instructions": "Check"}
CASE = {"id": "demo", "question": "Which colors?", "answer": "Green and blue",
        "passages": ["We used green. Blue was excluded.", "Other colors were discussed."]}


def test_only_full_refusal_is_automatic(tmp_path):
    """A refusal followed by factual content still requires claim checking."""
    pure = {**CASE, "answer": " Insufficient evidence. "}
    assert assess(pure, SPEC, tmp_path, True)["model_calls"] == 0
    with pytest.raises(ValueError, match="Missing cached"):
        assess({**CASE, "answer": "Insufficient evidence. Green was used."}, SPEC, tmp_path, True)


def test_source_and_prompt_boundaries():
    """A wrong draft citation can be replaced without ever sending labels or retrieval settings."""
    case = {**CASE, "method": "secret", "human": "secret", "gold": "secret"}
    draft = {"claims": [{"claim": "Green", "source": "P2S1"},
                        {"claim": "blue", "source": "P1S1"}]}
    rows = evidence(case, draft)
    assert rows["C1"]["quote"] == "We used green."
    assert rows["C2"]["quote"] == "Blue was excluded."
    assert rows["C1"]["context"] in case["passages"][0]
    for payload in [request(case, SPEC), check_request(case, rows, SPEC)]:
        assert "secret" not in json.dumps(payload)
        assert [m["role"] for m in payload["messages"]] == ["system", "user"]
    reply = {"done": True, "done_reason": "stop",
             "text": json.dumps({"C1": "Supported", "C2": "Contradicted"})}
    assert decide(case, rows, reply)["label"] == "Partial"
    with pytest.raises(ValueError, match="Missing or extra"):
        decide(case, rows, {**reply, "text": '{"C1":"Supported"}'})


def test_no_quote_no_credit():
    """Even a positive model judgment needs an actual passage quote."""
    text = sources(CASE["passages"])
    claim = {"claim": "Green", "source": "NONE", "verdict": "Supported"}
    assert aggregate([claim], text)["label"] == "Unsupported"
    assert aggregate([{**claim, "source": "P1S1"}], text)["label"] == "Supported"
    with pytest.raises(ValueError, match="unknown source"):
        aggregate([{**claim, "source": "P99S1"}], text)
    with pytest.raises(ValueError):
        aggregate([], text)


def test_no_invented_claims():
    """A draft importing facts outside the answer falls back to original answer spans."""
    answer = "We used green. We measured length."
    draft = {"claims": [{"claim": "We tested blue", "source": "P1S2"}]}
    assert [row["claim"] for row in grounded_claims(answer, draft)] == ["We used green", "We measured length"]


def test_matching_case_ids_required():
    """No silent case loss when comparing two runs."""
    with pytest.raises(ValueError, match="Mismatched"):
        compare([], {"demo": "Supported"}, {}, {}, ["Supported"])
