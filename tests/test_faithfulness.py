"""Check blind sampling and reproducibility on handmade traces without calling a model."""

from collections import Counter
import pytest

from faithfulness import blinded_case, preserve, stratify
from retrieval import METHODS


def fixtures(refusals=4):
    """Build twelve distinct papers per method with a controlled response mix."""
    return [
        dict(question_id=f"{method}{i}", paper_id=f"paper{method}{i}", split="development",
             question="How many?", answer="Insufficient evidence." if i < refusals else "Five",
             configuration={"search": {"method": method}}, status="ok", abstained=i < refusals,
             retrieved=[{"text": str(rank), "score": 0.5} for rank in range(3)],
             judge="private", gold_references=["private"])
        for method in METHODS for i in range(12)
    ]


def test_membership_and_order():
    """Input order must not affect paper membership, phase or presentation."""
    traces = fixtures()
    result = stratify(traces)
    assert result == stratify(traces[::-1])
    assert len({t["paper_id"] for t, _ in result}) == len(result) == 24
    for method in METHODS:
        group = [(t, phase) for t, phase in result if t["configuration"]["search"]["method"] == method]
        assert Counter(p for _, p in group) == {"calibration": 2, "validation": 6}
        assert sorted(p for t, p in group if t["abstained"]) == ["calibration", "validation"]


def test_exclusions_and_shortage():
    """Leave a lone refusal in validation and exclude incomplete records."""
    traces = fixtures(1)
    traces[1]["status"] = "failed"
    traces[2]["retrieved"] = []
    result = stratify(traces)
    assert not any(t in traces[1:3] for t, _ in result)
    assert [phase for t, phase in result if t["abstained"]] == ["validation"] * 3
    with pytest.raises(ValueError, match="distinct"):
        stratify(traces + [traces[0]])
    traces[0]["split"] = "held-out"
    with pytest.raises(ValueError, match="development"):
        stratify(traces)


def test_blind_export_and_preservation(tmp_path):
    """Allow only reviewer text and refuse to reassign IDs on a rerun."""
    case = blinded_case("R01", fixtures(0)[0])
    assert case == {"id": "R01", "question": "How many?", "answer": "Five", "passages": ["0", "1", "2"]}
    path = tmp_path / "cases.json"
    preserve(path, [case])
    preserve(path, [case])
    with pytest.raises(ValueError, match="replace"):
        preserve(path, [])
