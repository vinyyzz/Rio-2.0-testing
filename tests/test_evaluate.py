"""Check the scoring rules with tiny inputs and known hand-computed results."""

import json

import pytest

from evaluate import DEMO_PATH, covers_paragraph, demo_report, load_index, score_question, summarize, token_f1


@pytest.fixture
def teaching():
    """Return a fresh teaching record so each test can change its prediction."""
    return json.loads(DEMO_PATH.read_text(encoding="utf-8"))


def test_teaching_result_matches_hand_score():
    """The third result completes one of two gold paragraphs and F1 matches one token."""
    report = demo_report(3)
    retrieval = report["summary"]["retrieval"]
    assert retrieval["recall@3"] == 0.5
    assert retrieval["mrr@3"] == pytest.approx(1 / 3)
    extractive = report["summary"]["answers"]["extractive"]
    assert extractive["exact_match"] == 0.0
    assert extractive["token_f1"] == 0.5
    assert report["per_question"][0]["faithfulness"] is None


def test_cutoff_before_full_coverage_is_a_miss():
    """A partial paragraph inside the cutoff earns zero recall and reciprocal rank."""
    retrieval = demo_report(2)["summary"]["retrieval"]
    assert retrieval["recall@2"] == retrieval["mrr@2"] == 0.0


def test_repeating_full_paragraph_keeps_recall_unchanged():
    """A duplicate span at a later rank does not add a gold hit or change the first hit."""
    earlier = demo_report(3)["per_question"][0]["retrieval"]
    later = demo_report(4)["per_question"][0]["retrieval"]
    assert earlier == later
    assert later["recovered_gold_paragraph_ids"] == ["p2"]


def test_alternative_evidence_sets_keep_their_own_denominators(teaching):
    """Retrieving p4 satisfies its entire annotation even though p2 and p3 are absent."""
    prediction = {"retrieved": [{"spans": [{"paragraph_id": "p4"}]}]}
    row = score_question(teaching["question"], teaching["paragraphs"], teaching["references"], prediction)
    assert row["retrieval"]["recall"] == 1.0
    assert row["retrieval"]["reciprocal_rank"] == 1.0
    assert row["retrieval"]["recall_reference"] == "teaching-ref-2"
    assert row["retrieval"]["eligible_references"] == 2


def test_repeated_gold_and_nontext_do_not_expand_denominator(teaching):
    """Gold paragraph IDs are unique and only mapped text enters the denominator."""
    evidence = teaching["references"][0]["evidence"]
    evidence.extend([evidence[0], {"status": "non_text"}, {"status": "ambiguous"}])
    row = score_question(teaching["question"], teaching["paragraphs"], teaching["references"], teaching["prediction"])
    assert row["retrieval"]["gold_paragraph_count"] == 2
    assert row["retrieval"]["recall"] == 0.5


@pytest.mark.parametrize(("start", "is_covered"), [(3, True), (4, False)])
def test_only_whitespace_gaps_are_ignored(start, is_covered):
    """A missing space can be ignored and a missing letter still blocks a match."""
    assert covers_paragraph("ab cd", [(0, 2), (start, 5)]) is is_covered


def test_missing_predictions_stay_in_eligible_denominators(teaching):
    """Missing rows count as misses and reduce both reported coverage rates."""
    args = (teaching["question"], teaching["paragraphs"], teaching["references"])
    rows = [score_question(*args, None), score_question(*args, teaching["prediction"])]
    summary = summarize(rows, 3)
    assert summary["retrieval"]["eligible_questions"] == 2
    assert summary["retrieval"]["coverage"] == 0.5
    assert summary["retrieval"]["recall@3"] == 0.25
    assert summary["answers"]["extractive"]["coverage"] == 0.5
    assert summary["answers"]["extractive"]["token_f1"] == 0.25


def test_unanswerable_requires_explicit_abstention(teaching):
    """An unanswerable question is retrieval-ineligible and guessing earns zero."""
    references = [{"answer_type": "unanswerable", "unanswerable": True, "evidence": []}]
    args = (teaching["question"], teaching["paragraphs"], references)
    abstention = score_question(*args, {"abstained": True})
    guessed = score_question(*args, {"answer": "Unanswerable"})
    assert abstention["retrieval"] is None
    assert abstention["answer_scores"]["unanswerable"]["abstention_accuracy"] == 1.0
    assert guessed["answer_scores"]["unanswerable"]["abstention_accuracy"] == 0.0
    summary = summarize([abstention, guessed], 3)
    assert summary["retrieval"]["without_usable_gold"] == 2
    assert summary["retrieval"]["recall@3"] is None


def test_extractives_normalize_spans_and_keep_token_order_for_exact_match(teaching):
    """Punctuation and case disappear from EM, while token order matters only for EM."""
    args = (teaching["question"], teaching["paragraphs"], teaching["references"])
    same_order = score_question(*args, {"answer": ["The SPAN-level", "Ｆ１!"]})
    reversed_order = score_question(*args, {"answer": ["F1", "span-level"]})
    assert same_order["answer_scores"]["extractive"] == {"exact_match": 1.0, "token_f1": 1.0}
    assert reversed_order["answer_scores"]["extractive"] == {"exact_match": 0.0, "token_f1": 1.0}


def test_token_f1_counts_repeated_tokens():
    """A second occurrence of a token adds to the prediction length without a second match."""
    assert token_f1(["tagger", "tagger"], ["tagger"]) == pytest.approx(2 / 3)


def test_mixed_answers_have_separate_coverage_and_no_unanswerable_score(teaching):
    """A valid No stays a binary label and free-form references provide coverage only."""
    references = [
        {"answer_type": "yes_no", "yes_no": False, "unanswerable": False, "evidence": []},
        {"answer_type": "free_form", "free_form_answer": "The test result was negative.", "unanswerable": False, "evidence": []},
        {"answer_type": "unanswerable", "unanswerable": True, "evidence": []},
    ]
    row = score_question(teaching["question"], teaching["paragraphs"], references, {"answer": "No."})
    summary = summarize([row], 3)
    assert row["answerability"] == "mixed"
    assert summary["answers"]["yes_no"]["accuracy"] == 1.0
    assert summary["answers"]["free_form"]["status"] == "coverage_only"
    assert summary["answers"]["unanswerable"]["eligible_questions"] == 0


@pytest.mark.parametrize("span", [{"paragraph_id": "other-paper:p1"}, {"paragraph_id": "p2", "start": 1}])
def test_bad_source_locations_fail_explicitly(teaching, span):
    """An unknown paragraph ID or incomplete offsets are input errors."""
    prediction = {"retrieved": [{"spans": [span]}]}
    with pytest.raises(ValueError, match="paragraph ID|invalid offsets"):
        score_question(teaching["question"], teaching["paragraphs"], teaching["references"], prediction)


def test_duplicate_saved_predictions_are_rejected(tmp_path):
    """Two saved rows for one question must be resolved by the caller before scoring."""
    path = tmp_path / "predictions.jsonl"
    path.write_text('{"question_id":"q"}\n{"question_id":"q"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match=r"predictions.jsonl:2: duplicate question_id"):
        load_index(path, "question_id")
