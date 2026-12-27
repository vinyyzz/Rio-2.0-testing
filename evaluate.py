"""Score saved rankings and answers against frozen QASPER or a teaching fixture.

The CLI prints a JSON report with one row per question and aggregate scores.
The scoring functions take ordinary Python data and do not run a retriever or model.
"""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import unicodedata

from benchmark import DATA_DIR, MAPPED_STATUSES, file_digest


DEFAULT_K = 3
DEMO_PATH = Path(__file__).resolve().parent / "examples" / "teaching_evaluation.json"
ANSWER_METRICS = {
    "extractive": ("exact_match", "token_f1"),
    "yes_no": ("accuracy",),
    "free_form": (),
    "unanswerable": ("abstention_accuracy",),
}


def normalized_tokens(answer):
    """Normalize text or a list of answer spans while preserving token order."""
    if isinstance(answer, list):
        answer = " ".join(answer)
    text = unicodedata.normalize("NFKC", answer or "").casefold()
    text = "".join(" " if unicodedata.category(char).startswith("P") else char for char in text)
    return [token for token in text.split() if token not in {"a", "an", "the"}]


def token_f1(predicted, expected):
    """Return token F1 for normalized token lists, counting repeated tokens."""
    shared = sum((Counter(predicted) & Counter(expected)).values())
    return 2 * shared / (len(predicted) + len(expected)) if shared else 0.0


def score_answers(references, answer, abstained):
    """Score each supported answer type and retain mixed answerability separately."""
    types = sorted({reference["answer_type"] for reference in references})
    if not types:
        return {}, types, "unlabeled"
    if types == ["unanswerable"]:
        return {"unanswerable": {"abstention_accuracy": float(abstained)}}, types, "unanswerable"

    # Each answer slice uses only valid references of its type. Explicit abstention
    # earns zero against answerable references, even when other annotations disagree.
    scores = {}
    predicted = [] if abstained else normalized_tokens(answer)
    extractive = [
        normalized_tokens(ref["extractive_spans"])
        for ref in references if ref["answer_type"] == "extractive"
    ]
    extractive = [tokens for tokens in extractive if tokens]
    if extractive:
        scores["extractive"] = {
            "exact_match": float(any(predicted == expected for expected in extractive)),
            "token_f1": max(token_f1(predicted, expected) for expected in extractive),
        }

    # Binary answers keep the words “yes” and “no” as the whole normalized label.
    yes_no = {
        "yes" if ref["yes_no"] else "no"
        for ref in references if ref["answer_type"] == "yes_no" and isinstance(ref["yes_no"], bool)
    }
    if yes_no:
        scores["yes_no"] = {"accuracy": float(" ".join(predicted) in yes_no), "reference_disagreement": len(yes_no) > 1}
    if any(ref["answer_type"] == "free_form" and ref["free_form_answer"].strip() for ref in references):
        scores["free_form"] = {"status": "coverage_only"}
    answerability = "mixed" if "unanswerable" in types else "answerable"
    return scores, types, answerability


def evidence_sets(references, paragraphs):
    """Keep the distinct, usable gold paragraph IDs for each answerable reference."""
    alternatives = []
    for reference in references:
        if reference["unanswerable"]:
            continue
        ids = {
            item["paragraph_id"] for item in reference["evidence"]
            if item["status"] in MAPPED_STATUSES and paragraphs[item["paragraph_id"]].strip()
        }
        if ids:
            alternatives.append((reference["annotation_id"], ids))
    return alternatives


def rank_spans(retrieved, paragraphs):
    """Validate the ranked chunks and resolve whole-paragraph shorthand into offsets."""
    if not isinstance(retrieved, list):
        raise ValueError("retrieved must be a ranked list of chunks or null")
    ranks = []
    for rank, chunk in enumerate(retrieved, start=1):
        spans = chunk.get("spans") if isinstance(chunk, dict) else None
        if not isinstance(spans, list) or not spans:
            raise ValueError(f"rank {rank} must have a nonempty spans list")
        locations = []
        for span in spans:
            paragraph_id = span.get("paragraph_id") if isinstance(span, dict) else None
            if not isinstance(paragraph_id, str) or paragraph_id not in paragraphs:
                raise ValueError(f"rank {rank} has an unknown paragraph ID for this paper: {paragraph_id!r}")
            length = len(paragraphs[paragraph_id])
            if "start" not in span and "end" not in span:
                start, end = 0, length
            else:
                start, end = span.get("start"), span.get("end")
            if type(start) is not int or type(end) is not int or not 0 <= start < end <= length:
                raise ValueError(f"rank {rank} has invalid offsets for {paragraph_id!r}")
            locations.append((paragraph_id, start, end))
        ranks.append(locations)
    return ranks


def covers_paragraph(text, spans):
    """Check that the interval union leaves no non-whitespace source characters uncovered."""
    covered_to = 0
    for start, end in sorted(spans):
        if start > covered_to and text[covered_to:start].strip():
            return False
        covered_to = max(covered_to, end)
    return not text[covered_to:].strip()


def score_retrieval(paragraphs, references, ranks, k):
    """Return Recall@k and reciprocal rank@k for one question, or null if ineligible."""
    if type(k) is not int or k < 1:
        raise ValueError("k must be a positive integer")
    alternatives = evidence_sets(references, paragraphs)
    if not alternatives:
        return None

    gold_ids = set().union(*(ids for _, ids in alternatives))
    covered = set()
    seen_spans = defaultdict(list)
    first_rank = None
    # Track when a ranked result completes a paragraph. Earlier chunks can supply
    # the rest of its text, and repeated or overlapping text cannot earn extra hits.
    for rank, spans in enumerate(ranks[:k], start=1):
        for paragraph_id, start, end in spans:
            if paragraph_id in gold_ids and paragraph_id not in covered:
                seen_spans[paragraph_id].append((start, end))
                if covers_paragraph(paragraphs[paragraph_id], seen_spans[paragraph_id]):
                    covered.add(paragraph_id)
                    if first_rank is None:
                        first_rank = rank

    # The denominator is the number of unique eligible paragraphs in one human
    # reference. Give credit for the best-matching alternative. Ties use source order.
    def recall(alternative):
        """Return the fraction recovered for a single human evidence set."""
        _, ids = alternative
        return len(covered & ids) / len(ids)

    annotation_id, best_ids = max(alternatives, key=recall)
    recovered = covered & best_ids
    return {
        "recall": len(recovered) / len(best_ids),
        "reciprocal_rank": 1 / first_rank if first_rank else 0.0,
        "first_supporting_rank": first_rank,
        "eligible_references": len(alternatives),
        "recall_reference": annotation_id,
        "gold_paragraph_count": len(best_ids),
        "recovered_gold_paragraph_ids": sorted(recovered),
    }


def score_question(question, paragraphs, references, prediction, k=DEFAULT_K):
    """Score a single saved prediction with source text and evaluation-only references."""
    fields = prediction if prediction is not None else {}
    answer = fields.get("answer")
    if answer is not None and not isinstance(answer, str):
        if not isinstance(answer, list) or not all(isinstance(span, str) for span in answer):
            raise ValueError("answer must be text, a list of text spans, or null")
    abstained = fields.get("abstained", False)
    if not isinstance(abstained, bool):
        raise ValueError("abstained must be true or false")
    retrieved = fields.get("retrieved")
    ranks = rank_spans(retrieved, paragraphs) if retrieved is not None else []

    answer_scores, types, answerability = score_answers(references, answer, abstained)
    has_answer = any(span.strip() for span in answer) if isinstance(answer, list) else bool(answer and answer.strip())
    return {
        "question_id": question["question_id"],
        "paper_id": question["paper_id"],
        "prediction_present": prediction is not None,
        "retrieval_provided": retrieved is not None,
        "answer_provided": has_answer or abstained,
        "abstained": abstained,
        "answer_types": types,
        "answerability": answerability,
        "answer_scores": answer_scores,
        "retrieval": score_retrieval(paragraphs, references, ranks, k),
        "faithfulness": None,
    }


def coverage(rows, provided):
    """Report how many eligible questions supplied data, with a null rate for an empty slice."""
    count = sum(row[provided] for row in rows)
    return {"eligible_questions": len(rows), "provided": count, "coverage": count / len(rows) if rows else None}


def summarize(rows, k):
    """Average over the eligible questions, retaining zero scores for missing predictions."""
    eligible = [row for row in rows if row["retrieval"] is not None]
    retrieval = {**coverage(eligible, "retrieval_provided"), "without_usable_gold": len(rows) - len(eligible)}
    for name, metric in ((f"recall@{k}", "recall"), (f"mrr@{k}", "reciprocal_rank")):
        retrieval[name] = sum(row["retrieval"][metric] for row in eligible) / len(eligible) if eligible else None

    # Each type has its own denominator. A mixed-type question can appear in more
    # than one slice, and an unanswerable score requires all references to agree.
    answers = {}
    for kind, metrics in ANSWER_METRICS.items():
        eligible_answers = [row for row in rows if kind in row["answer_scores"]]
        summary = coverage(eligible_answers, "answer_provided")
        for metric in metrics:
            values = [row["answer_scores"][kind][metric] for row in eligible_answers]
            summary[metric] = sum(values) / len(values) if values else None
        answers[kind] = summary
    answers["free_form"]["status"] = "coverage_only"
    answers["yes_no"]["reference_disagreements"] = sum(
        row["answer_scores"].get("yes_no", {}).get("reference_disagreement", False) for row in rows
    )
    return {
        "questions": len(rows),
        "predictions": sum(row["prediction_present"] for row in rows),
        "abstentions": sum(row["abstained"] for row in rows),
        "mixed_answer_type_questions": sum(len(row["answer_types"]) > 1 for row in rows),
        "mixed_answerability_questions": sum(row["answerability"] == "mixed" for row in rows),
        "retrieval": retrieval,
        "answers": answers,
    }


def load_index(path, key):
    """Read an ID-keyed JSONL file and reject ambiguous duplicate records."""
    records = {}
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, start=1):
            try:
                row = json.loads(line)
                value = row.get(key) if isinstance(row, dict) else None
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"expected a nonempty {key}")
                if value in records:
                    raise ValueError(f"duplicate {key} {value!r}")
            except ValueError as error:
                raise ValueError(f"{path}:{number}: {error}") from error
            records[value] = row
    return records


def score_saved(predictions_path, split, question_id, k):
    """Join saved predictions against the verified frozen files for the selected scope."""
    snapshot = DATA_DIR / "benchmark"
    manifest = json.loads((snapshot / "manifest.json").read_text(encoding="utf-8"))
    keys = {"questions.jsonl": "question_id", "papers.jsonl": "paper_id", "references.jsonl": "question_id"}
    indexes = {}
    for name, key in keys.items():
        path = snapshot / name
        if file_digest(path) != manifest["jsonl_sha256"][name]:
            raise ValueError(f"{name} differs from the frozen manifest. Run benchmark.py prepare to restore it.")
        indexes[name] = load_index(path, key)

    questions = {
        qid: row for qid, row in indexes["questions.jsonl"].items()
        if row["split"] == split and (question_id is None or qid == question_id)
    }
    if not questions:
        raise ValueError(f"No questions match {split!r} and question ID {question_id!r}.")
    predictions = load_index(predictions_path, "question_id")
    outside_scope = predictions.keys() - questions.keys()
    if outside_scope:
        example = min(outside_scope)
        raise ValueError(f"{len(outside_scope)} prediction IDs are outside the selected question set, including {example!r}.")

    papers = {
        paper_id: {
            paragraph["paragraph_id"]: paragraph["text"]
            for section in paper["sections"] for paragraph in section["paragraphs"]
        }
        for paper_id, paper in indexes["papers.jsonl"].items() if paper["split"] == split
    }
    rows = []
    for qid, question in questions.items():
        references = indexes["references.jsonl"][qid]["references"]
        try:
            row = score_question(question, papers[question["paper_id"]], references, predictions.get(qid), k)
        except ValueError as error:
            raise ValueError(f"Question {qid}: {error}") from error
        rows.append(row)
    return {
        "source": "QASPER v" + manifest["version"],
        "predictions_file": str(predictions_path),
        "split": split,
        "k": k,
        "summary": summarize(rows, k),
        "per_question": rows,
    }


def demo_report(k):
    """Score the handmade example through the same per-question and summary functions."""
    fixture = json.loads(DEMO_PATH.read_text(encoding="utf-8"))
    row = score_question(fixture["question"], fixture["paragraphs"], fixture["references"], fixture["prediction"], k)
    return {"source": fixture["source"], "k": k, "summary": summarize([row], k), "per_question": [row]}


def main():
    """Read the CLI arguments and print an inspectable scoring report."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="Score the handmade teaching fixture.")
    score = commands.add_parser("score", help="Score saved predictions against QASPER.")
    for command in (demo, score):
        command.add_argument("--k", type=int, default=DEFAULT_K, help="Ranking cutoff (default: %(default)s).")
    score.add_argument("predictions", type=Path)
    score.add_argument("--split", choices=("development", "held_out"), default="development")
    score.add_argument("--question-id", help="Restrict scoring to one question from the requested split.")
    args = parser.parse_args()

    try:
        if args.command == "demo":
            report = demo_report(args.k)
        else:
            report = score_saved(args.predictions, args.split, args.question_id, args.k)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
