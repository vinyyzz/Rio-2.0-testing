"""Read Step 7's frozen rankings and pilot rows for the Step 8 dashboard.

Inputs are local JSON files only. Return plain Python objects without loading
a model, changing the checkpoint or requiring a running experiment.
"""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "runs/step7/held-1b8aebae693a"
BENCHMARK = ROOT / "data/benchmark"
REVIEW = ROOT / "runs/step6/private/claim_judge"
METHODS = {
    "baseline": "BM25 · 3 passages",
    "section": "BM25 · sections",
    "semantic": "BM25 · semantic chunks",
    "dense": "Dense · L6",
    "hybrid": "Hybrid · BM25 + L6",
    "dense12": "Dense · L12",
    "one": "BM25 · 1 passage",
    "five": "BM25 · 5 passages",
}
FINANCE = "9c529bd3f7565b2178a79aae01c98c90f9d372ad"
SICK = "420862798054f736128a6f0c4393c7f9cc648b40"
COST = "50bda708293532f07a3193aaea0519d433fcc040"
RETRIEVAL = {"recall", "shown_recall", "reciprocal_rank", "shown_reciprocal_rank"}


def read(path):
    """Read one local JSON document, letting the UI explain missing files."""
    return json.loads(path.read_text(encoding="utf-8"))


def by_question(file, field, ids):
    """Index the held-out questions or their human annotations by stable ID."""
    with (BENCHMARK / file).open(encoding="utf-8") as source:
        return {q["question_id"]: q[field] for q in map(json.loads, source)
                if q["question_id"] in ids}


def agreement(folder=REVIEW):
    """Use the original and revised judgments on the same validation cases."""
    report = folder / "1054ac47bc3d75128dbed127e8529366da43b4e93debe3029445e62b12ff18dd/review/individual/comparison.json"
    if not report.is_file():
        return None
    return read(report)["groups"]["validation"]


@dataclass
class Results:
    """Keep the full retrieval sample distinct from the smaller answer pilot."""

    retrieval: dict
    pilot: dict
    rows: dict
    questions: dict
    references: dict

    def score(self, method, metric):
        """Return a value and its actual eligible count for this method."""
        if metric in RETRIEVAL:
            stats = self.retrieval["configurations"][method]
            return stats[metric], stats["n"]
        stats = self.pilot["configurations"][method]["metrics"][metric]
        return stats["mean"], stats["n"]

    def ranking(self, metric):
        """Give equal scores identical places, including support-rate ties."""
        ordered = sorted(METHODS, key=lambda m: self.score(m, metric)[0], reverse=True)
        previous = None
        for index, method in enumerate(ordered, 1):
            value, count = self.score(method, metric)
            if value != previous:
                place = index
            yield place, method, value, count
            previous = value

    def differences(self, left, right):
        """Find pilot questions with different retrieval outcomes, shown first."""
        scores = self.retrieval["per_question"]
        changed = []
        for qid in self.pilot["membership"]:
            a, b = scores[left][qid], scores[right][qid]
            if a and b and (a["recall"], a["shown_recall"]) != (b["recall"], b["shown_recall"]):
                changed.append(qid)
        return sorted(changed, key=lambda q: (q != FINANCE, self.questions[q]))

    def mismatches(self):
        """Audit substantive extractive responses with measurable visible recall."""
        eligible, missed, matched = 0, [], []
        for method, group in self.rows.items():
            for qid, row in group.items():
                scores = row["scores"]
                shown = scores["visible_retrieval"]
                extractive = scores["answer_scores"].get("extractive")
                if not row["answer"] or scores["abstained"] or not extractive or not shown:
                    continue
                eligible += 1
                # Zero token overlap is a reference mismatch, not proof of invention.
                if shown["recall"] > 0 and extractive["token_f1"] == 0:
                    missed.append((method, qid))
                if shown["recall"] == 0 and extractive["exact_match"] == 1:
                    matched.append((method, qid))
        return eligible, missed, matched


def load_results(run=RUN):
    """Check run identity and pilot membership before joining saved results."""
    retrieval = read(run / "retrieval.json")
    pilot = read(run / "interim/first-25-papers/summary.json")
    if retrieval["run_id"] != pilot["run_id"] or run.name != pilot["run_id"]:
        raise ValueError("The retrieval and pilot run IDs must match.")

    # The pilot digest uses manifest order. Extra rows outside this scope never enter.
    groups = {m: [read(run / "rows" / m / f"{q}.json") for q in pilot["membership"]]
              for m in METHODS}
    payload = json.dumps(groups, sort_keys=True, ensure_ascii=False).encode()
    if sha256(payload).hexdigest() != pilot["row_digest"]:
        raise ValueError("Saved answer rows differ from the completed pilot.")
    rows = {m: {row["question_id"]: row for row in group} for m, group in groups.items()}
    ids = set(retrieval["per_question"]["baseline"])
    questions = by_question("questions.jsonl", "question", ids)
    if set(questions) != ids or not set(pilot["membership"]) <= ids:
        raise ValueError("The benchmark questions do not match the run.")

    try:
        references = by_question("references.jsonl", "references", ids)
    except FileNotFoundError:
        references = {}
    return Results(retrieval, pilot, rows, questions, references)


def request_for(method, qid, row=None):
    """Load only the selected plan and verify its link to the answer if present."""
    plan = read(RUN / "plans" / f"{qid}.json")
    request = plan["requests"][method]
    if plan["question_id"] != qid or (row and row["request_id"] != request["request_id"]):
        raise ValueError("The passages do not match this question and answer.")
    return plan["paper_id"], request
