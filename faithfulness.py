"""Prepare private answer traces and blinded human review cases from frozen development papers.

Generation uses the Step 4 prompt with three Step 5 retrieval methods. No judge
or reference answers participate in the selection or the reviewer export.
"""

import argparse
from collections import defaultdict
from hashlib import sha256
import json

from baseline import answer_ranked, build_request, frozen_rows, select_questions, write_json
from benchmark import DATA_DIR, DEMO_QUESTION_ID, file_digest
from embeddings import MODELS
from ollama_client import model_info
from retrieval import METHODS, retrieve


ROOT = DATA_DIR.parent / "runs" / "step6"
PRIVATE = ROOT / "private"
SEED = "rio-review-v1"


def priority(group, identifier):
    """Give each sampling decision its own reproducible ordering."""
    return sha256(f"{SEED}|{group}|{identifier}".encode()).hexdigest()


def candidates(questions):
    """Assign one question per fresh development paper to rotating methods."""
    excluded = {q["paper_id"] for q in select_questions(questions, "pilot", None)}
    excluded.add(questions[DEMO_QUESTION_ID]["paper_id"])
    by_paper = defaultdict(list)
    for q in questions.values():
        if q["split"] == "development" and q["paper_id"] not in excluded:
            by_paper[q["paper_id"]].append(q)

    papers = sorted(by_paper, key=lambda pid: priority("paper", pid))
    for i, pid in enumerate(papers[:36]):
        question = min(by_paper[pid], key=lambda q: priority("question", q["question_id"]))
        yield question, METHODS[i % len(METHODS)]


def generate():
    """Save each completed call immediately so an interruption costs at most one answer."""
    snapshot = DATA_DIR / "benchmark"
    manifest = json.loads((snapshot / "manifest.json").read_text())
    questions = frozen_rows(snapshot, manifest, "questions.jsonl", "question_id")
    papers = frozen_rows(snapshot, manifest, "papers.jsonl", "paper_id")
    corpus = manifest["jsonl_sha256"]["papers.jsonl"]
    model = model_info()
    folder = PRIVATE / "traces"
    folder.mkdir(parents=True, exist_ok=True)
    jobs = list(candidates(questions))
    for i, (question, method) in enumerate(jobs, 1):
        paper = papers[question["paper_id"]]
        settings = dict(chunker="fixed", method=method, model="l6", k=3, size=160)
        ranked = retrieve(question["question"], paper, corpus, **settings)
        config = {"search": settings, "generator": model, "corpus": corpus,
                  "embedding": list(MODELS["l6"]) if method != "bm25" else None}
        path = folder / f"{question['question_id']}.json"
        if path.exists():
            trace = json.loads(path.read_text())
            if (trace["configuration"] != config or trace["retrieved"] != ranked
                    or trace.get("request") != build_request(question["question"], ranked)):
                raise ValueError("Saved trace differs from current settings. Preserve the existing review.")
        else:
            trace = answer_ranked(question, paper, model["digest"], config, ranked)
            if trace.get("error", {}).get("stage") == "ollama":
                raise RuntimeError(trace["error"]["message"])
            write_json(path, trace)
        print(f"{i}/{len(jobs)}  {trace['status']}", flush=True)


def stratify(traces):
    """Draw eight valid cases per method, reserving six of those for validation."""
    if len({t["paper_id"] for t in traces}) != len(traces):
        raise ValueError("Review candidates must come from distinct papers.")
    groups = defaultdict(list)
    for trace in traces:
        if trace["split"] != "development":
            raise ValueError("Only development questions may be reviewed.")
        if trace["status"] == "ok" and len(trace["retrieved"]) == 3:
            groups[trace["configuration"]["search"]["method"]].append(trace)

    sample = []
    for method in METHODS:
        pool = sorted(groups[method], key=lambda t: priority("draw", t["question_id"]))
        answers = [t for t in pool if not t["abstained"]]
        refusals = [t for t in pool if t["abstained"]]
        if len(pool) < 8 or not answers:
            raise ValueError(f"Too few valid cases or no substantive answer for {method}.")

        # Aim for six answers and two abstentions. If one group runs short,
        # fill from the other. Leave a lone abstention for validation.
        count = min(len(answers), max(6, 8 - len(refusals)))
        selected = answers[:count] + refusals[:8 - count]
        calibration = [selected[0], selected[-1] if count <= 6 else selected[1]]
        for t in selected:
            sample.append((t, "calibration" if t in calibration else "validation"))

    # Mix both phases and all methods before assigning any public case IDs.
    return sorted(sample, key=lambda pair: priority("display", pair[0]["question_id"]))


def blinded_case(case_id, trace):
    """Whitelist only the text a reviewer needs. Never export private annotations."""
    return {"id": case_id, "question": trace["question"], "answer": trace["answer"],
            "passages": [chunk["text"] for chunk in trace["retrieved"]]}


def preserve(path, content):
    """Prevent a new draw from silently changing the meaning of existing labels."""
    if path.exists():
        if json.loads(path.read_text()) != content:
            raise ValueError(f"Refusing to replace an existing sample at {path}.")
    else:
        write_json(path, content)


def sample():
    """Verify candidate membership, then save the private key and blinded text separately."""
    snapshot = DATA_DIR / "benchmark"
    manifest = json.loads((snapshot / "manifest.json").read_text())
    questions = frozen_rows(snapshot, manifest, "questions.jsonl", "question_id")
    traces = []
    digests = {}
    for q, method in candidates(questions):
        qid = q["question_id"]
        path = PRIVATE / "traces" / f"{qid}.json"
        if not path.is_file():
            raise ValueError("Finish generation before drawing the sample.")
        trace = json.loads(path.read_text())
        if (any(trace[key] != q[key] for key in q)
                or trace["configuration"]["search"]["method"] != method
                or (trace["status"] == "ok" and
                    trace["request"] != build_request(q["question"], trace["retrieved"]))):
            raise ValueError("Candidate does not match its question, method or prompt.")
        digests[qid] = file_digest(path)
        traces.append(trace)

    cases, key = [], []
    for i, (trace, phase) in enumerate(stratify(traces), 1):
        case_id = f"R{i:02d}"
        cases.append(blinded_case(case_id, trace))
        key.append({"id": case_id, "phase": phase, "question_id": trace["question_id"],
                    "paper_id": trace["paper_id"], "method": trace["configuration"]["search"]["method"],
                    "abstained": trace["abstained"]})
    preserve(PRIVATE / "key.json", {"seed": SEED, "trace_sha256": digests, "cases": key})
    preserve(ROOT / "cases.json", cases)
    print(f"Prepared {len(cases)} blinded cases from {len(traces)} candidates.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["generate", "sample"])
    args = parser.parse_args()
    if args.command == "generate":
        generate()
    else:
        sample()
