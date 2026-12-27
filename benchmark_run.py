"""Run the frozen Step 7 plan sequentially and save resumable per-question rows.

Each raw request is cached before parsing. A repeated prompt shares a reply,
while scores and source locations always belong to the individual configuration.
"""

import argparse
from collections import Counter
from datetime import UTC, datetime
import fcntl
import json
import re
import shutil
from time import sleep

from baseline import build_request, frozen_rows, parse_answer, write_json
from benchmark import file_digest
import claim_judge
from evaluate import score_question
from experiment import CONFIGS, PROJECT, SNAPSHOT, dataset, directory
from faithfulness import preserve
from judge import fingerprint, load
from ollama_client import OllamaError, chat, model_info
import verify_claims as checks


def now():
    """Use UTC for checkpoint times across sessions."""
    return datetime.now(UTC).isoformat()


def ensure_space(run):
    """Pause on low disk space without deleting existing results."""
    if shutil.disk_usage(run).free < 1024**3:
        raise RuntimeError("Less than 1 GiB free. Pausing before the next call.")


class Calls:
    """Cache by the complete payload inside a model-pinned run."""

    def __init__(self, root, model, offline=False):
        self.root = root
        self.model = model
        self.offline = offline
        self.refs = []

    def __call__(self, stage, payload):
        """Only transient service errors are retried. Preserve even malformed model outputs."""
        key = fingerprint(payload)
        path = self.root / "calls" / stage / (key + ".json")
        path.parent.mkdir(exist_ok=True, parents=True)
        if not path.exists():
            if self.offline:
                raise RuntimeError(f"Missing cached call {key}")
            ensure_space(self.root)
            for attempt in range(4):
                try:
                    reply = chat(payload, self.model["digest"])
                    break
                except OllamaError as exc:
                    with (self.root / "service-errors.jsonl").open("a") as stream:
                        print(json.dumps([now(), stage, key, str(exc)]), file=stream)
                    if attempt == 3:
                        raise
                    sleep(5 * 2**attempt)
                    if model_info() != self.model:
                        raise RuntimeError("Local model changed.")
            write_json(path, {"request": payload, "reply": reply, "time": now(),
                              "model_digest": self.model["digest"]})
        record = load(path)
        if record["request"] != payload or record["model_digest"] != self.model["digest"]:
            raise RuntimeError("Cache identity mismatch.")
        self.refs.append([stage, key])
        reply = record["reply"]
        options = payload["options"]
        tokens = reply["timings"]["input_tokens"]
        if not tokens or tokens + options["num_predict"] >= options["num_ctx"]:
            raise ValueError("Cannot verify full prompt within the context limit.")
        return reply


def judge_answer(case, spec, call):
    """Replay the unchanged Step 6 extraction and individual verification procedure."""
    if case["answer"].strip() == spec["refusal"]:
        return {"label": "Abstained", "claims": []}
    draft = call("extract", claim_judge.request(case, spec))
    if not draft["done"] or draft["done_reason"] == "length":
        raise ValueError("Incomplete claim extraction.")
    texts = claim_judge.sources(case["passages"])
    proposed = claim_judge.aggregate(json.loads(draft["text"])["claims"], texts)
    rows = checks.evidence(case, proposed)
    # Match verify_claims.separate_checks exactly, including how it handles short lists.
    members = re.split(r",\s*|\s+and\s+", case["answer"])
    short = len(members) > 1 and all(1 <= len(m.split()) <= 3 for m in members)
    if short and len(rows) == 1:
        items = [{"claim": m, "source": "NONE"} for m in members]
        rows = checks.evidence(case, {"claims": items})
    decisions = []
    for row in rows.values():
        target = case
        if short and row["claim"] in members:
            target = {**case, "answer": row["claim"]}
        one = {"C1": row}
        reply = call("check", checks.check_request(target, one, spec))
        decisions.extend(checks.decide(case, one, reply)["claims"])
    counts = [{k: d[k] for k in ("claim", "source", "verdict")} for d in decisions]
    result = claim_judge.aggregate(counts, texts)
    return {"label": result["label"], "claims": decisions}


def process(plan, name, call, spec, paper, refs):
    """Keep model inputs isolated from references and score both ranked and visible spans."""
    request = plan["requests"][name]
    shown = request["shown"]
    payload = build_request(plan["question"], shown)
    if shown and fingerprint(payload) != request["request_id"]:
        raise RuntimeError("Stored request differs from frozen plan.")
    call.refs = []
    answer, judge, error = {}, None, None
    stage = "retrieval"
    try:
        if not shown:
            raise ValueError("No visible text.")
        stage = "answer"
        answer = parse_answer(call(stage, payload), shown)
        stage = "judge"
        case = {"question": plan["question"], "answer": answer["answer"],
                "passages": [c["text"] for c in shown]}
        judge = judge_answer(case, spec, call)
    except (ValueError, KeyError, TypeError, IndexError) as exc:
        error = {"stage": stage, "message": str(exc)}

    paragraphs = {p["paragraph_id"]: p["text"] for s in paper["sections"] for p in s["paragraphs"]}
    k = CONFIGS[name]["k"]
    scores = score_question(plan, paragraphs, refs, {**answer, "retrieved": request["ranked"]}, k)
    scores["visible_retrieval"] = score_question(plan, paragraphs, refs, {"retrieved": shown}, k)["retrieval"]
    scores["faithfulness"] = judge["label"] if judge else None
    return {"run_id": call.root.name, "config": name, "question_id": plan["question_id"],
            "paper_id": plan["paper_id"], "question": plan["question"], "split": plan["split"],
            "request_id": request["request_id"], "truncated": request["truncated"],
            "shown_ids": [c["chunk_id"] for c in shown], "calls": call.refs,
            "answer": answer, "judge": judge, "error": error, "scores": scores}


def rows_path(run, name, qid):
    """Give each configuration/question pair exactly one row on disk."""
    return run / "rows" / name / (qid + ".json")


def inspect_plan(run, q, index):
    """Reject changed planned prompts before spending compute."""
    path = run / "plans" / (q["question_id"] + ".json")
    if file_digest(path) != index[q["question_id"]]:
        raise RuntimeError("Changed prompt plan.")
    plan = load(path)
    if any(plan[k] != v for k, v in q.items()) or list(plan["requests"]) != list(CONFIGS):
        raise RuntimeError("Question identity or configurations changed.")
    return plan


def frozen_run(run):
    """Pin the exact input index, execution code and comparison code before inference."""
    paths = [run / "index.json", run.parent / "protocol.json", PROJECT / "benchmark_run.py",
             PROJECT / "paired.py", PROJECT / "STEP7_PROTOCOL.md"]
    preserve(run / "freeze.json", {p.name: file_digest(p) for p in paths})


def execute(run, batch, limit):
    """Process complete questions in batches, continuing automatically unless limited."""
    frozen_run(run)
    manifest, selected, _, papers = dataset()
    index = load(run / "index.json")
    if list(index) != [q["question_id"] for q in selected]:
        raise RuntimeError("Incomplete request inventory.")
    refs = frozen_rows(SNAPSHOT, manifest, "references.jsonl", "question_id")
    spec = claim_judge.specification()
    call = Calls(run, spec["model"])
    for name in CONFIGS:
        (run / "rows" / name).mkdir(parents=True, exist_ok=True)
    total, completed, added = len(selected) * len(CONFIGS), 0, 0
    failures = Counter()
    for i, q in enumerate(selected, 1):
        qid = q["question_id"]
        plan = inspect_plan(run, q, index)
        for name in CONFIGS:
            dest = rows_path(run, name, qid)
            if dest.exists():
                row = load(dest)
                if (row["config"], row["question_id"], row["run_id"]) != (name, qid, run.name):
                    raise RuntimeError("Invalid saved row.")
            else:
                if (run / "PAUSE").exists():
                    print(now(), "Paused before", qid, name, flush=True)
                    return
                if added == 0 or (i - 1) % batch == 0 and name == "baseline":
                    if model_info() != call.model:
                        raise RuntimeError("Local model or runtime changed.")
                row = process(plan, name, call, spec, papers[q["paper_id"]], refs[qid]["references"])
                write_json(dest, row)
                added += 1
            completed += 1
            if row["error"]:
                failures[row["error"]["stage"]] += 1
            if added and (added == 1 or completed % len(CONFIGS) == 0):
                write_json(run / "status.json", {"run_id": run.name, "time": now(),
                           "rows": completed, "expected": total, "failures": failures})
        if i % batch == 0 or i == len(selected):
            print(now(), "questions", i, "/", len(selected), "new rows", added, dict(failures), flush=True)
        if limit and added >= limit * len(CONFIGS):
            break
    if completed == total:
        from paired import report
        report(run)
        write_json(run / "complete.json", {"time": now(), "rows": total, "failures": failures,
                                          "summary_sha256": file_digest(run / "summary.json")})


def main():
    """Hold an exclusive file lock to avoid concurrent requests from duplicate launches."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=5)
    parser.add_argument("--limit", type=int, help="Stop after this many new question equivalents.")
    args = parser.parse_args()
    if args.batch < 1 or args.limit is not None and args.limit < 1:
        parser.error("Use positive batch and limit values.")
    run = directory()
    with (run / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(run, args.batch, args.limit)


if __name__ == "__main__":
    main()
