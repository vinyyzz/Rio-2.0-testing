"""Predeclare Step 7 and build a resumable index of exact generator requests.

Read only frozen questions and papers during planning. No reference answers or
held-out outcomes influence the settings, the ranking, or the context budget.
"""

from collections import Counter
import json
import re
from statistics import mean
from time import perf_counter

from baseline import build_request, frozen_rows, write_json
from benchmark import DATA_DIR, DEMO_QUESTION_ID, file_digest
from claim_judge import OUT, specification
from embeddings import MODELS
from faithfulness import PRIVATE, preserve
from judge import fingerprint, load
from retrieval import (BM25_B, BM25_K1, BOUNDARY_MODEL, RRF_CONSTANT,
                       SIMILARITY_THRESHOLD, retrieve)
from verify_claims import INSTRUCTIONS


PROJECT = DATA_DIR.parent
SNAPSHOT = DATA_DIR / "benchmark"
ROOT = PROJECT / "runs" / "step7"
BYTE_CAP = 3700
BASE = dict(chunker="fixed", method="bm25", model="l6", k=3, size=160)
CONFIGS = {
    "baseline": BASE,
    "section": {**BASE, "chunker": "section"},
    "semantic": {**BASE, "chunker": "semantic"},
    "dense": {**BASE, "method": "dense"},
    "hybrid": {**BASE, "method": "hybrid"},
    "dense12": {**BASE, "method": "dense", "model": "l12"},
    "one": {**BASE, "k": 1},
    "five": {**BASE, "k": 5},
}
PAIRS = [("dense" if name == "dense12" else "baseline", name)
         for name in CONFIGS if name != "baseline"]
POLICY_FILES = ["experiment.py", "retrieval.py", "embeddings.py", "baseline.py",
                "ollama_client.py", "evaluate.py", "claim_judge.py", "verify_claims.py",
                "faithfulness_rubric.json", "judge.py", "requirements.txt"]


def protocol():
    """Pin the generator, claim judge, scoring and all single-factor comparisons."""
    return {"configs": CONFIGS, "contrasts": PAIRS, "split": "held_out",
            "benchmark": file_digest(SNAPSHOT / "manifest.json"),
            "files": {f: file_digest(PROJECT / f) for f in POLICY_FILES},
            "models": MODELS, "boundary": [BOUNDARY_MODEL, SIMILARITY_THRESHOLD],
            "bm25": [BM25_K1, BM25_B], "rrf": RRF_CONSTANT,
            "message_utf8_bytes": BYTE_CAP, "generator_template": build_request("{question}", []),
            "judge": specification(), "verification_prompt": INSTRUCTIONS,
            "verification": "individual", "bootstrap": {"seed": 42, "iterations": 2000},
            "metrics": "Step 3 top-k and shown retrieval, response, abstention, judge coverage, supported among judged answers and per question"}


def directory():
    """Reject protocol drift after the first preparation, including code changes."""
    spec = json.loads(json.dumps(protocol()))
    run = ROOT / ("held-" + fingerprint(spec)[:12])
    run.mkdir(parents=True, exist_ok=True)
    preserve(ROOT / "protocol.json", spec)
    return run


def dataset():
    """Verify the manifest and keep exactly the held-out questions in frozen order."""
    manifest = load(SNAPSHOT / "manifest.json")
    questions = frozen_rows(SNAPSHOT, manifest, "questions.jsonl", "question_id")
    papers = frozen_rows(SNAPSHOT, manifest, "papers.jsonl", "paper_id")
    selected = [q for q in questions.values() if q["split"] == "held_out"]
    expected = [(p["paper_id"], qid) for p in manifest["splits"]["held_out"]["members"]
                for qid in p["question_ids"]]
    if [(q["paper_id"], q["question_id"]) for q in selected] != expected:
        raise ValueError("Held-out membership changed.")
    return manifest, selected, questions[DEMO_QUESTION_ID], papers


def message_size(question, chunks):
    """Measure both generator messages, leaving room for chat markers and output."""
    return sum(len(m["content"].encode()) for m in build_request(question, chunks)["messages"])


def prefix(chunk, limit):
    """Cut at a whole word and shorten the source spans by the same character count."""
    raw = chunk["text"].encode()[:max(0, limit)].decode(errors="ignore")
    # Only retain words fully contained in the byte prefix.
    end = max((w.end() for w in re.finditer(r"\S+", chunk["text"]) if w.end() <= len(raw)), default=0)
    if not end:
        return None
    spans, offset = [], 0
    for span in chunk["spans"]:
        length = span["end"] - span["start"]
        if offset >= end:
            break
        spans.append({**span, "end": span["start"] + min(length, end - offset)})
        offset += length + 2  # make_chunks joins paragraphs with two newlines.
    return {**chunk, "text": chunk["text"][:end], "spans": spans}


def visible(question, ranked, cap=BYTE_CAP):
    """Preserve rank order. Log the exact chunks that fit, including a partial tail."""
    shown = []
    for chunk in ranked:
        excess = message_size(question, shown + [chunk]) - cap
        if excess <= 0:
            shown.append(chunk)
            continue
        tail = prefix(chunk, len(chunk["text"].encode()) - excess)
        if tail:
            shown.append(tail)
        break
    return shown


def plan_question(q, paper, corpus):
    """Compute rankings once per search recipe. Nested BM25 cutoffs share a ranking."""
    question = q["question"]
    sparse = retrieve(question, paper, corpus, **CONFIGS["five"])
    requests = {}
    for name, config in CONFIGS.items():
        ranked = (sparse[:config["k"]] if name in ("baseline", "one", "five")
                  else retrieve(question, paper, corpus, **config))
        shown = visible(question, ranked)
        key = fingerprint(build_request(question, shown)) if shown else None
        requests[name] = {"ranked": ranked, "shown": shown, "request_id": key,
                          "bytes": message_size(question, shown), "truncated": shown != ranked}
    return {**q, "requests": requests}


def forecast(run, counts, n, elapsed):
    """Estimate requests using development prevalence before inspecting held-out answers."""
    dev = [load(p) for p in (PRIVATE / "traces").glob("*.json")]
    results = load(OUT / fingerprint(specification()) / "review/individual/results.json")
    answered = [r for r in results.values() if r["model_calls"]]
    answer_seconds = mean(t["model_reply"]["timings"]["wall_seconds"] for t in dev)
    # Prevalence comes from all candidates, since the 24-case sample oversampled answers.
    rate = sum(t["status"] == "ok" and not t["abstained"] for t in dev) / len(dev)
    judge_seconds = mean(sum(t["wall_seconds"] for t in r["timings"]) for r in answered)
    calls = mean(len(r["timings"]) for r in answered)
    unique = len(counts)
    index_bytes = sum(p.stat().st_size for p in (run / "plans").glob("*.json"))
    # Allow one copy of the rankings in rows, plus raw call logs, summaries and vectors.
    disk = 2 * index_bytes + unique * 32768 + rate * unique * calls * 24576 + 150 * 2**20
    return {"questions": n, "rows": n * len(CONFIGS), "rank_seconds": elapsed,
            "unique_prompts": unique, "reused": sum(counts.values()) - unique,
            "empty_contexts": n * len(CONFIGS) - sum(counts.values()),
            "dev_n": len(dev), "answer_seconds": answer_seconds, "answer_rate": rate,
            "judge_seconds_per_answer": judge_seconds, "judge_calls_per_answer": calls,
            "estimated_judge_calls": unique * rate * calls,
            "inference_hours": unique * (answer_seconds + rate * judge_seconds) / 3600,
            "estimated_MiB_including_plans": disk / 2**20, "plan_MiB": index_bytes / 2**20}


def prepare():
    """Precompute the exact prompt inventory, with no generator or judge calls."""
    start = perf_counter()
    run = directory()
    manifest, selected, demo, papers = dataset()
    corpus = manifest["jsonl_sha256"]["papers.jsonl"]
    (run / "plans").mkdir(exist_ok=True)
    if not (run / "demo.json").exists():
        write_json(run / "demo.json", plan_question(demo, papers[demo["paper_id"]], corpus))
    counts, hashes = Counter(), {}
    for i, q in enumerate(selected, 1):
        path = run / "plans" / (q["question_id"] + ".json")
        if not path.exists():
            write_json(path, plan_question(q, papers[q["paper_id"]], corpus))
        plan = load(path)
        hashes[q["question_id"]] = file_digest(path)
        counts.update(r["request_id"] for r in plan["requests"].values() if r["request_id"])
        if i == 1 or i % 25 == 0:
            print("Indexed", i, "of", len(selected), flush=True)
    preserve(run / "index.json", hashes)
    if not (run / "estimate.json").exists():
        write_json(run / "estimate.json", forecast(run, counts, len(selected), perf_counter() - start))
    print(run.name, load(run / "estimate.json"))


if __name__ == "__main__":
    prepare()
