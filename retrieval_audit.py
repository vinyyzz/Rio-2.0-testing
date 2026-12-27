"""Verify the full Step 7 ranking inventory and report retrieval-only paired effects.

This read-only audit of the frozen plans needs no model calls. It computes no
answer metrics and does not change the running benchmark or its rankings.
"""

from collections import Counter
from statistics import mean

from baseline import build_request, frozen_rows, write_json
from benchmark_run import frozen_run, inspect_plan
from evaluate import rank_spans, score_retrieval
from experiment import BYTE_CAP, CONFIGS, PAIRS, SNAPSHOT, dataset, directory, message_size, visible
from judge import fingerprint
from paired import compare, protocol
from judge import load


def verify_context(q, request, paragraphs):
    """Check that source offsets, byte budget and prompt identity all agree."""
    ranked, shown = request["ranked"], request["shown"]
    for chunk in ranked + shown:
        original = "\n\n".join(paragraphs[s["paragraph_id"]][s["start"]:s["end"]] for s in chunk["spans"])
        if original != chunk["text"]:
            raise ValueError("A passage differs from its original source.")
    size = message_size(q["question"], shown)
    if size > BYTE_CAP or size != request["bytes"] or visible(q["question"], ranked) != shown:
        raise ValueError("Invalid visible context.")
    if fingerprint(build_request(q["question"], shown)) != request["request_id"]:
        raise ValueError("Incorrect request ID.")


def audit(run):
    """Join reference evidence only after the rankings have been frozen."""
    frozen_run(run)
    manifest, questions, _, papers = dataset()
    refs = frozen_rows(SNAPSHOT, manifest, "references.jsonl", "question_id")
    index = load(run / "index.json")
    groups = {name: {} for name in CONFIGS}
    counts, same = Counter(), Counter()
    membership = {}
    for q in questions:
        qid = q["question_id"]
        membership[qid] = q["paper_id"]
        paragraphs = {p["paragraph_id"]: p["text"] for s in papers[q["paper_id"]]["sections"]
                      for p in s["paragraphs"]}
        plan = inspect_plan(run, q, index)["requests"]
        for left, right in PAIRS:
            same[right] += plan[left]["request_id"] == plan[right]["request_id"]
        for name, request in plan.items():
            verify_context(q, request, paragraphs)
            counts[name] += request["truncated"]
            values = {}
            for channel, prefix in (("ranked", ""), ("shown", "shown_")):
                spans = rank_spans(request[channel], paragraphs)
                result = score_retrieval(paragraphs, refs[qid]["references"], spans, CONFIGS[name]["k"])
                if result is not None:
                    for metric in ("recall", "reciprocal_rank"):
                        values[prefix + metric] = result[metric]
            groups[name][qid] = values

    summaries, paired = {}, {}
    for name, group in groups.items():
        eligible = [row for row in group.values() if row]
        summaries[name] = {"n": len(eligible), "clipped": counts[name],
                           **{m: mean(r[m] for r in eligible) for m in eligible[0]}}
    for a, b in PAIRS:
        delta = compare(groups[a], groups[b], membership, protocol()["bootstrap"])
        paired[f"{a} to {b}"] = {m: d for m, d in delta.items() if d["n"]}
    return {"run_id": run.name, "configurations": summaries, "pairs": paired,
            "same_prompt_as_comparator": same, "per_question": groups}


if __name__ == "__main__":
    run = directory()
    result = audit(run)
    write_json(run / "retrieval.json", result)
    lines = ["# Held-out retrieval only", "",
             "Each method was run on all 438 questions. The metrics use only questions with usable gold evidence. "
             "Visible recall counts only complete evidence paragraphs in the text available to the generator.",
             "", "| Setting | Eligible | Recall@k | MRR@k | Visible recall | Clipped out of 438 |",
             "|---|---:|---:|---:|---:|---:|"]
    for name, r in result["configurations"].items():
        lines.append(f"| {name} | {r['n']} | {r['recall']:.2%} | {r['reciprocal_rank']:.3f} | "
                     f"{r['shown_recall']:.2%} | {r['clipped']} |")
    lines += ["", "Paired differences in percentage points, changed setting minus comparator. "
              "Intervals resample whole papers 2,000 times.", "",
              "| Comparison | Recall difference | 95% interval | Visible difference | 95% interval |",
              "|---|---:|---:|---:|---:|"]
    for pair, metrics in result["pairs"].items():
        cells = [pair]
        for key in ("recall", "shown_recall"):
            r = metrics[key]
            cells += [f"{100*r['difference']:+.2f}", " to ".join(f"{100*x:+.2f}" for x in r["ci95"])]
        lines.append("| " + " | ".join(cells) + " |")
    (run / "RETRIEVAL.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("Identical prompts vs comparator", result["same_prompt_as_comparator"])
