"""Rebuild Step 7 aggregates and matched differences from complete question rows.

One bootstrap draw resamples papers, carrying all their eligible question pairs
together. Report means weighted by questions and keep undefined slices empty.
"""

import argparse
from collections import Counter, defaultdict

import numpy as np

from baseline import write_json
from benchmark import file_digest
from evaluate import summarize
from experiment import CONFIGS, PAIRS, dataset, directory, protocol
from judge import load


def metrics(row):
    """Return numeric observations only where a question is eligible for that metric."""
    s = row["scores"]
    answer = row["answer"]
    responded = bool(answer) and not answer["abstained"]
    judged = responded and s["faithfulness"] in ("Supported", "Partial", "Unsupported")
    result = {"provided": float(bool(answer)), "answered": float(responded),
              "abstained": float(s["abstained"]),
              "supported_per_question": float(judged and s["faithfulness"] == "Supported")}
    if responded:
        result["judge_coverage"] = float(judged)
    if judged:
        result["supported_given_answer"] = float(s["faithfulness"] == "Supported")
    for source, prefix in (("retrieval", ""), ("visible_retrieval", "shown_")):
        if s[source] is not None:
            for key in ("recall", "reciprocal_rank"):
                result[prefix + key] = s[source][key]
    for kind, values in s["answer_scores"].items():
        for name in ("token_f1", "exact_match", "accuracy", "abstention_accuracy"):
            if name in values:
                result["yes_no" if kind == "yes_no" else name] = values[name]
    return result


def paired_interval(observations, iterations=2000, seed=42):
    """Compute right minus left using the intersection of eligible question IDs."""
    by_paper = defaultdict(list)
    for pid, left, right in observations:
        by_paper[pid].append(right - left)
    n = len(observations)
    summary = {"n": n, "papers": len(by_paper), "left": None, "right": None,
               "difference": None, "ci95": None}
    if not n:
        return summary
    summary.update(left=sum(x[1] for x in observations) / n, right=sum(x[2] for x in observations) / n)
    summary["difference"] = summary["right"] - summary["left"]
    if len(by_paper) < 2:
        return summary
    # Sum differences and eligible counts for each sampled paper, then divide.
    # This preserves the individual question weight even with unequal paper sizes.
    totals = np.array([sum(v) for v in by_paper.values()])
    counts = np.array([len(v) for v in by_paper.values()])
    rng = np.random.default_rng(seed)
    draws = rng.integers(len(totals), size=(iterations, len(totals)))
    estimates = totals[draws].sum(axis=1) / counts[draws].sum(axis=1)
    summary["ci95"] = np.quantile(estimates, [0.025, 0.975]).tolist()
    return summary


def compare(left, right, papers, settings):
    """Reject lost or extra rows. Restrict conditional metrics separately for every pair."""
    if left.keys() != right.keys() or left.keys() != papers.keys():
        raise ValueError("Both sides must contain exactly the frozen questions.")
    names = {"recall", "reciprocal_rank", "shown_recall", "shown_reciprocal_rank",
             "provided", "answered", "abstained", "yes_no", "abstention_accuracy",
             "token_f1", "exact_match", "judge_coverage", "supported_given_answer",
             "supported_per_question"}
    return {name: paired_interval([(pid, left[q][name], right[q][name])
                                  for q, pid in papers.items() if name in left[q] and name in right[q]],
                                 **settings) for name in sorted(names)}


def describe(rows, k):
    """Combine the original Step 3 denominators with explicit abstention and judge counts."""
    output = summarize([r["scores"] for r in rows], k)
    output["failures"] = dict(Counter(r["error"]["stage"] for r in rows if r["error"]))
    output["truncated"] = sum(r["truncated"] for r in rows)
    output["labels"] = dict(Counter(r["scores"]["faithfulness"] or "unscored" for r in rows))
    values = defaultdict(list)
    for row in rows:
        for key, value in metrics(row).items():
            values[key].append(value)
    output["metrics"] = {key: {"n": len(v), "mean": sum(v) / len(v)} for key, v in values.items()}
    return output


def tables(summary):
    """Write the main results as Markdown, with full counts available in summary.json."""
    lines = ["# Step 7 controlled comparison", "", f"Run `{summary['run_id']}` across 125 held-out papers.",
             "Rates are percentages. Each cell shows the eligible question count in parentheses.",
             "Supported uses judged substantive responses. The two rows in a contrast can have different coverage.",
             "", "| Setting | Recall | Visible recall | Token F1 | Yes/no | Answered | Supported | Failures |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, values in summary["configurations"].items():
        cells = []
        for key in ("recall", "shown_recall", "token_f1", "yes_no", "answered", "supported_given_answer"):
            stat = values["metrics"].get(key)
            cells.append(f"{100*stat['mean']:.2f} ({stat['n']})" if stat else "n/a")
        lines.append("| " + " | ".join([name, *cells, str(sum(values["failures"].values()))]) + " |")
    lines += ["", "## Paired changes", "", "Differences are right minus left in percentage points. "
              "Intervals use 2,000 paper bootstrap draws. Counts include only jointly eligible questions.",
              "", "| Comparison | Metric | Questions | Papers | Difference | 95% interval |",
              "|---|---|---:|---:|---:|---:|"]
    for pair, values in summary["paired"].items():
        for metric, stat in values.items():
            delta, ci = stat["difference"], stat["ci95"]
            change = f"{100*delta:+.2f}" if delta is not None else "n/a"
            interval = f"{100*ci[0]:+.2f} to {100*ci[1]:+.2f}" if ci else "n/a"
            lines.append(f"| {pair} | {metric} | {stat['n']} | {stat['papers']} | {change} | {interval} |")
    lines += ["", "## Interpretation limits", "",
              "The judge is exploratory. The same Qwen weights generated and assessed each answer. "
              "The human review sample had no Partial or Unsupported labels. "
              "The comparisons isolate one change at a time and cannot establish interactions.",
              "Missing answers receive zero for eligible answer metrics. Missing judge calls are unscored. "
              "See summary.json for coverage, label counts, timings, and failure stages."]
    return "\n".join(lines) + "\n"


def report(run):
    """Require a complete, source-verifiable matrix before publishing any final aggregate."""
    from benchmark_run import Calls, frozen_run, inspect_plan, process, rows_path
    from baseline import frozen_rows
    from experiment import SNAPSHOT
    frozen_run(run)
    manifest, questions, _, papers = dataset()
    refs = frozen_rows(SNAPSHOT, manifest, "references.jsonl", "question_id")
    spec = protocol()
    index = load(run / "index.json")
    replay = Calls(run, spec["judge"]["model"], offline=True)
    membership = {q["question_id"]: q["paper_id"] for q in questions}
    rows, timings, seen, errors = defaultdict(list), defaultdict(list), set(), []
    for q in questions:
        plan = inspect_plan(run, q, index)
        qid = q["question_id"]
        for name in CONFIGS:
            path = rows_path(run, name, qid)
            if not path.exists():
                raise ValueError("Incomplete run. Use paired.py status to inspect progress.")
            row = load(path)
            expected = process(plan, name, replay, spec["judge"], papers[q["paper_id"]], refs[qid]["references"])
            if row != expected:
                raise ValueError(f"Replay failed for {name} {qid}.")
            rows[name].append(row)
            if row["error"]:
                errors.append([name, qid, row["error"]])
            for stage, key in row["calls"]:
                if (stage, key) not in seen:
                    reply = load(run / "calls" / stage / (key + ".json"))["reply"]
                    timings[stage].append(reply["timings"]["wall_seconds"])
                    seen.add((stage, key))
    data = {name: {r["question_id"]: metrics(r) for r in group} for name, group in rows.items()}
    summary = {"run_id": run.name, "freeze": file_digest(run / "freeze.json"), "failures": errors,
               "calls": {k: {"unique": len(v), "seconds": sum(v)} for k, v in timings.items()},
               "configurations": {k: describe(v, CONFIGS[k]["k"]) for k, v in rows.items()},
               "paired": {f"{a} to {b}": compare(data[a], data[b], membership, spec["bootstrap"]) for a, b in PAIRS}}
    write_json(run / "summary.json", summary)
    (run / "RESULTS.md").write_text(tables(summary))
    print("Verified all", sum(map(len, rows.values())), "rows.", len(errors), "failures.", run / "RESULTS.md")


def status(run):
    """Count actual files even while a partially finished question is being processed."""
    estimate = load(run / "estimate.json")
    counts = {name: len(list((run / "rows" / name).glob("*.json"))) for name in CONFIGS}
    calls = {stage: len(list((run / "calls" / stage).glob("*.json"))) for stage in ("answer", "extract", "check")}
    print(run.name, sum(counts.values()), "/", estimate["rows"], "rows", counts)
    print("Unique calls", calls, "of", estimate["unique_prompts"], "planned answer requests")
    if (run / "status.json").exists():
        print("Last checkpoint", load(run / "status.json"))
    if (run / "complete.json").exists():
        print("Finished", load(run / "complete.json"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["status", "report"])
    args = cli.parse_args()
    (status if args.action == "status" else report)(directory())
