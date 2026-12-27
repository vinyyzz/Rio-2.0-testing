"""Preview a fixed prefix of completed papers without altering the full Step 7 run.

Only complete papers with all eight settings can enter this exploratory report.
The final full-run summary and completion marker are never written here.
"""

import argparse
from collections import Counter, defaultdict
from itertools import groupby

from baseline import frozen_rows, write_json
from benchmark_run import Calls, frozen_run, inspect_plan, process, rows_path
from experiment import CONFIGS, PAIRS, SNAPSHOT, dataset, directory, protocol
from judge import load, fingerprint
from paired import compare, describe, metrics, tables


def completed_prefix(run, questions):
    """Return consecutive complete paper groups in the pre-existing manifest order."""
    groups = []
    for _, items in groupby(questions, key=lambda q: q["paper_id"]):
        paper = list(items)
        if not all(rows_path(run, name, q["question_id"]).exists() for q in paper for name in CONFIGS):
            break
        groups.append(paper)
    return groups


def accounting(run, rows):
    """Count each cached call once and keep every affected row visible on failure."""
    failures, calls, mismatches = [], defaultdict(dict), []
    substantive = defaultdict(Counter)
    for name, group in rows.items():
        for row in group:
            answer, label = row["answer"], row["scores"]["faithfulness"]
            if answer and not answer["abstained"] and label:
                substantive[name][label] += 1
            if answer and label and answer["abstained"] != (label == "Abstained"):
                mismatches.append({"config": name, "question": row["question_id"],
                                   "abstained": answer["abstained"], "judge": label})
            if row["error"]:
                failures.append({"config": name, "question": row["question_id"], **row["error"]})
            for stage, key in row["calls"]:
                if key not in calls[stage]:
                    record = load(run / "calls" / stage / (key + ".json"))
                    calls[stage][key] = record["reply"]["timings"]["wall_seconds"]
    return {"substantive_labels": substantive, "flag_disagreements": mismatches,
            "failures": failures, "calls": {s: {"unique": len(t), "seconds": sum(t.values())}
                                            for s, t in calls.items()}}


def coverage_table(summary):
    """Display the actual denominators behind the judge's conditional support metric."""
    lines = ["## Coverage and failures", "",
             "Each column below counts question rows. Abstentions are valid outputs. "
             "An answer failure leaves no usable answer. A judge failure leaves answer scoring intact. "
             "The three evidence labels count only responses where the generator did not abstain.", "",
             "| Setting | Answered | Abstained | Answer failures | Judge failures | Supported | Partial | Unsupported |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, group in summary["configurations"].items():
        failures = group["failures"]
        missing = failures.get("answer", 0) + failures.get("retrieval", 0)
        answered = group["questions"] - missing - group["abstentions"]
        cells = [name, answered, group["abstentions"], missing, failures.get("judge", 0)]
        cells += [summary["substantive_labels"].get(name, {}).get(k, 0)
                  for k in ("Supported", "Partial", "Unsupported")]
        lines.append("| " + " | ".join(map(str, cells)) + " |")
    counts = Counter(f["message"] for f in summary["failures"])
    lines.append("")
    for reason, count in counts.items():
        lines.append(f"- {count} rows — {reason}")
    if summary["flag_disagreements"]:
        lines += ["", "### Generator and judge disagreements about abstention", "",
                  "The generator flag controls answer coverage. The judge's exact-text shortcut only matches "
                  "“Insufficient evidence.” Other wordings are judged as claims. These rows remain inspectable.", ""]
        for item in summary["flag_disagreements"]:
            lines.append(f"- {item['config']} `{item['question']}` — generator abstained = "
                         f"{item['abstained']}, judge = {item['judge']}.")
    lines += ["", "## Local inference", "",
              "Counts include each unique cached request once. Times sum request wall time, excluding pauses between calls.",
              "", "| Stage | Calls | Seconds |", "|---|---:|---:|"]
    for stage, data in summary["calls"].items():
        lines.append(f"| {stage} | {data['unique']} | {data['seconds']:.1f} |")
    return lines + [""]


def preview(number=None):
    """Replay saved outputs only and label all reduced-sample summaries as interim."""
    run = directory()
    frozen_run(run)
    manifest, questions, _, papers = dataset()
    groups = completed_prefix(run, questions)
    n = len(groups) if number is None else number
    if not 1 <= n <= len(groups):
        raise ValueError(f"Only {len(groups)} consecutive papers are ready.")
    selected = [q for group in groups[:n] for q in group]
    membership = {q["question_id"]: q["paper_id"] for q in selected}
    index = load(run / "index.json")
    refs = frozen_rows(SNAPSHOT, manifest, "references.jsonl", "question_id")
    spec = protocol()
    replay = Calls(run, spec["judge"]["model"], offline=True)
    rows = defaultdict(list)
    for q in selected:
        qid = q["question_id"]
        plan = inspect_plan(run, q, index)
        for name in CONFIGS:
            row = load(rows_path(run, name, qid))
            checked = process(plan, name, replay, spec["judge"], papers[q["paper_id"]], refs[qid]["references"])
            if row != checked:
                raise ValueError(f"Replay mismatch for {name} {qid}.")
            rows[name].append(row)
    data = {name: {r["question_id"]: metrics(r) for r in group} for name, group in rows.items()}
    summary = {"run_id": run.name, "scope": "held-out pilot", "papers": n, "membership": membership,
               "row_digest": fingerprint(rows), **accounting(run, rows),
               "configurations": {k: describe(v, CONFIGS[k]["k"]) for k, v in rows.items()},
               "paired": {f"{a} to {b}": compare(data[a], data[b], membership, spec["bootstrap"]) for a, b in PAIRS}}
    out = run / "interim" / f"first-{n}-papers"
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "summary.json", summary)
    body = tables(summary).splitlines()[3:]
    header = [f"# Step 7 pilot on {n} held-out papers", "",
              f"First {n} complete papers in the frozen held-out order, {len(selected)} questions, "
              f"{len(selected)*len(CONFIGS)} rows from `{run.name}`. The sample size was selected after the run began.",
              "Treat the estimates as exploratory. The original benchmark includes 125 papers and 438 questions.",
              "The full retrieval-only results are in [RETRIEVAL.md](../../RETRIEVAL.md).", ""]
    start = body.index("## Paired changes")
    body[start:start] = coverage_table(summary)
    (out / "PREVIEW.md").write_text("\n".join(header + body) + "\n")
    print(out / "PREVIEW.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--papers", type=int)
    preview(parser.parse_args().papers)
