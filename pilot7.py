"""Run or replay a two-configuration development example outside the held-out run."""

import argparse

from baseline import frozen_rows
from benchmark_run import Calls, process
from claim_judge import specification
from experiment import CONFIGS, ROOT, SNAPSHOT, dataset, directory
from faithfulness import preserve
from judge import load
from ollama_client import model_info


def pilot(offline):
    """Show the exact changed setting, rank order, effective context and saved scores."""
    run = directory()
    manifest, _, demo, papers = dataset()
    plan = load(run / "demo.json")
    refs = frozen_rows(SNAPSHOT, manifest, "references.jsonl", "question_id")
    spec = specification()
    folder = ROOT / ("pilot-" + run.name.removeprefix("held-"))
    call = Calls(folder, spec["model"], offline)
    if not offline and model_info() != call.model:
        raise RuntimeError("Local model or runtime changed.")
    print(demo["question"], demo["question_id"])
    for name in ("baseline", "dense"):
        row = process(plan, name, call, spec, papers[demo["paper_id"]], refs[demo["question_id"]]["references"])
        preserve(folder / (name + ".json"), row)
        context = plan["requests"][name]
        print(name, CONFIGS[name], row["shown_ids"], context["bytes"], "bytes, clipped", row["truncated"])
        print("Answer", row["answer"], "Judge", row["scores"]["faithfulness"], "Failure", row["error"])
        print("Recall", row["scores"]["retrieval"]["recall"], "RR", row["scores"]["retrieval"]["reciprocal_rank"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    pilot(parser.parse_args().offline)
