"""Exercise the local two-pass judge on handmade checks, separate from the human sample."""

import argparse

from claim_judge import OUT, assess, specification
from faithfulness import preserve
from judge import fingerprint
from ollama_client import model_info
from verify_claims import verify


def examples():
    """Vary the answer while holding the question and source passages fixed."""
    cases = []
    expected = {}
    for i, (answer, label) in enumerate([
        ("Spanish and French", "Supported"),
        ("Spanish and German", "Partial"),
        ("German", "Unsupported"),
        ("Portuguese", "Unsupported"),
        ("Insufficient evidence.", "Abstained"),
    ], 1):
        cid = f"demo{i}"
        cases.append({"id": cid, "question": "Which languages did the team evaluate?",
                      "passages": ["The team evaluated Spanish and French.",
                                   "German was excluded from evaluation.", "Evaluation lasted one day."],
                      "answer": answer})
        expected[cid] = label
    return cases, expected


def checks(offline):
    """Score controls only after both calls. Never pool them with human labels."""
    cases, expected = examples()
    spec = specification()
    folder = OUT / fingerprint(spec) / "handmade_drafts"
    folder.mkdir(parents=True, exist_ok=True)
    if not offline and model_info() != spec["model"]:
        raise ValueError("Local model or runtime changed.")
    drafts = {c["id"]: assess(c, spec, folder, offline) for c in cases}
    results = verify(cases, drafts, offline=offline, group="handmade")
    for cid, row in results.items():
        print(cid, "expected", expected[cid], "observed", row["label"])
    preserve(folder / "examples.json", {"cases": cases, "expected": expected})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    checks(parser.parse_args().offline)
