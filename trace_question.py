"""Read one handmade paper QA record from JSONL and print its evidence trace."""

import json
from pathlib import Path


FIXTURE_PATH = Path(__file__).resolve().parent / "examples" / "teaching_question.jsonl"


def main() -> None:
    """Show one question, its passages, its reference answer, and its gold evidence ID."""
    # Each JSONL line is one record. This fixture contains exactly one question.
    with FIXTURE_PATH.open(encoding="utf-8") as fixture:
        example = json.loads(fixture.readline())

    paper = example["paper"]
    print("Handmade teaching fixture")
    print(f"Paper: {paper['title']}")
    print(f"Question: {example['question']}")

    # The fixture stores passages in paper order. Print their IDs so the
    # evidence label can point back to the exact passage that supports the answer.
    print("\nPassages in paper order:")
    for passage in paper["passages"]:
        print(f"  [{passage['id']}] {passage['text']}")

    # These two labels are supplied with the example and shown for inspection.
    print(f"\nReference answer: {example['reference_answer']}")
    print(f"Gold evidence ID: {example['gold_evidence_id']}")


if __name__ == "__main__":
    main()
