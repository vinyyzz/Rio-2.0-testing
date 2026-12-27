"""Prepare a frozen benchmark from local QASPER v0.3 archives and inspect one question.

The preparation command writes JSONL data and a manifest inside data/benchmark.
The inspection command reads those files and prints the human references and evidence.
"""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory


DATA_DIR = Path(__file__).resolve().parent / "data"
VERSION = "0.3"
SEED = 42
DEMO_QUESTION_ID = "ed67359889cf61fa11ee291d6c378cccf83d599d"
SOURCE_BASE_URL = "https://qasper-dataset.s3.us-west-2.amazonaws.com/"
SPLITS = {
    "development": {
        "source_split": "dev",
        "paper_count": 50,
        "archive": "qasper-train-dev-v0.3.tgz",
        "sha256": "a28fdf966db827bcee3d873107d6b6669864fb7ca8fbf73a192f5e39191bdb5a",
    },
    "held_out": {
        "source_split": "test",
        "paper_count": 125,
        "archive": "qasper-test-and-evaluator-v0.3.tgz",
        "sha256": "72a52a41193e2838b8074f80ac074b94f956b84886c36a61c58a7df4171bdd72",
    },
}
MAPPED_STATUSES = ("exact", "whitespace")
EVIDENCE_STATUSES = (*MAPPED_STATUSES, "empty_item", "non_text", "ambiguous", "heading_only", "unmatched")


def file_digest(path):
    """Return the SHA-256 checksum of a file as hexadecimal text."""
    with path.open("rb") as stream:
        return sha256(stream.read()).hexdigest()


def read_source(data_dir, config):
    """Validate the release archive and read its official split as a paper-ID dictionary."""
    archive_path = data_dir / "raw" / config["archive"]
    if not archive_path.is_file():
        raise ValueError(f"Missing {archive_path.name}. See the Step 2 download commands in README.md.")
    if file_digest(archive_path) != config["sha256"]:
        raise ValueError(f"Checksum mismatch for {archive_path.name}. Download the pinned release again.")

    # Read the JSON member in place. The other archive files are unnecessary for preparation.
    member = f"qasper-{config['source_split']}-v{VERSION}.json"
    with tarfile.open(archive_path, "r:gz") as archive, archive.extractfile(member) as stream:
        return json.load(stream)


def selection_key(paper_id):
    """Rank an arXiv ID using the seed, independently of the source JSON order."""
    seeded_id = f"{SEED}:{paper_id}".encode("utf-8")
    return sha256(seeded_id).hexdigest(), paper_id


def prepare_paper(paper_id, paper, split, source_split):
    """Preserve the original section order and name every paragraph by its position."""
    sections = []
    for section_index, section in enumerate(paper["full_text"], start=1):
        section_id = f"{paper_id}:s{section_index:03d}"
        paragraphs = [
            {"paragraph_id": f"{section_id}:p{index:03d}", "text": paragraph}
            for index, paragraph in enumerate(section["paragraphs"], start=1)
        ]
        sections.append({"section_id": section_id, "heading": section["section_name"], "paragraphs": paragraphs})
    return {
        "paper_id": paper_id,
        "split": split,
        "source_split": source_split,
        "title": paper["title"],
        "abstract": paper["abstract"],
        "sections": sections,
    }


def evidence_indexes(sections):
    """Index full paragraphs and headings while retaining duplicate locations."""
    exact = defaultdict(list)
    whitespace = defaultdict(list)
    headings = defaultdict(list)
    for section in sections:
        if section["heading"]:
            headings[" ".join(section["heading"].split())].append(section["section_id"])
        for paragraph in section["paragraphs"]:
            text = paragraph["text"]
            exact[text].append(paragraph["paragraph_id"])
            whitespace[" ".join(text.split())].append(paragraph["paragraph_id"])
    return exact, whitespace, headings


def map_evidence(text, indexes):
    """Map one QASPER evidence item to a unique source paragraph or record why it failed."""
    exact, whitespace, headings = indexes
    if not isinstance(text, str) or not text.strip():
        return {"text": text, "status": "empty_item"}

    normalized = " ".join(text.split())
    if normalized.startswith("FLOAT SELECTED"):
        return {"text": text, "status": "non_text"}

    # QASPER stores paragraph evidence as text. Prefer an exact match, then
    # ignore whitespace differences. Repeated text cannot identify a unique location.
    status = "exact" if text in exact else "whitespace"
    candidates = exact.get(text) or whitespace.get(normalized, [])
    if len(candidates) == 1:
        return {"text": text, "status": status, "paragraph_id": candidates[0]}
    if candidates:
        return {"text": text, "status": "ambiguous", "candidate_paragraph_ids": candidates}
    if normalized in headings:
        return {"text": text, "status": "heading_only", "section_ids": headings[normalized]}
    return {"text": text, "status": "unmatched"}


def prepare_reference(annotation, indexes):
    """Preserve a human answer and its paired evidence without merging references."""
    answer = annotation["answer"]
    answer_types = {
        "unanswerable": answer["unanswerable"],
        "extractive": bool(answer["extractive_spans"]),
        "free_form": bool(answer["free_form_answer"]),
        "yes_no": answer["yes_no"] is not None,  # False is a valid answer.
    }
    selected_types = [kind for kind, present in answer_types.items() if present]
    if len(selected_types) != 1:
        raise ValueError(f"Expected one answer type for annotation {annotation['annotation_id']}.")
    return {
        "annotation_id": annotation["annotation_id"],
        "answer_type": selected_types[0],
        "unanswerable": answer["unanswerable"],
        "extractive_spans": answer["extractive_spans"],
        "free_form_answer": answer["free_form_answer"],
        "yes_no": answer["yes_no"],
        "highlighted_evidence": answer["highlighted_evidence"],
        "evidence": [map_evidence(text, indexes) for text in answer["evidence"]],
    }


def audit_evidence(question, references, issues, evidence_counts):
    """Count evidence statuses and log one row for each issue or empty evidence list."""
    for reference in references:
        location = {
            "split": question["split"],
            "paper_id": question["paper_id"],
            "question_id": question["question_id"],
            "annotation_id": reference["annotation_id"],
            "unanswerable": reference["unanswerable"],
        }
        evidence = reference["evidence"]
        if not evidence:
            evidence_counts["empty_list"] += 1
            issues.append({**location, "evidence_index": None, "status": "empty_list"})
        for index, item in enumerate(evidence, start=1):
            status = item["status"]
            evidence_counts[status] += 1
            if status not in MAPPED_STATUSES:
                issues.append({**location, "evidence_index": index, **item})


def prepare_split(source, config, split, rows):
    """Append the selected papers and all of their questions to the benchmark rows."""
    paper_ids = sorted(source, key=selection_key)[:config["paper_count"]]
    if len(paper_ids) != config["paper_count"]:
        raise ValueError(f"Not enough papers in official {config['source_split']}.")

    members = []
    answer_counts = Counter()
    evidence_counts = Counter(dict.fromkeys((*EVIDENCE_STATUSES, "empty_list"), 0))
    for paper_id in paper_ids:
        paper = prepare_paper(paper_id, source[paper_id], split, config["source_split"])
        rows["papers.jsonl"].append(paper)
        indexes = evidence_indexes(paper["sections"])
        question_ids = []
        for qa in source[paper_id]["qas"]:
            question_id = qa["question_id"]
            question = {"question_id": question_id, "paper_id": paper_id, "split": split, "question": qa["question"]}
            references = [prepare_reference(annotation, indexes) for annotation in qa["answers"]]
            question_ids.append(question_id)
            rows["questions.jsonl"].append(question)
            rows["references.jsonl"].append({"question_id": question_id, "references": references})
            answer_counts.update(reference["answer_type"] for reference in references)
            audit_evidence(question, references, rows["evidence_issues.jsonl"], evidence_counts)
        members.append({"paper_id": paper_id, "question_ids": question_ids})

    return {
        "source_split": config["source_split"],
        "source_paper_count": len(source),
        "source_url": SOURCE_BASE_URL + config["archive"],
        "source_sha256": config["sha256"],
        "paper_count": len(members),
        "question_count": sum(len(member["question_ids"]) for member in members),
        "reference_counts_by_type": dict(answer_counts),
        "evidence_counts_by_status": dict(evidence_counts),
        "members": members,
    }


def write_snapshot(destination, rows, manifest):
    """Stage the JSONL files, then install them only if they match any existing freeze."""
    destination.mkdir(parents=True, exist_ok=True)
    manifest_path = destination / "manifest.json"
    with TemporaryDirectory(dir=destination.parent) as temporary:
        staging = Path(temporary)
        for name, records in rows.items():
            with (staging / name).open("w", encoding="utf-8", newline="\n") as stream:
                for record in records:
                    stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        manifest["jsonl_sha256"] = {name: file_digest(staging / name) for name in rows}
        manifest_text = json.dumps(manifest, indent=2, sort_keys=True) + "\n"

        # Freeze the data as well as the IDs. A rerun can restore a missing local
        # JSONL, but it may not silently replace the benchmark with a different one.
        if manifest_path.exists() and manifest_path.read_text(encoding="utf-8") != manifest_text:
            raise ValueError("Prepared data differs from the frozen manifest. Existing files were preserved.")
        staged_manifest = staging / manifest_path.name
        staged_manifest.write_text(manifest_text, encoding="utf-8")
        for name in (*rows, manifest_path.name):
            (staging / name).replace(destination / name)


def prepare(data_dir):
    """Build and freeze the development and held-out sets from official QASPER splits."""
    sources = {split: read_source(data_dir, config) for split, config in SPLITS.items()}
    if sources["development"].keys() & sources["held_out"].keys():
        raise ValueError("A paper ID appears in both official source splits.")

    rows = {name: [] for name in ("papers.jsonl", "questions.jsonl", "references.jsonl", "evidence_issues.jsonl")}
    splits = {split: prepare_split(sources[split], config, split, rows) for split, config in SPLITS.items()}
    question_ids = {question["question_id"] for question in rows["questions.jsonl"]}
    if len(question_ids) != len(rows["questions.jsonl"]):
        raise ValueError("Duplicate question IDs in the selected papers.")

    manifest = {
        "source": "QASPER",
        "version": VERSION,
        "seed": SEED,
        "selection_rule": "Within each official split, take the first paper_count IDs after sorting by SHA-256 of UTF-8 'seed:paper_id', breaking ties by paper ID. Keep all questions.",
        "splits": splits,
    }
    write_snapshot(data_dir / "benchmark", rows, manifest)
    for split, summary in splits.items():
        reference_count = sum(summary["reference_counts_by_type"].values())
        print(f"{split}: {summary['paper_count']} papers, {summary['question_count']} questions, {reference_count} references")
    print(f"Evidence issue rows: {len(rows['evidence_issues.jsonl'])}")
    print("Frozen membership, evidence counts, and checksums: data/benchmark/manifest.json")


def find_row(path, key, value):
    """Find one JSONL record by its paper or question ID."""
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row[key] == value:
                return row
    raise ValueError(f"{key} {value!r} was not found in {path.name}.")


def reference_answer(reference):
    """Format an answer for inspection while preserving multi-span boundaries."""
    if reference["unanswerable"]:
        return "Unanswerable"
    if reference["extractive_spans"]:
        return " | ".join(reference["extractive_spans"])
    if reference["yes_no"] is not None:
        return "Yes" if reference["yes_no"] else "No"
    return reference["free_form_answer"]


def inspect_question(data_dir, question_id):
    """Show every distinct human reference beside evidence in its original section."""
    snapshot = data_dir / "benchmark"
    manifest = json.loads((snapshot / "manifest.json").read_text(encoding="utf-8"))
    for name, expected_digest in manifest["jsonl_sha256"].items():
        if file_digest(snapshot / name) != expected_digest:
            raise ValueError(f"{name} differs from the frozen manifest. Run benchmark.py prepare to restore it.")

    # Join the searchable paper and question with the evaluation labels only for inspection.
    question = find_row(snapshot / "questions.jsonl", "question_id", question_id)
    paper = find_row(snapshot / "papers.jsonl", "paper_id", question["paper_id"])
    gold = find_row(snapshot / "references.jsonl", "question_id", question_id)
    locations = {
        paragraph["paragraph_id"]: (section["heading"], paragraph["text"])
        for section in paper["sections"]
        for paragraph in section["paragraphs"]
    }
    print(f"Paper [{paper['paper_id']}, {question['split']}]: {paper['title']}")
    print(f"Question [{question_id}]: {question['question']}")
    for index, reference in enumerate(gold["references"], start=1):
        print(f"\nReference {index} [{reference['answer_type']}]: {reference_answer(reference)}")
        if not reference["evidence"]:
            print("  No evidence items supplied.")
        for item in reference["evidence"]:
            if "paragraph_id" in item:
                heading, paragraph = locations[item["paragraph_id"]]
                print(f"  [{item['paragraph_id']}] Section: {heading or '(untitled)'}")
                print(f"  {paragraph}")
            else:
                print(f"  [{item['status']}] {item['text']!r}")


def main():
    """Run the requested benchmark command and report local data errors clearly."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare", help="Build the JSONL files from the pinned QASPER archives.")
    inspect_parser = commands.add_parser("inspect", help="Show a development example or a question by ID.")
    inspect_parser.add_argument("--question-id", default=DEMO_QUESTION_ID)
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            prepare(DATA_DIR)
        else:
            inspect_question(DATA_DIR, args.question_id)
    except FileNotFoundError as error:
        parser.exit(1, f"Missing {error.filename}. Run benchmark.py prepare first.\n")
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
