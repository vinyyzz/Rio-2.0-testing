"""Compare two retrieval settings on one frozen development question.

The setup command populates the two model snapshots. The show command prints
ranked text, source offsets and evidence scores side by side using local files.
"""

import argparse
from itertools import zip_longest
import json
import os
from shutil import get_terminal_size
from textwrap import wrap

from baseline import frozen_rows, select_questions
from benchmark import DATA_DIR, DEMO_QUESTION_ID
from embeddings import MODELS, download_models
from evaluate import DEFAULT_K, rank_spans, score_retrieval
from retrieval import CHUNKERS, METHODS, WORDS_PER_CHUNK, retrieve


def passage_lines(chunk, width):
    """Wrap one result while keeping its rank, source locations and full text together."""
    if chunk is None:
        return []
    lines = [f"Rank {chunk['rank']}   {chunk['chunk_id']}"]
    if "rrf" in chunk:
        lines.append(f"RRF {chunk['rrf']:.6f} (BM25 #{chunk['bm25_rank']}, dense #{chunk['dense_rank']})")
    elif "cosine" in chunk:
        lines.append(f"Cosine {chunk['cosine']:.4f}")
    else:
        lines.append(f"BM25 {chunk['bm25']:.4f}")
    for span in chunk["spans"]:
        source = f"{span['paragraph_id']} [{span['start']}:{span['end']}] {span['heading'] or '(untitled)'}"
        lines.extend(wrap(source, width, break_on_hyphens=False))
    for paragraph in chunk["text"].split("\n\n"):
        lines.append("")
        lines.extend(wrap(paragraph, width, break_on_hyphens=False))
    return lines


def print_pair(left, right, width):
    """Align the shorter passage with blank lines until the next pair of ranks."""
    for a, b in zip_longest(left, right, fillvalue=""):
        print(f"{a:<{width}} | {b}")


def score_lines(ranking, paragraphs, references, k):
    """Summarize retrieval using the same gold coverage rule as Step 3."""
    score = score_retrieval(paragraphs, references, rank_spans(ranking, paragraphs), k)
    if score is None:
        return ["No usable gold paragraph"]
    return [f"Recall@{k} {score['recall']:.3f}   RR@{k} {score['reciprocal_rank']:.3f}",
            "Gold recovered for best reference:",
            *(score["recovered_gold_paragraph_ids"] or ["(none)"])]


def compare(args):
    """Rank the same question twice, then open the gold references for scoring."""
    snapshot = DATA_DIR / "benchmark"
    manifest = json.loads((snapshot / "manifest.json").read_text(encoding="utf-8"))
    questions = frozen_rows(snapshot, manifest, "questions.jsonl", "question_id")
    question = select_questions(questions, "demo", args.question_id)[0]
    paper = frozen_rows(snapshot, manifest, "papers.jsonl", "paper_id")[question["paper_id"]]
    corpus = manifest["jsonl_sha256"]["papers.jsonl"]
    print(f"{paper['title']} [{paper['paper_id']}]\n{question['question']} [{args.question_id}]", flush=True)
    rankings = []
    headings = []
    for (chunker, method), model in [(args.left, args.model), (args.right, args.right_model or args.model)]:
        label = f"{chunker} • {method}"
        if method != "bm25":
            label += f" • {model.upper()}"
        headings.append([label])
        rankings.append(retrieve(question["question"], paper, corpus, chunker=chunker,
                                 method=method, model=model, k=args.k, size=args.size))

    # Keep reference labels out of both rankings. Reconstruct each span to
    # check the provenance of exactly the passages displayed to the reader.
    paragraphs = {p["paragraph_id"]: p["text"] for section in paper["sections"] for p in section["paragraphs"]}
    references = frozen_rows(snapshot, manifest, "references.jsonl", "question_id")[args.question_id]["references"]
    width = max(36, (get_terminal_size(fallback=(120, 24)).columns - 4) // 2)
    separator = "-" * (width * 2 + 3)
    print(separator)
    print_pair(*headings, width)
    for pair in zip_longest(*rankings):
        print(separator)
        for chunk in pair:
            if chunk is None:
                continue
            parts = [paragraphs[s["paragraph_id"]][s["start"]:s["end"]] for s in chunk["spans"]]
            if chunk["text"] != "\n\n".join(parts):
                raise ValueError(f"Source offsets disagree with the text in {chunk['chunk_id']}.")
        print_pair(passage_lines(pair[0], width), passage_lines(pair[1], width), width)
    print(separator)
    scores = [score_lines(ranking, paragraphs, references, args.k) for ranking in rankings]
    print_pair(*scores, width)


def main():
    """Select the setup command or the two settings to compare."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("setup", help="Download any missing pinned MiniLM files.")
    show = commands.add_parser("show", help="Compare two rankings and their source spans offline.")
    show.add_argument("--question-id", default=DEMO_QUESTION_ID)
    for side, method in (("left", "bm25"), ("right", "dense")):
        show.add_argument(f"--{side}", nargs=2, metavar=("CHUNKER", "METHOD"), default=("fixed", method),
                          help=f"Choose from {', '.join(CHUNKERS)} and {', '.join(METHODS)}.")
    show.add_argument("--model", choices=MODELS, default="l6", help="Search encoder for both columns.")
    show.add_argument("--right-model", choices=MODELS, help="Override the right search encoder.")
    show.add_argument("--k", type=int, default=DEFAULT_K, help="Chunks per column (default 3).")
    show.add_argument("--size", type=int, default=WORDS_PER_CHUNK, help="Maximum words per chunk (default 160).")
    args = parser.parse_args()
    try:
        if args.command == "setup":
            os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
            download_models()
        else:
            compare(args)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
