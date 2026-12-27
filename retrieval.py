"""Split one QASPER paper and rank its chunks by BM25, cosine similarity or fusion.

Each chunk carries text and exact offsets into the original source paragraphs.
"""

from collections import Counter
from itertools import groupby
from math import log1p
from operator import itemgetter
import re

import numpy as np

from embeddings import MODELS, cached_vectors, encode


WORDS_PER_CHUNK = 160
BM25_K1 = 1.5
BM25_B = 0.75
RRF_CONSTANT = 60
BOUNDARY_MODEL = "l6"
SIMILARITY_THRESHOLD = 0.35
CHUNKERS = ("fixed", "section", "semantic")
METHODS = ("bm25", "dense", "hybrid")


def source_words(paper):
    """Index body words by paragraph and original character offsets."""
    paragraphs = {}
    words = []
    for section in paper["sections"]:
        for paragraph in section["paragraphs"]:
            paragraph_id = paragraph["paragraph_id"]
            source = paragraph["text"]
            paragraphs[paragraph_id] = (source, section["section_id"], section["heading"])
            words.extend((paragraph_id, match.start(), match.end()) for match in re.finditer(r"\S+", source))

    return paragraphs, words


def make_chunks(paper_id, paragraphs, windows, prefix):
    """Reconstruct each word group from its original paragraph spans."""
    chunks = []
    for number, window in enumerate(windows, start=1):
        spans = []
        parts = []
        for paragraph_id, group in groupby(window, key=itemgetter(0)):
            positions = list(group)
            start, end = positions[0][1], positions[-1][2]
            source, section_id, heading = paragraphs[paragraph_id]
            spans.append({"paragraph_id": paragraph_id, "start": start, "end": end,
                          "section_id": section_id, "heading": heading})
            parts.append(source[start:end])
        chunks.append({"chunk_id": f"{paper_id}:{prefix}{number:04d}", "text": "\n\n".join(parts), "spans": spans})
    return chunks


def fixed_chunks(paper, size=WORDS_PER_CHUNK):
    """Cut the paper body into nonoverlapping word windows in source order."""
    if size < 1:
        raise ValueError("Chunk size must be positive.")
    paragraphs, words = source_words(paper)
    windows = (words[i:i + size] for i in range(0, len(words), size))
    return make_chunks(paper["paper_id"], paragraphs, windows, "c")


def section_chunks(paper, size):
    """Restart the word window at every section, including untitled sections."""
    paragraphs, words = source_words(paper)
    windows = []
    for _, group in groupby(words, key=lambda word: paragraphs[word[0]][1]):
        section = list(group)
        windows.extend(section[i:i + size] for i in range(0, len(section), size))
    return make_chunks(paper["paper_id"], paragraphs, windows, "section")


def sentences(paragraphs, words, size):
    """Group words at sentence punctuation or paragraph ends, bounding long units."""
    for pid, group in groupby(words, key=itemgetter(0)):
        text = paragraphs[pid][0]
        sentence = []
        for word in group:
            sentence.append(word)
            token = text[word[1]:word[2]]
            if len(sentence) == size or token.rstrip("\"'”’)]").endswith((".", "!", "?")):
                yield sentence
                sentence = []
        if sentence:
            yield sentence


def semantic_chunks(paper, size, settings):
    """Start a group on a change of meaning or when the next sentence would overflow."""
    paragraphs, words = source_words(paper)
    units = list(sentences(paragraphs, words, size))
    if not units:
        return []
    texts = [paragraphs[unit[0][0]][0][unit[0][1]:unit[-1][2]] for unit in units]
    # A separate fixed encoder keeps boundaries identical when changing the
    # search model. Each adjacent dot product compares two unit vectors.
    vectors = cached_vectors(texts, BOUNDARY_MODEL, {**settings, "role": "sentence"})
    similarities = np.sum(vectors[:-1] * vectors[1:], axis=1)
    groups = [units[0].copy()]
    for similarity, unit in zip(similarities, units[1:], strict=True):
        if similarity < SIMILARITY_THRESHOLD or len(groups[-1]) + len(unit) > size:
            groups.append([])
        groups[-1].extend(unit)
    return make_chunks(paper["paper_id"], paragraphs, groups, "semantic")


def terms(text):
    """Tokenize case-folded text into Unicode word runs for keyword matching."""
    return re.findall(r"\w+", text.casefold())


def rank_bm25(question, chunks, k):
    """Return the top BM25 chunks, breaking score ties in original paper order."""
    if not chunks:
        return []
    docs = [Counter(terms(chunk["text"])) for chunk in chunks]
    lengths = [doc.total() for doc in docs]
    average_length = sum(lengths) / len(docs)
    frequencies = Counter(term for doc in docs for term in doc)
    query = dict.fromkeys(terms(question))

    # The collection is one paper. Rare terms in its chunks carry more weight.
    # BM25 limits the benefit of repeated terms and adjusts for chunk length.
    weights = {term: log1p((len(docs) - frequencies[term] + 0.5) / (frequencies[term] + 0.5))
               for term in query if frequencies[term]}
    scores = []
    for doc, length in zip(docs, lengths):
        norm = BM25_K1 * (1 - BM25_B + BM25_B * length / (average_length or 1))
        score = sum(weight * doc[term] * (BM25_K1 + 1) / (doc[term] + norm) for term, weight in weights.items())
        scores.append(score)
    ranked_indices = sorted(range(len(chunks)), key=scores.__getitem__, reverse=True)[:k]
    return [{**chunks[index], "rank": rank, "bm25": scores[index]}
            for rank, index in enumerate(ranked_indices, start=1)]


def rank_dense(question, chunks, model, settings):
    """Rank chunks by the cosine of the question and passage embeddings."""
    matrix = cached_vectors([chunk["text"] for chunk in chunks], model, {**settings, "role": "chunk"})
    query = encode([question], model)[0]
    scores = matrix @ query
    order = np.argsort(-scores, kind="stable")
    return [{**chunks[i], "cosine": float(scores[i]), "rank": rank}
            for rank, i in enumerate(order, start=1)]


def fuse_rankings(sparse, dense):
    """Add reciprocal rank contributions from both complete lists, then order ties by ID."""
    dense_by_id = {row["chunk_id"]: row for row in dense}
    combined = []
    for row in sparse:
        semantic = dense_by_id[row["chunk_id"]]
        score = 1 / (RRF_CONSTANT + row["rank"]) + 1 / (RRF_CONSTANT + semantic["rank"])
        combined.append({**row, "bm25_rank": row["rank"], "dense_rank": semantic["rank"],
                         "cosine": semantic["cosine"], "rrf": score})
    combined.sort(key=lambda row: (-row["rrf"], row["chunk_id"]))
    return [{**row, "rank": rank} for rank, row in enumerate(combined, start=1)]


def retrieve(question, paper, corpus_digest, *, chunker="fixed", method="bm25",
             model="l6", k=3, size=WORDS_PER_CHUNK):
    """Search a single paper and return ranked chunks compatible with Step 3."""
    if k < 1 or size < 1:
        raise ValueError("k and chunk size must both be positive.")
    if chunker not in CHUNKERS or method not in METHODS or model not in MODELS:
        raise ValueError(f"Unknown retrieval settings: {chunker}, {method}, {model}")
    settings = {"corpus": corpus_digest, "paper": paper["paper_id"], "chunker": chunker, "size": size}
    if chunker == "semantic":
        settings.update(boundary_model=MODELS[BOUNDARY_MODEL], threshold=SIMILARITY_THRESHOLD)
        chunks = semantic_chunks(paper, size, settings)
    elif chunker == "section":
        chunks = section_chunks(paper, size)
    else:
        chunks = fixed_chunks(paper, size)
    if not chunks or method == "bm25":
        return rank_bm25(question, chunks, k)

    dense = rank_dense(question, chunks, model, settings)
    if method == "dense":
        return dense[:k]
    # Late truncation lets a passage below k in both lists rise through fusion.
    sparse = rank_bm25(question, chunks, len(chunks))
    return fuse_rankings(sparse, dense)[:k]
