"""Verify source mapping, ranking, and cache isolation with tiny handmade inputs.

These checks use synthetic vectors so they can run without any downloaded weights.
"""

import numpy as np
import pytest

import embeddings
import retrieval


@pytest.fixture
def paper():
    """Return two sections with whitespace, punctuation and a repeated heading."""
    return {
        "paper_id": "example",
        "sections": [
            {"section_id": "s1", "heading": "Details", "paragraphs": [
                {"paragraph_id": "p1", "text": "  Alpha.   Beta! Gamma?  "},
                {"paragraph_id": "p2", "text": "Delta epsilon zeta eta theta."},
            ]},
            {"section_id": "s2", "heading": "Details", "paragraphs": [
                {"paragraph_id": "p3", "text": "More text."},
            ]},
        ],
    }


@pytest.mark.parametrize("chunker", retrieval.CHUNKERS)
def test_chunk_offsets_cover_source_once(paper, monkeypatch, chunker):
    """Every non-space character must occur once, including in oversized sentences."""
    def identical_vectors(texts, model, settings):
        return np.ones((len(texts), 1))

    monkeypatch.setattr(retrieval, "cached_vectors", identical_vectors)
    ranked = retrieval.retrieve("beta", paper, "corpus", chunker=chunker, k=100, size=3)
    sources = {p["paragraph_id"]: p["text"] for s in paper["sections"] for p in s["paragraphs"]}
    coverage = {pid: [] for pid in sources}
    for chunk in sorted(ranked, key=lambda row: row["chunk_id"]):
        parts = []
        for span in chunk["spans"]:
            pid, start, end = span["paragraph_id"], span["start"], span["end"]
            parts.append(sources[pid][start:end])
            coverage[pid].extend(i for i in range(start, end) if not sources[pid][i].isspace())
        assert chunk["text"] == "\n\n".join(parts)
        assert len(chunk["text"].split()) <= 3
        if chunker == "section":
            assert len({span["section_id"] for span in chunk["spans"]}) == 1
    for pid, source in sources.items():
        assert coverage[pid] == [i for i, char in enumerate(source) if not char.isspace()]


def test_semantic_break_uses_adjacent_similarity(paper, monkeypatch):
    """Two similar sentences stay together until the third changes direction."""
    def sentence_vectors(texts, model, settings):
        assert model == "l6"
        assert texts[:3] == ["Alpha.", "Beta!", "Gamma?"]
        return np.array([[1, 0], [1, 0], [0, 1], [0, 1], [0, 1]])

    monkeypatch.setattr(retrieval, "cached_vectors", sentence_vectors)
    chunks = retrieval.retrieve("alpha", paper, "corpus", chunker="semantic", model="l12")
    assert len(chunks) == 2
    assert chunks[0]["text"] == "Alpha.   Beta!"
    assert chunks[1]["text"].startswith("Gamma?")


def test_fusion_rewards_agreement_below_first_rank():
    """A shared second-place passage beats both methods' individual first choices."""
    sparse = [{"chunk_id": key, "rank": rank} for rank, key in enumerate("abcd", 1)]
    dense = [{"chunk_id": key, "rank": rank, "cosine": 1 / rank} for rank, key in enumerate("dbca", 1)]
    first = retrieval.fuse_rankings(sparse, dense)[0]
    assert first["chunk_id"] == "b"
    assert first["rrf"] == pytest.approx(2 / 62)


def test_vector_cache_keys_and_recovery(monkeypatch, tmp_path):
    """Equal-width models, different inputs and damaged files must trigger re-encoding."""
    calls = []

    def fake_encode(texts, model):
        calls.append(model)
        return np.full((len(texts), 384), len(calls), dtype=np.float32)

    monkeypatch.setattr(embeddings, "encode", fake_encode)
    settings = {"corpus": "first", "size": 160, "chunker": "fixed"}
    original = embeddings.cached_vectors(["text"], "l6", settings, tmp_path)
    repeat = embeddings.cached_vectors(["text"], "l6", settings, tmp_path)
    assert np.array_equal(original, repeat)
    assert calls == ["l6"]
    next(tmp_path.glob("*.npy")).write_bytes(b"partial")
    embeddings.cached_vectors(["text"], "l6", settings, tmp_path)
    embeddings.cached_vectors(["text"], "l12", settings, tmp_path)
    embeddings.cached_vectors(["text"], "l6", {**settings, "corpus": "second"}, tmp_path)
    embeddings.cached_vectors(["text"], "l6", {**settings, "size": 80}, tmp_path)
    embeddings.cached_vectors(["changed"], "l6", settings, tmp_path)
    assert calls == ["l6", "l6", "l12", "l6", "l6", "l6"]
