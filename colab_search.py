"""GPU retrievers for the separate Qwen 7B comparison.

Rebuild the eight original rankings, add paired improvements and return source
offsets. Only the training routine can see annotations from the training split.
"""
from itertools import groupby
import json
import random

import numpy as np

import benchmark
import embeddings
from experiment import CONFIGS, PAIRS
import retrieval as search

MODELS = {**embeddings.MODELS,
          "bge": ("BAAI/bge-base-en-v1.5", "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a"),
          "cross": ("cross-encoder/ms-marco-MiniLM-L6-v2", "233902d25c440f23af6f7d6e94d2946bac0bee0a"),
          "tokenizer": ("Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28")}
SETTINGS = {key: dict(val) for key, val in CONFIGS.items()}
SETTINGS["hybrid12"] = {**SETTINGS["hybrid"], "model": "l12"}
SETTINGS["hybrid5"] = {**SETTINGS["hybrid12"], "k": 5}
SETTINGS["paragraph"] = {**SETTINGS["hybrid5"], "chunker": "paragraph"}
SETTINGS["overlap"] = {**SETTINGS["hybrid5"], "chunker": "overlap"}
SETTINGS["rerank"] = {**SETTINGS["overlap"], "rerank": 20}
SETTINGS["bge"] = {**SETTINGS["rerank"], "model": "bge"}
SETTINGS["tuned"] = {**SETTINGS["rerank"], "model": "tuned"}
SETTINGS["legacy5"] = {**SETTINGS["five"], "prompt": "original", "budget": "bytes"}
SETTINGS["tokens5"] = {**SETTINGS["five"], "prompt": "original"}
CONTRASTS = PAIRS + [
    ("hybrid", "hybrid12"), ("hybrid12", "hybrid5"), ("hybrid5", "paragraph"),
    ("paragraph", "overlap"), ("overlap", "rerank"), ("rerank", "bge"),
    ("rerank", "tuned"), ("legacy5", "tokens5"), ("tokens5", "five")]


def paragraph_chunks(paper, overlap=0, size=160):
    """Keep short paragraphs intact and overlap long paragraphs without losing offsets."""
    if not 0 <= overlap < size:
        raise ValueError("Overlap must be smaller than the word limit.")
    paragraphs, words = search.source_words(paper)
    windows = []
    for _, group in groupby(words, key=lambda item: item[0]):
        items = list(group)
        for start in range(0, len(items), size - overlap):
            windows.append(items[start:start + size])
            if start + size >= len(items):
                break
    return search.make_chunks(paper["paper_id"], paragraphs, windows, "para" if not overlap else "over")


def training_pairs(limit=768):
    """Choose one positive and a high-ranking unmarked paragraph from train papers."""
    train = benchmark.read_source(benchmark.DATA_DIR, {
        **benchmark.SPLITS["development"], "source_split": "train"})
    # Reject overlap with either complete evaluation source, even outside the sample.
    for split in benchmark.SPLITS.values():
        if train.keys() & benchmark.read_source(benchmark.DATA_DIR, split).keys():
            raise ValueError("Train and evaluation papers overlap.")
    result = []
    for pid in sorted(train, key=benchmark.selection_key):
        paper = benchmark.prepare_paper(pid, train[pid], "train", "train")
        chunks = paragraph_chunks(paper)
        for qa in train[pid]["qas"]:
            evidence = {" ".join(e.split()) for ref in qa["answers"]
                        for e in ref["answer"]["evidence"] if e}
            ranked = search.rank_bm25(qa["question"], chunks, len(chunks))
            positives = [c["text"] for c in ranked if " ".join(c["text"].split()) in evidence]
            negatives = [c["text"] for c in ranked if not any(
                " ".join(c["text"].split()) in e or e in " ".join(c["text"].split()) for e in evidence)]
            if positives and negatives:
                result.append((qa["question"], positives[0], negatives[0]))
                break
        if len(result) >= limit:
            break
    if not result:
        raise ValueError("No usable train examples.")
    return result


def tune(model, triples, device="cuda"):
    """Fine-tune a separate L12 copy for one pass on train-only triplets."""
    import torch
    from sentence_transformers import losses
    random.Random(42).shuffle(triples)
    model.train()
    objective = losses.MultipleNegativesRankingLoss(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
    for i in range(0, len(triples), 8):
        batch = triples[i:i+8]
        features = [{k: (v.to(device) if torch.is_tensor(v) else v) for k, v in model.tokenize(list(column)).items()}
                    for column in zip(*batch)]
        optimizer.zero_grad(set_to_none=True)
        loss = objective(features, None)
        if not torch.isfinite(loss):
            raise ValueError("Non-finite retriever training loss.")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    model.eval()


def networks(root):
    """Prepare pinned GPU models. Resume the tuned branch from safe tensor weights."""
    import torch
    from safetensors.torch import load_file, save_file
    from sentence_transformers import SentenceTransformer, CrossEncoder
    torch.manual_seed(42)
    result = {}
    for key in ("l6", "l12", "bge", "tuned"):
        model, rev = MODELS["l12" if key == "tuned" else key]
        result[key] = SentenceTransformer(model, revision=rev, device="cuda")
    weights = root / "trained.safetensors"
    lock = root / "training.json"
    if lock.is_file():
        if benchmark.file_digest(weights) != json.loads(lock.read_text())["sha256"]:
            raise ValueError("Trained weights changed.")
        result["tuned"].load_state_dict(load_file(str(weights)))
    else:
        triples = training_pairs()
        tune(result["tuned"], triples)
        tmp = weights.with_suffix(".pending")
        save_file({k: v.detach().cpu().contiguous() for k, v in result["tuned"].state_dict().items()}, str(tmp))
        tmp.replace(weights)
        tmp.write_text(json.dumps({"sha256": benchmark.file_digest(weights), "train_triplets": len(triples)}))
        tmp.replace(lock)
    model, rev = MODELS["cross"]
    result["cross"] = CrossEncoder(model, revision=rev, device="cuda", max_length=512)
    return result


def paper_rankings(paper, questions, nets):
    """Batch each encoder's work by paper. Reuse identical searches across settings."""
    # Reuse the frozen encoder's long-input handling. Cache only within this paper.
    original = embeddings.encoder
    original_cache = search.cached_vectors
    try:
        embeddings.encoder = nets.__getitem__
        search.cached_vectors = lambda texts, name, settings: embeddings.encode(texts, name)
        chunks = {"fixed": search.fixed_chunks(paper), "section": search.section_chunks(paper, 160),
                  "semantic": search.semantic_chunks(paper, 160, {}),
                  "paragraph": paragraph_chunks(paper), "overlap": paragraph_chunks(paper, 40)}
        vectors = {}
        queries = {}
        for config in SETTINGS.values():
            if config["method"] == "bm25":
                continue
            mode, model = config["chunker"], config["model"]
            if model not in queries:
                instruction = "Represent this sentence for searching relevant passages: " if model == "bge" else ""
                queries[model] = embeddings.encode([instruction + q["question"] for q in questions], model)
            if (mode, model) not in vectors and chunks[mode]:
                vectors[mode, model] = embeddings.encode([c["text"] for c in chunks[mode]], model)
        return [rank_one(q["question"], i, chunks, queries, vectors, nets["cross"])
                for i, q in enumerate(questions)]
    finally:
        embeddings.encoder = original
        search.cached_vectors = original_cache


def rank_one(question, index, chunks, queries, vectors, cross):
    """Fuse complete lists, rerank up to 20 candidates and retain the requested k."""
    sparse = {mode: search.rank_bm25(question, items, len(items)) for mode, items in chunks.items()}
    result = {}
    for key, cfg in SETTINGS.items():
        mode, model = cfg["chunker"], cfg["model"]
        ranked = sparse[mode]
        if ranked and cfg["method"] != "bm25":
            scores = vectors[mode, model] @ queries[model][index]
            dense = [{**chunks[mode][i], "cosine": float(scores[i]), "rank": rank}
                     for rank, i in enumerate(np.argsort(-scores, kind="stable"), 1)]
            ranked = dense if cfg["method"] == "dense" else search.fuse_rankings(ranked, dense)
        if ranked and cfg.get("rerank"):
            pool = ranked[:cfg["rerank"]]
            values = cross.predict([(question, c["text"]) for c in pool],
                                   batch_size=16, show_progress_bar=False)
            order = np.argsort(-np.asarray(values).reshape(-1), kind="stable")
            ranked = [{**pool[i], "prior_rank": pool[i]["rank"], "rank": rank,
                       "reranker": float(values[i])} for rank, i in enumerate(order, 1)]
        result[key] = ranked[:cfg["k"]]
    return result
