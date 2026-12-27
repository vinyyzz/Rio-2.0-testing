"""Encode text on the CPU and reuse normalized MiniLM vectors across questions.

Inputs are ordered texts and their source settings. Each output row represents
one input text. Only the explicit setup command can download model files.
"""

from functools import lru_cache
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


MODELS = {
    "l6": ("sentence-transformers/all-MiniLM-L6-v2", "c9745ed1d9f207416be6d2e6f8de32d1f16199bf"),
    "l12": ("sentence-transformers/all-MiniLM-L12-v2", "a50ef00143b4d5391434df20ae11632588ac25be"),
}
CACHE_DIR = Path.home() / "Library" / "Caches" / "rio-scientific-qa" / "vectors"


def download_models():
    """Fetch only the pinned model files needed for local PyTorch inference."""
    from huggingface_hub import hf_hub_download

    files = [
        "config.json", "config_sentence_transformers.json", "modules.json",
        "sentence_bert_config.json", "1_Pooling/config.json", "special_tokens_map.json",
        "tokenizer.json", "tokenizer_config.json", "vocab.txt", "model.safetensors",
    ]
    for name, revision in MODELS.values():
        print(f"Checking {name} at {revision}", flush=True)
        for filename in files:
            hf_hub_download(name, filename, revision=revision, token=False)


@lru_cache(maxsize=2)
def encoder(model):
    """Load the requested snapshot locally once per process, always on CPU."""
    from huggingface_hub import snapshot_download
    from sentence_transformers import SentenceTransformer

    name, revision = MODELS[model]
    try:
        # Pass an actual directory so optional processor files are also looked
        # up locally instead of triggering an implicit Hub metadata request.
        folder = snapshot_download(name, revision=revision, local_files_only=True)
        return SentenceTransformer(folder, device="cpu", local_files_only=True)
    except OSError as error:
        raise ValueError(f"Cannot load {name} locally. Run compare.py setup first. {error}") from error


def encode(texts, model):
    """Return unit vectors, averaging subwindows for inputs over the encoder limit."""
    network = encoder(model)
    tokenizer = network.tokenizer
    limit = network.max_seq_length - tokenizer.num_special_tokens_to_add(pair=False)
    parts = []
    boundaries = []
    # A word window can exceed MiniLM's subword limit. Use tokenizer offsets to
    # include the tail in the embedding without changing retrieval source spans.
    for text in texts:
        boundaries.append(len(parts))
        offsets = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True,
                            verbose=False)["offset_mapping"]
        for start in range(0, len(offsets), limit):
            window = offsets[start:start + limit]
            parts.append(text[window[0][0]:window[-1][1]])
        if not offsets:
            parts.append(text)

    vectors = network.encode(parts, batch_size=16, normalize_embeddings=True,
                             convert_to_numpy=True, show_progress_bar=False)
    # The normalized sum has the same direction as the mean. This lets NumPy
    # compute cosine similarity later with a single dot product.
    combined = np.add.reduceat(vectors, boundaries, axis=0)
    norms = np.linalg.norm(combined, axis=1, keepdims=True)
    return combined / np.maximum(norms, 1e-12)


def cached_vectors(texts, model, settings, cache_dir=CACHE_DIR):
    """Load or atomically store vectors for this exact corpus, recipe and model."""
    # The two MiniLM models have the same vector width. Shape alone cannot
    # identify them. Hash the pinned revision and the ordered text as well.
    identity = {
        "model": MODELS[model], "settings": settings, "texts": texts,
        "sentence_transformers": version("sentence-transformers"),
        "transformers": version("transformers"), "encoding_recipe": 1,
    }
    key = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    path = cache_dir / f"{key}.npy"
    if path.is_file():
        try:
            vectors = np.load(path, allow_pickle=False)
            if vectors.shape == (len(texts), 384) and np.isfinite(vectors).all():
                return vectors
        except (OSError, ValueError, EOFError):
            pass  # Incomplete files can be regenerated from their original texts.

    vectors = encode(texts, model)
    cache_dir.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=cache_dir, delete=False) as temporary:
        staged = Path(temporary.name)
        try:
            np.save(temporary, vectors, allow_pickle=False)
            temporary.flush()
            staged.replace(path)
        finally:
            staged.unlink(missing_ok=True)
    return vectors
