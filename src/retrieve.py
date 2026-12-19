"""Step 2: find the chunks that answer a question.

Three retrievers, so the evaluation can compare them:
  - bm25:      keyword search (fast, no model)
  - embedding: meaning-based search with a small local model
  - hybrid:    both, merged with reciprocal rank fusion
"""
import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

CHUNKS_PATH = Path("data/chunks.jsonl")
EMBED_MODEL = "BAAI/bge-small-en-v1.5"  # small, free, runs on a laptop CPU


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


@lru_cache
def load_chunks() -> list[dict]:
    with CHUNKS_PATH.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


@lru_cache
def bm25_index() -> BM25Okapi:
    return BM25Okapi([tokenize(c["text"]) for c in load_chunks()])


@lru_cache
def embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBED_MODEL)


@lru_cache
def chunk_vectors() -> np.ndarray:
    cache = Path("data/vectors.npy")
    if cache.exists():
        vecs = np.load(cache)
        if len(vecs) == len(load_chunks()):  # re-embed if the chunks changed
            return vecs
    vecs = embedder().encode([c["text"] for c in load_chunks()],
                             normalize_embeddings=True, show_progress_bar=True)
    np.save(cache, vecs)
    return vecs


def search_bm25(question: str, k: int = 5) -> list[dict]:
    scores = bm25_index().get_scores(tokenize(question))
    top = np.argsort(scores)[::-1][:k]
    return [load_chunks()[i] for i in top]


def search_embedding(question: str, k: int = 5) -> list[dict]:
    q = embedder().encode([question], normalize_embeddings=True)[0]
    scores = chunk_vectors() @ q
    top = np.argsort(scores)[::-1][:k]
    return [load_chunks()[i] for i in top]


def search_hybrid(question: str, k: int = 5, pool: int = 20) -> list[dict]:
    """Reciprocal rank fusion: a chunk ranked high by either retriever rises."""
    fused: dict[str, float] = {}
    by_id = {}
    for results in (search_bm25(question, pool), search_embedding(question, pool)):
        for rank, c in enumerate(results):
            fused[c["id"]] = fused.get(c["id"], 0.0) + 1.0 / (60 + rank)
            by_id[c["id"]] = c
    best = sorted(fused, key=fused.get, reverse=True)[:k]
    return [by_id[i] for i in best]


RETRIEVERS = {"bm25": search_bm25, "embedding": search_embedding, "hybrid": search_hybrid}


def search(question: str, method: str = "hybrid", k: int = 5) -> list[dict]:
    return RETRIEVERS[method](question, k)
