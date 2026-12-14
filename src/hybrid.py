"""Persistent embedding cache and hybrid retrieval for small corpora."""
import hashlib
from contextvars import ContextVar
_EMBED_USAGE = ContextVar("embedding_usage", default=None)
from functools import lru_cache
import json
import os
import sqlite3
from pathlib import Path
import numpy as np


def _embed(texts, model):
    from openai import OpenAI
    response = OpenAI(timeout=15.0, max_retries=1).embeddings.create(
        model=model, input=texts)
    counter = _EMBED_USAGE.get()
    if counter is not None:
        if response.usage is None:
            counter["embedding_usage_missing"] = True
        else:
            counter["embedding_tokens"] += response.usage.total_tokens
    vectors = [item.embedding for item in sorted(response.data, key=lambda x: x.index)]
    if len(vectors) != len(texts):
        raise ValueError("Embedding count mismatch")
    return vectors


def document_vectors(chunks, model):
    path = Path(os.getenv("VECTOR_CACHE_PATH", ".cache/embeddings.sqlite3"))
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = [hashlib.sha256(json.dumps([model, c.source, c.content]).encode()).hexdigest()
            for c in chunks]
    with sqlite3.connect(path, timeout=10) as db:
        db.execute("CREATE TABLE IF NOT EXISTS vectors (key TEXT PRIMARY KEY, vector TEXT NOT NULL)")
        found, missing = {}, []
        for i, key in enumerate(keys):
            row = db.execute("SELECT vector FROM vectors WHERE key = ?", (key,)).fetchone()
            if row:
                found[i] = json.loads(row[0])
            else:
                missing.append(i)
        if missing:
            vectors = _embed([chunks[i].content for i in missing], model)
            for i, vector in zip(missing, vectors):
                found[i] = vector
                db.execute("INSERT OR REPLACE INTO vectors VALUES (?, ?)",
                           (keys[i], json.dumps(vector)))
        return np.asarray([found[i] for i in range(len(chunks))], dtype=float)


@lru_cache(maxsize=128)
def query_vector(question, model, credential_scope):
    # In-memory only, bounded; credential fingerprint isolates rotated keys.
    return tuple(_embed([question], model)[0])


def _semantic_scores(question, chunks, metrics=None):
    import time
    start = time.perf_counter()
    model = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    matrix = document_vectors(chunks, model)
    if metrics is not None:
        metrics["document_vectors_ms"] = round((time.perf_counter()-start)*1000, 2)
    start = time.perf_counter()
    scope = hashlib.sha256(os.getenv("OPENAI_API_KEY", "").encode()).hexdigest()
    before = query_vector.cache_info().hits
    query = np.asarray(query_vector(question, model, scope), dtype=float)
    if metrics is not None:
        metrics["query_embedding_ms"] = round((time.perf_counter()-start)*1000, 2)
        metrics["query_cache_hit"] = query_vector.cache_info().hits > before
    start = time.perf_counter()
    norms = np.maximum(np.linalg.norm(matrix, axis=1) * np.linalg.norm(query), 1e-12)
    scores = (matrix @ query) / norms
    if metrics is not None:
        metrics["vector_scoring_ms"] = round((time.perf_counter()-start)*1000, 2)
    return scores


def fuse(lexical, semantic, top_k=4):
    """Reciprocal rank fusion; the output is a rank score, not confidence."""
    ranks = {}
    for scores, cutoff in ((lexical, 0.0), (semantic, float(os.getenv("MIN_SEMANTIC_SCORE", "0.25")))):
        if scores is None:
            continue
        ordered = sorted((i for i, s in enumerate(scores) if s > cutoff),
                         key=lambda i: (-scores[i], i))[:20]
        for rank, i in enumerate(ordered, 1):
            ranks[i] = ranks.get(i, 0.0) + 1 / (60 + rank)
    return sorted(ranks.items(), key=lambda item: (-item[1], item[0]))[:top_k]


def semantic_scores(question, chunks, metrics=None):
    token = _EMBED_USAGE.set(metrics)
    try:
        return _semantic_scores(question, chunks, metrics)
    finally:
        _EMBED_USAGE.reset(token)
