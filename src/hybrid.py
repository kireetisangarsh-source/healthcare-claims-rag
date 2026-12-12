"""Persistent embedding cache and hybrid retrieval for small corpora."""
import hashlib
import json
import os
import sqlite3
from pathlib import Path
import numpy as np


def _embed(texts, model):
    from openai import OpenAI
    response = OpenAI(timeout=15.0, max_retries=1).embeddings.create(
        model=model, input=texts)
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


def semantic_scores(question, chunks):
    model = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    matrix = document_vectors(chunks, model)
    query = np.asarray(_embed([question], model)[0], dtype=float)
    norms = np.maximum(np.linalg.norm(matrix, axis=1) * np.linalg.norm(query), 1e-12)
    return (matrix @ query) / norms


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
